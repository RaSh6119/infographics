"""Score the hand-made gold pages with the Phase 1 reward (gate + checklist, no judge).

Clinician-approved pages should score near the top. If one does not, either the page breaks the
output contract or a checklist threshold is wrong; the report says which check failed.

    python scripts/calibrate_reward.py                      # the SFT targets: normalized, symbol
                                                            # library stripped (injected at render)
    python scripts/calibrate_reward.py --raw                # the files as they are
    python scripts/calibrate_reward.py --out results/calibration/gold.jsonl

PNGs go to results/calibration/normalized/ (or raw/ with --raw) for a look.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.prompts import _parse_line  # noqa: E402
from infographics.harness.symbols import strip_library  # noqa: E402
from infographics.promptgen.seeds import SEEDS_PATH, gold_html, load_seeds, seed_to_record  # noqa: E402
from infographics.rewards.reward import load_reward_config, score_one  # noqa: E402

COMPONENTS = ("required_text", "layout", "style", "supported")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default=str(SEEDS_PATH))
    parser.add_argument("--raw", action="store_true", help="score the files without normalizing them")
    parser.add_argument("--out", help="also write one JSON line per page here")
    args = parser.parse_args()

    config = load_reward_config()["checklist"]
    png_dir = ROOT / "results" / "calibration" / ("raw" if args.raw else "normalized")
    png_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    header = f"{'id':8} {'split':5} {'gate':4} {'score':5} " + " ".join(f"{c[:8]:>8}" for c in COMPONENTS)
    print(header)
    for seed in load_seeds(args.seeds):
        record = seed_to_record(seed)
        prompt = _parse_line(json.dumps(record), record["id"])
        html = gold_html(seed, Path(args.seeds).parent, normalize=not args.raw)
        if not args.raw:
            html = strip_library(html)
        result = score_one(prompt, html, str(png_dir / f"{record['id']}.png"), config)
        comps = result.checklist_components or {}
        cells = " ".join(f"{comps[c]:8.2f}" if comps.get(c) is not None else f"{'-':>8}" for c in COMPONENTS)
        score = f"{result.checklist:5.2f}" if result.checklist is not None else "    -"
        print(f"{record['id']:8} {record['split']:5} {result.gate:4} {score} {cells}")
        details = result.checklist_details or {}
        if details.get("missing_phrases"):
            print(f"{'':10}missing: {details['missing_phrases']}")
        if comps.get("supported", 1) < 1:
            print(f"{'':10}unsupported: {details['unsupported']}")
        if result.failures:
            print(f"{'':10}failures: {result.failures}")
        rows.append({"id": record["id"], "split": record["split"], **result.__dict__})

    scored = [r["checklist"] for r in rows if r["checklist"] is not None]
    if scored:
        print(f"\nmean checklist {sum(scored) / len(scored):.3f} over {len(scored)} rendered pages; "
              f"{sum(r['gate'] == 0 for r in rows)} failed the gate")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(r, default=str) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
