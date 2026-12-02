"""Score finished runs (from scripts/run_setup.py) with the fine-tuning reward, plus a copying check.

    python scripts/score_reward.py runs/seed_val/s6_finetuned__*            # checklist only
    python scripts/score_reward.py runs/seed_val/s6_finetuned__* --judge    # with the visual judge

Copying: each page's highest text similarity (0-100) to a training gold page. Val prompts are new
topics, so a val page near 100 means the model is reproducing a training page.
Per-page scores go to <run>/reward.jsonl; one summary line per run is printed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapidfuzz import fuzz  # noqa: E402

from infographics.harness.extract import extract_html  # noqa: E402
from infographics.harness.prompts import load_prompts  # noqa: E402
from infographics.harness.symbols import strip_library  # noqa: E402
from infographics.promptgen.seeds import gold_html, load_seeds  # noqa: E402
from infographics.rewards.reward import RewardScorer, load_reward_config  # noqa: E402
from infographics.rewards.visual_judge import judge_from_config  # noqa: E402


def score_run(run_dir: Path, config: dict, judge, golds: list[str]) -> str:
    prompts_file = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]["prompts_file"]
    prompts = {p.id: p for p in load_prompts(ROOT / "data" / "prompts" / prompts_file)}
    samples = sorted(run_dir.glob("*/sample_*/raw_output.txt"))
    batch = [prompts[path.parent.parent.name] for path in samples]
    replies = [path.read_text(encoding="utf-8") for path in samples]

    with RewardScorer(config, run_dir / "reward_renders", judge=judge) as scorer:
        results = scorer.score(batch, replies, run_dir / "reward_renders")

    copying = []
    with open(run_dir / "reward.jsonl", "w", encoding="utf-8") as out:
        for path, reply, result in zip(samples, replies, results):
            html = extract_html(reply)
            copy = max(fuzz.ratio(strip_library(html), gold) for gold in golds) if html else None
            if copy is not None:
                copying.append(copy)
            out.write(json.dumps({"sample": str(path.parent.relative_to(run_dir)), "copying": copy,
                                  **result.to_dict()}) + "\n")

    rendered = [r for r in results if r.gate]
    mean = lambda values: statistics.mean(values) if values else 0.0  # noqa: E731
    return (f"{run_dir.name}: {len(results)} pages, rendered {len(rendered)}/{len(results)}, "
            f"checklist {mean([r.checklist for r in rendered]):.3f}, reward {mean([r.reward for r in results]):.3f}, "
            f"copying max {max(copying, default=0):.0f} mean {mean(copying):.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--judge", action="store_true", help="add the visual judge from the reward config")
    args = parser.parse_args()

    config = load_reward_config()
    if not args.judge:
        config["w_visual"] = 0.0
    judge = judge_from_config(config["judge"]) if args.judge else None
    golds = [strip_library(gold_html(s)) for s in load_seeds() if s["split"] == "train"]
    for run_dir in args.runs:
        print(score_run(run_dir, config, judge, golds))


if __name__ == "__main__":
    main()
