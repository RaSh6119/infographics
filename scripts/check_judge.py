"""Check a visual judge before training with it: does it prefer the approved pages to damaged copies?

    python scripts/check_judge.py --render-only                          # make the pages, no judge
    python scripts/check_judge.py --judge configs/judges/gemma3_27b.yaml  # needs the judge served

Each approved page (data/infographics_html/) is compared with four damaged copies of itself, in
both orders, with the training rubric (rewards/visual_judge.py):

    no_symbols   every drawing hidden, only the text left
    overlap      all text far too large, so labels overlap and run off the page
    off_colours  colours shifted off the house palette
    covered      a white block over the middle of the page

Reported per damage: how often the approved page won (1 = won in both orders, 0.5 = split or
tie), and how often both orders gave the same answer. A useful training judge picks the approved
page in most pairs (roughly 80% or more) and is consistent across orders. Pages go to
results/judge_check/pages/, verdicts to results/judge_check/<judge>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.prompts import _parse_line  # noqa: E402
from infographics.harness.renderer import Renderer  # noqa: E402
from infographics.promptgen.seeds import gold_html, load_seeds, seed_to_record  # noqa: E402

DAMAGES = {
    "no_symbols": "svg path, svg rect, svg circle, svg ellipse, svg polygon, svg polyline, svg line, svg use, svg image"
                  " { visibility: hidden !important; }",
    "overlap": "svg text, svg tspan { font-size: 150px !important; }",
    "off_colours": "svg { filter: hue-rotate(150deg) saturate(2.5); }",
    "covered": "body::after { content: ''; position: absolute; left: 25%; top: 30%; width: 50%; height: 45%;"
               " background: #fff; } body { position: relative; }",
}
OUT = ROOT / "results" / "judge_check"


def damaged(html: str, css: str) -> str:
    style = f"<style>{css}</style>"
    return html.replace("</head>", style + "</head>", 1) if "</head>" in html else style + html


def render_pages() -> list[tuple[dict, dict[str, str]]]:
    """[(seed, {"gold": png, damage: png, ...})] for every seed."""
    pages_dir = OUT / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    with Renderer() as renderer:
        for seed in load_seeds():
            html = gold_html(seed)
            pngs = {}
            for name, page in [("gold", html), *((d, damaged(html, css)) for d, css in DAMAGES.items())]:
                png = pages_dir / f"{seed['id']}_{name}.png"
                result = renderer.render(page, png)
                if not result.ok:
                    sys.exit(f"{seed['id']} {name}: failed to render: {result.failures}")
                pngs[name] = str(png)
            pages.append((seed, pngs))
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", type=Path, help="a judge model config in configs/judges/")
    parser.add_argument("--render-only", action="store_true", help="make the pages and stop")
    args = parser.parse_args()
    if not args.render_only and not args.judge:
        parser.error("give --judge, or --render-only")

    pages = render_pages()
    print(f"rendered {len(pages)} approved pages and {len(DAMAGES)} damaged copies each in {OUT / 'pages'}")
    if args.render_only:
        return

    from infographics.rewards.visual_judge import judge_from_config

    judge = judge_from_config({"model": str(args.judge), "mode": "pairwise", "temperature": 0.0})
    rows = []
    for seed, pngs in pages:
        record = seed_to_record(seed)
        prompt = _parse_line(json.dumps(record), record["id"])
        for damage in DAMAGES:
            before = judge.stats.consistent_pairs
            gold_score, _ = judge.score_group(prompt, [pngs["gold"], pngs[damage]])
            rows.append({"seed": seed["id"], "damage": damage, "gold_score": gold_score,
                         "consistent": judge.stats.consistent_pairs > before})
        print(f"  {seed['id']}: " + " ".join(f"{r['damage']}={r['gold_score']:.1f}" for r in rows[-len(DAMAGES):]))

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.judge.stem}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    print(f"\n{'damage':12} {'approved wins':>13} {'consistent':>10}")
    for damage in [*DAMAGES, None]:
        subset = [r for r in rows if damage is None or r["damage"] == damage]
        wins = statistics.mean(r["gold_score"] for r in subset)
        consistent = statistics.mean(r["consistent"] for r in subset)
        print(f"{damage or 'all':12} {wins:13.0%} {consistent:10.0%}")
    stats = judge.stats
    print(f"\n{stats.calls} judge calls, {stats.unparsed} unparsed replies, {stats.errors} errors; verdicts in {out}")


if __name__ == "__main__":
    main()
