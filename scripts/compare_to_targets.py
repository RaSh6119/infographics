"""Compare generated pages with their gold pages (target checks, Part 2: overfitting tests).

    python scripts/compare_to_targets.py runs/overfit_eval/*

For each page in each run: the gold page it should reproduce is the SFT answer for that prompt (the
normalized gold page without the shared symbols, as in training). Measures:

    finished     the reply reached </html> (did not run into the token limit)
    exact        the HTML equals the target exactly
    similarity   text similarity of the HTML to the target, 0-100 (rapidfuzz ratio)
    labels       share of the target's text labels present in the page, word for word
    placed       share of the target's labels drawn within 20 px of their target position
    label_px     median distance of the labels found from their target positions, in px
    pixels       share of pixels that differ between the two renders (both with the symbols added)
    first_diff   where the body (from <body) first differs from the target's: position as a share of
                 the target body's length, and what was being written there (number, markup or text; for a number,
                 the attribute it belongs to, e.g. d, x, transform). Printed for trained pages,
                 where the target is the one right answer.

Pages a model trained on are reported apart from the others (the control): the run's training set is
found from its name (overfit_1... -> data/training/overfit_1.jsonl). Per-page results go to
<run>/compare.jsonl and both renders to <run>/compare/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageChops  # noqa: E402
from playwright.async_api import async_playwright  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402

from infographics.harness.extract import extract_html  # noqa: E402
from infographics.harness.symbols import inject_library, strip_library  # noqa: E402
from infographics.promptgen.seeds import gold_html, load_seeds  # noqa: E402

TARGET_DIR = ROOT / "runs" / "target_check" / "targets"
PLACED_PX = 20

# Every element that holds text of its own, with its centre in page coordinates.
LABELS_JS = """
() => {
  const out = [];
  for (const e of document.querySelectorAll('text, p, h1, h2, h3, h4, span, div, li, td')) {
    if (e.closest('defs, symbol')) continue;
    if (e.tagName.toLowerCase() !== 'text' &&
        ![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    const t = e.textContent.replace(/\\s+/g, ' ').trim().toLowerCase();
    const r = e.getBoundingClientRect();
    if (!t || r.width < 1) continue;
    out.push([t, (r.left + r.right) / 2 + scrollX, (r.top + r.bottom) / 2 + scrollY]);
  }
  return out;
}
"""


def training_ids(run_name: str) -> set[str]:
    match = re.match(r"(overfit_\d+)", run_name)
    if not match:
        return set()
    path = ROOT / "data" / "training" / f"{match.group(1)}.jsonl"
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


async def render(browser, html: str, png: Path) -> list:
    png.parent.mkdir(parents=True, exist_ok=True)
    html_path = png.with_suffix(".html")
    html_path.write_text(inject_library(html), encoding="utf-8")
    page = await browser.new_page(viewport={"width": 1080, "height": 800})
    try:
        await page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=20000)
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(png), full_page=True)
        return await page.evaluate(LABELS_JS)
    finally:
        await page.close()


def pixel_diff(a: Path, b: Path) -> float | None:
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if ia.size != ib.size:  # e.g. a page that grew taller: compare the common part
        w, h = min(ia.width, ib.width), min(ia.height, ib.height)
        ia, ib = ia.crop((0, 0, w, h)), ib.crop((0, 0, w, h))
    d = ImageChops.difference(ia, ib).convert("L").point(lambda v: 255 if v > 30 else 0)
    return 100 * d.histogram()[255] / (ia.width * ia.height)


def first_difference(output: str, target: str) -> dict | None:
    """Where output first leaves target, and what kind of token the target had there. The doctype's
    case is ignored: the gold pages spell it both ways and browsers treat them alike."""
    output, target = (re.sub(r"^<!doctype", "<!DOCTYPE", t, flags=re.I) for t in (output, target))
    n = min(len(output), len(target))
    i = next((k for k in range(n) if output[k] != target[k]), n)
    if i == len(target) and len(output) == len(target):
        return None  # identical
    numeric = set("0123456789.-")
    a, b = target[i: i + 1], output[i: i + 1]  # the characters that differ (one may be empty)
    in_tag = target.rfind("<", 0, i) > target.rfind(">", 0, i)
    if (a.isdigit() or b.isdigit() or target[i - 1: i].isdigit()) and (a in numeric or b in numeric):
        kind = "number"
    elif in_tag:
        kind = "markup"
    else:
        kind = "text"
    attr = None
    if in_tag:  # the attribute being written: the last name=" before the position
        match = re.search(r"([\w:-]+)=\"[^\"]*$", target[target.rfind("<", 0, i): i])
        attr = match.group(1) if match else None
    return {"pct": round(100 * i / max(len(target), 1), 1), "kind": kind, "attr": attr,
            "target": target[max(0, i - 40): i + 40], "output": output[max(0, i - 40): i + 40]}


def split_body(html: str) -> tuple[str, str]:
    """(everything before <body, the rest). The gold pages' headers come in a few variants that look
    the same on screen, so the first difference is looked for in the body."""
    k = html.lower().find("<body")
    return (html[:k], html[k:]) if k >= 0 else ("", html)


def label_match(target: list, output: list) -> tuple[float, float, float | None]:
    if not target:
        return 1.0, 1.0, None
    pool = list(output)
    found, distances = 0, []
    for text, x, y in target:
        candidates = [o for o in pool if o[0] == text]
        if not candidates:
            continue
        best = min(candidates, key=lambda o: (o[1] - x) ** 2 + (o[2] - y) ** 2)
        pool.remove(best)
        found += 1
        distances.append(((best[1] - x) ** 2 + (best[2] - y) ** 2) ** 0.5)
    placed = sum(1 for d in distances if d <= PLACED_PX)
    return found / len(target), placed / len(target), (statistics.median(distances) if distances else None)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()

    seeds = {f"seed_{s['id']}": s for s in load_seeds()}
    summaries = []
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        target_labels: dict[str, list] = {}
        for run_dir in args.runs:
            trained = training_ids(run_dir.name)
            rows = []
            for raw_path in sorted(run_dir.glob("*/sample_*/raw_output.txt")):
                pid = raw_path.parent.parent.name
                if pid not in seeds:
                    continue
                target = strip_library(gold_html(seeds[pid])).strip()
                target_png = TARGET_DIR / f"{pid}.png"
                if pid not in target_labels:
                    target_labels[pid] = await render(browser, target, target_png)
                reply = raw_path.read_text(encoding="utf-8")
                html = extract_html(reply)
                row = {"page": pid, "trained": pid in trained, "finished": "</html>" in reply[-500:].lower()}
                out = (html or reply).strip()
                out_head, out_body = split_body(out)
                gold_head, gold_body = split_body(target)
                row["head_same"] = out_head.lower() == gold_head.lower()
                row["first_diff"] = first_difference(out_body, gold_body)
                if html is None:
                    row.update(exact=False, similarity=0.0, labels=0.0, placed=0.0, label_px=None, pixels=None)
                else:
                    out_png = run_dir / "compare" / f"{pid}.png"
                    labels = await render(browser, html, out_png)
                    found, placed, px = label_match(target_labels[pid], labels)
                    row.update(exact=html.strip() == target, similarity=round(fuzz.ratio(html.strip(), target), 1),
                               labels=round(found, 3), placed=round(placed, 3),
                               label_px=None if px is None else round(px, 1),
                               pixels=round(pixel_diff(out_png, target_png), 2))
                rows.append(row)
            (run_dir / "compare.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            for group, members in (("trained", [r for r in rows if r["trained"]]),
                                   ("unseen", [r for r in rows if not r["trained"]])):
                if members:
                    summaries.append((run_dir.name, group, members))
        await browser.close()

    def mean(rows, key):
        values = [r[key] for r in rows if r[key] is not None]
        return statistics.mean(values) if values else float("nan")

    print(f"\n{'run':44}{'pages':>8}{'n':>4}{'finished':>10}{'exact':>7}{'similar':>9}{'labels':>8}"
          f"{'placed':>8}{'label px':>10}{'pixels %':>10}")
    for name, group, rows in summaries:
        print(f"{name:44}{group:>8}{len(rows):>4}{sum(r['finished'] for r in rows):>7}/{len(rows):<2}"
              f"{sum(r['exact'] for r in rows):>7}{mean(rows, 'similarity'):>9.1f}{mean(rows, 'labels'):>8.2f}"
              f"{mean(rows, 'placed'):>8.2f}{mean(rows, 'label_px'):>10.1f}{mean(rows, 'pixels'):>10.1f}")

    # Trained pages that were not reproduced: where they first went wrong
    misses = [(name, r) for name, group, rows in summaries if group == "trained" for r in rows if r["first_diff"]]
    if misses:
        print(f"\nFirst difference in the body, trained pages ({len(misses)} not exact): position in the "
              "body, what the gold page had there (head: header the same as gold, ignoring case)")
        print(f"{'run':44}{'page':>10}{'head':>6}{'at %':>7}  {'kind':8}{'attribute':12}gold | generated")
        for name, r in misses:
            d = r["first_diff"]
            show = lambda s: s[30:60].replace("\n", "\\n")  # noqa: E731 (10 characters before, 20 after)
            print(f"{name:44}{r['page']:>10}{'same' if r['head_same'] else 'diff':>6}{d['pct']:>7.1f}  {d['kind']:8}{d['attr'] or '-':12}"
                  f"{show(d['target'])} | {show(d['output'])}")
        kinds = statistics.multimode([r["first_diff"]["kind"] for _, r in misses])
        print(f"most common kind: {', '.join(kinds)}; median position "
              f"{statistics.median(r['first_diff']['pct'] for _, r in misses):.1f}% into the body")


if __name__ == "__main__":
    asyncio.run(main())
