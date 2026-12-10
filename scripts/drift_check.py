"""Do layout errors pile up as a page is written? (Part 3, hypothesis H3)

    python scripts/drift_check.py gold base=runs/seed_val/qwen3.5-9b__t07 \
        v2e5=runs/seed_val/sft_lora_v2-checkpoint-40__t07 ...

H3: the model writes the page open loop: nothing checks a new element against the page edges or the
elements already drawn, so errors should grow from the top of the HTML to the bottom. Each page is
opened in Chromium (with the shared symbols, as the scorer renders it) and every drawn element's box
is read in document order, the order it was written. Per element:

    off page      a shape or text entirely outside the page
    covered text  text partly under a filled shape that neither contains it nor sits inside it
    text overlap  text overlapping other text (> 20% of the smaller box)

The rates are reported per quarter of the page (first 25% of elements written, ..., last 25%).
"gold" means the 19 approved gold pages, the reference. Other arguments are label=run folder (as
written by scripts/run_setup.py: <page>/sample_*/raw_output.txt). Renders go to runs/drift_check/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.extract import extract_html  # noqa: E402
from infographics.harness.symbols import inject_library, strip_library  # noqa: E402
from infographics.promptgen.seeds import gold_html, load_seeds  # noqa: E402

OUT = ROOT / "runs" / "drift_check"
GOLD_PAGES = [f"seed_{i:02d}" for i in range(1, 20)]

# Every drawn element in document order: tag, box in page pixels, whether it is text, filled or not.
ELEMENTS_JS = """
() => {
  const vw = document.documentElement.scrollWidth, vh = document.documentElement.scrollHeight;
  const out = [];
  const sel = 'path, circle, ellipse, rect, polygon, polyline, line, use, image, text, p, h1, h2, h3, h4, span, div, li, td';
  for (const e of document.querySelectorAll(sel)) {
    if (e.closest('defs, symbol, clipPath, mask, pattern, marker')) continue;
    const s = getComputedStyle(e);
    if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) <= 0.05) continue;
    const tag = e.tagName.toLowerCase();
    const isText = ['text', 'p', 'h1', 'h2', 'h3', 'h4', 'span', 'div', 'li', 'td'].includes(tag);
    if (isText) {
      if (tag !== 'text' && ![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
      if (tag === 'text' && !e.textContent.trim()) continue;
    }
    const r = e.getBoundingClientRect();
    if (r.width < 1 && r.height < 1) continue;
    out.push({tag, text: isText ? e.textContent.replace(/\\s+/g, ' ').trim().slice(0, 30) : null,
              b: [r.left + scrollX, r.top + scrollY, r.right + scrollX, r.bottom + scrollY],
              filled: !isText && tag !== 'line' && !['none', 'rgba(0, 0, 0, 0)'].includes(s.fill)});
  }
  return {vw, vh, elements: out};
}
"""


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def contains(outer, inner, slack=2):
    return (outer[0] <= inner[0] + slack and outer[1] <= inner[1] + slack and
            outer[2] >= inner[2] - slack and outer[3] >= inner[3] - slack)


def outside(b, page) -> bool:
    """Entirely outside the page. Boxes count as closed, so a flat line on the page is on it."""
    return b[2] < page[0] or b[0] > page[2] or b[3] < page[1] or b[1] > page[3]


def violations(g: dict) -> list[dict]:
    """Per element, in document order: its position (0..1) and which problems it has."""
    els, page = g["elements"], [0, 0, g["vw"], g["vh"]]
    texts = [e for e in els if e["text"] is not None]
    shapes = [e for e in els if e["filled"]]
    n = len(els)
    out = []
    for i, e in enumerate(els):
        row = {"at": i / max(1, n - 1), "text": e["text"] is not None, "off_page": outside(e["b"], page)}
        if e["text"] is not None:
            ta = area(e["b"]) or 1
            row["covered"] = any(inter(e["b"], s["b"]) > 0.2 * ta and not contains(s["b"], e["b"])
                                 and not contains(e["b"], s["b"]) for s in shapes)
            row["overlap"] = any(o is not e and inter(e["b"], o["b"]) > 0.2 * min(ta, area(o["b"]) or 1)
                                 and not (o["text"] in e["text"] or e["text"] in o["text"]) for o in texts)
        out.append(row)
    return out


def pages_of(spec: str, seeds: dict) -> list[tuple[str, str, bool]]:
    """(page id, HTML without the shared symbols, finished) for 'gold' or 'label=run folder'."""
    if spec == "gold":
        return [(pid, strip_library(gold_html(seeds[pid])).strip(), True) for pid in GOLD_PAGES]
    run = ROOT / spec.partition("=")[2]
    out = []
    for raw in sorted(run.glob("*/sample_*/raw_output.txt")):
        reply = raw.read_text(encoding="utf-8")
        html = extract_html(reply)
        if html is not None:
            out.append((raw.parent.parent.name, html, "</html>" in reply[-500:].lower()))
    return out


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", help="gold | label=run folder")
    args = parser.parse_args()

    from playwright.async_api import async_playwright

    seeds = {f"seed_{s['id']}": s for s in load_seeds()}
    report = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for spec in args.runs:
            label = spec.partition("=")[0]
            rows = []
            for pid, html, finished in pages_of(spec, seeds):
                path = OUT / label / f"{pid}.html"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(inject_library(html), encoding="utf-8")
                page = await browser.new_page(viewport={"width": 1080, "height": 800})
                try:
                    await page.goto(path.resolve().as_uri(), wait_until="load", timeout=20000)
                    await page.wait_for_timeout(200)
                    rows.append({"page": pid, "finished": finished,
                                 "elements": violations(await page.evaluate(ELEMENTS_JS))})
                except Exception as error:  # noqa: BLE001
                    print(f"{label} {pid}: {str(error)[:120]}")
                finally:
                    await page.close()
            report[label] = rows
            print(f"{label}: {len(rows)} pages", flush=True)
        await browser.close()
    (OUT / "report.json").write_text(json.dumps(report), encoding="utf-8")

    quarters = ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))
    for name, key, who in (("Elements off the page", "off_page", "all"),
                           ("Text covered by a shape", "covered", "text"),
                           ("Text overlapping text", "overlap", "text")):
        print(f"\n{name}, % of {'elements' if who == 'all' else 'text elements'} in each quarter of the page "
              "(document order)")
        print(f"{'run':10}{'pages':>6}{'1st':>8}{'2nd':>8}{'3rd':>8}{'4th':>8}{'pages hit':>11}")
        for label, rows in report.items():
            cells = []
            for lo, hi in quarters:
                sel = [e for r in rows for e in r["elements"] if lo <= e["at"] < hi and (who == "all" or e["text"])]
                cells.append(f"{100 * sum(e.get(key, False) for e in sel) / len(sel):>7.1f}%" if sel else f"{'-':>8}")
            hit = sum(any(e.get(key) for e in r["elements"]) for r in rows)
            print(f"{label:10}{len(rows):>6}{''.join(cells)}{hit:>8}/{len(rows):<3}")

    print("\nFirst problem of any kind: median position in the page (0 = first element, 1 = last)")
    for label, rows in report.items():
        firsts = [next((e["at"] for e in r["elements"] if e["off_page"] or e.get("covered") or e.get("overlap")), None)
                  for r in rows]
        hit = [f for f in firsts if f is not None]
        print(f"{label:10}{len(hit):>4}/{len(rows):<3} pages with a problem; "
              + (f"median first at {statistics.median(hit):.2f}" if hit else "none"))


if __name__ == "__main__":
    asyncio.run(main())
