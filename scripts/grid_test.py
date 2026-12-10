"""How much precision do the pages need? Round the gold pages' coordinates to a grid (Part 3).

    python scripts/grid_test.py                 # grids 1, 5, 10 and 20 units
    python scripts/grid_test.py --grids 2 10 50

H1 found the tens and units digits of coordinates close to a guess on new pages. If the pages
survive rounding to 10 units, those digits carry nothing a reader would see, and a format in grid
units (write 12 for 120) drops a token per number, and with it the hardest digit.

Rounded: x, y, cx, cy, r, rx, ry, width, height, x1..y2, dx, dy, points, path data (not the flags of
arcs), the arguments of translate() and the centre of rotate(). Kept: scale factors, rotation angles,
viewBox, font sizes and all other numbers. Coordinates are in each element's own frame, so inside a
scale(0.5) group 10 units are 5 on the page; the pixel difference is the measure that counts.

For each grid and gold page: share of pixels that change (both rendered with the shared symbols,
as the scorer does), and the coordinate digits a grid-unit format would save, as a share of the
page's tokens (Qwen writes one digit per token). Renders go to runs/grid_test/.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_to_targets import pixel_diff, render  # noqa: E402
from token_errors import ATTR, NUMBER, TAG  # noqa: E402

from infographics.harness.symbols import strip_library  # noqa: E402
from infographics.promptgen.seeds import gold_html, load_seeds  # noqa: E402

PAGES = [f"seed_{i:02d}" for i in range(1, 20)]  # the 19 approved pages (no test pages)
PLAIN = {"x", "y", "cx", "cy", "r", "rx", "ry", "width", "height", "x1", "y1", "x2", "y2", "dx", "dy",
         "points"}
OUT = ROOT / "runs" / "grid_test"


def rounded(text: str, grid: float) -> str:
    value = round(float(text) / grid) * grid
    return str(int(value)) if grid >= 1 else f"{value:g}"


def grid_digits(text: str, grid: float) -> int:
    """Digits the number takes when written in grid units (120 on a 10 grid -> 12: 2 digits)."""
    return len(str(abs(int(round(float(text) / grid)))))


def numbers_to_round(attr: str, value: str) -> list[re.Match]:
    """The numbers in one attribute value that are positions or sizes."""
    if attr in PLAIN:
        return list(NUMBER.finditer(value))
    if attr == "d":
        keep, command, index = [], None, 0
        for m in re.finditer(r"[A-Za-z]|" + NUMBER.pattern, value):
            if m.group(0).isalpha():
                command, index = m.group(0), 0
                continue
            if not (command in "Aa" and index % 7 in (2, 3, 4)):  # arc: rotation, large-arc, sweep
                keep.append(m)
            index += 1
        return keep
    if attr == "transform":
        keep = []
        for call in re.finditer(r"(translate|rotate)\s*\(([^)]*)\)", value):
            args = list(NUMBER.finditer(value, call.start(2), call.end(2)))
            keep += args if call.group(1) == "translate" else args[1:]  # rotate: centre, not angle
        return keep
    return []


def snap(html: str, grid: float) -> tuple[str, int, int]:
    """html with its coordinates on the grid; also (coordinate digits, digits in grid units)."""
    edits, digits, grid_total = [], 0, 0
    for m in TAG.finditer(html):
        for a in ATTR.finditer(m.group(0)):
            attr = a.group(1).lower()
            value = a.group(3) if a.group(3) is not None else a.group(4)
            start = m.start() + a.start(2) + 1
            for n in numbers_to_round(attr, value):
                digits += sum(c.isdigit() for c in n.group(0))
                grid_total += grid_digits(n.group(0), grid)
                edits.append((start + n.start(), start + n.end(), rounded(n.group(0), grid)))
    for s, e, new in sorted(edits, reverse=True):
        html = html[:s] + new + html[e:]
    return html, digits, grid_total


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--grids", nargs="+", type=float, default=[1, 5, 10, 20])
    args = parser.parse_args()

    from playwright.async_api import async_playwright
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    seeds = {f"seed_{s['id']}": s for s in load_seeds()}
    rows = []
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for pid in PAGES:
            html = strip_library(gold_html(seeds[pid])).strip()
            tokens = len(tokenizer(html, add_special_tokens=False)["input_ids"])
            base_png = OUT / pid / "gold.png"
            await render(browser, html, base_png)
            for grid in args.grids:
                snapped, digits, in_grid = snap(html, grid)
                png = OUT / pid / f"grid_{grid:g}.png"
                await render(browser, snapped, png)
                rows.append({"page": pid, "grid": grid, "pixels": pixel_diff(png, base_png), "tokens": tokens,
                             "coord_digits": digits, "saved": digits - in_grid})
            print(f"{pid}: {tokens} tokens, " + ", ".join(
                f"grid {r['grid']:g}: {r['pixels']:.2f}% px, -{100 * r['saved'] / tokens:.1f}% tokens"
                for r in rows if r["page"] == pid), flush=True)
        await browser.close()

    print(f"\n{'grid':>6}{'pages':>8}{'pixels changed: mean':>23}{'max':>8}{'  worst page':14}"
          f"{'coord digits saved':>20}{'tokens saved':>14}")
    for grid in args.grids:
        for label, keep in (("all", lambda r: True), ("illustr.", lambda r: r["page"] <= "seed_14"),
                            ("cards", lambda r: r["page"] >= "seed_15")):
            sel = [r for r in rows if r["grid"] == grid and keep(r)]
            worst = max(sel, key=lambda r: r["pixels"])
            print(f"{grid:>6g}{label:>8}{statistics.mean(r['pixels'] for r in sel):>22.2f}%"
                  f"{worst['pixels']:>7.2f}%  {worst['page']:12}"
                  f"{100 * sum(r['saved'] for r in sel) / sum(r['coord_digits'] for r in sel):>19.1f}%"
                  f"{100 * sum(r['saved'] for r in sel) / sum(r['tokens'] for r in sel):>13.1f}%")


if __name__ == "__main__":
    asyncio.run(main())
