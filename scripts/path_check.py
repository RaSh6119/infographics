"""Are the model's free-form drawings learned shapes, copies or noise? (Part 3, hypothesis H4)

    python scripts/path_check.py gold base=runs/seed_val/qwen3.5-9b__t07 \
        v2e5=runs/seed_val/sft_lora_v2-checkpoint-40__t07 ...

H4: figures drawn as raw path data appear once each in the training pages, so the model can only
copy them or make up outlines. Every path (d) and polygon/polyline (points) is reduced to its shape:
commands and coordinates, moved so that it starts at 0,0 and rounded to 10 units (where it sits
and the last digits do not matter). Each shape is compared with every shape in the 24 training
pages (rapidfuzz ratio of the two shape strings):

    copy      >= 90   the same outline as a training shape
    variant   70-90   close to one
    new       < 70    not like any training shape

Only figures (shapes of 20 or more commands and numbers) are compared: short ones, a line or an
arc, would match something by chance. Also per page: the share of the HTML that is path data, paths per page, median length (commands),
and how many paths repeat another path on the same page exactly (runaway loops). "gold" means the
gold pages: the 4 validation pages are the reference for how often a new page reuses training
shapes; the training pages themselves would match 100%. Other arguments are label=run folder.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapidfuzz import fuzz, process  # noqa: E402

from infographics.harness.extract import extract_html  # noqa: E402
from infographics.harness.symbols import strip_library  # noqa: E402

TRAIN = ROOT / "data" / "training" / "overfit_48.jsonl"  # the 24 training pages (and short copies)
VAL = ROOT / "data" / "training" / "sft_val.jsonl"
TOKEN = re.compile(r"[A-Za-z]|-?\d*\.?\d+(?:e-?\d+)?")
PAIRS = {"M", "L", "T", "C", "S", "Q"}  # absolute commands whose numbers are x,y pairs
FIGURE = 20  # shapes this long (commands and numbers) are figures; shorter ones (a line, an arc) match by chance


def shape(kind: str, data: str) -> str | None:
    """The outline without its position: absolute coordinates moved to start at 0,0, rounded to 10."""
    tokens = TOKEN.findall(data)
    if kind == "points":
        tokens = ["M"] + tokens
    out, command, index, x0, y0 = [], None, 0, None, None
    for t in tokens:
        if t.isalpha():
            command, index = t, 0
            out.append(t)
            continue
        try:
            v = float(t)
        except ValueError:
            continue
        if command in PAIRS or (command == "A" and index % 7 in (5, 6)):
            axis = index % 2 if command in PAIRS else (index % 7) - 5
            if x0 is None and axis == 0:
                x0 = v
            if y0 is None and axis == 1:
                y0 = v
            v -= x0 if axis == 0 else (y0 or 0)
        elif command == "H" and x0 is not None:
            v -= x0
        elif command == "V" and y0 is not None:
            v -= y0
        out.append(str(int(round(v / 10))))
        index += 1
    return " ".join(out) if len(out) > 3 else None


def page_shapes(html: str) -> list[str]:
    found = [("d", d) for d in re.findall(r'\sd="([^"]*)"', html)]
    found += [("points", p) for p in re.findall(r'\spoints="([^"]*)"', html)]
    return [s for kind, data in found if (s := shape(kind, data))]


def path_share(html: str) -> float:
    data = sum(len(v) for v in re.findall(r'\s(?:d|points)="([^"]*)"', html))
    return data / max(1, len(html))


def load_html(path: Path) -> dict[str, str]:
    return {r["id"]: strip_library(r["messages"][2]["content"]).strip()
            for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            if not r["id"].endswith("_short")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", help="gold | label=run folder")
    args = parser.parse_args()

    train = load_html(TRAIN)
    library = sorted({s for html in train.values() for s in page_shapes(html) if len(s.split()) >= FIGURE})
    print(f"training figures: {len(library)} distinct, from {len(train)} pages")

    print(f"\n{'run':10}{'pages':>6}{'path share':>11}{'paths/page':>11}{'commands':>10}"
          f"{'figures/page':>13}{'copy':>7}{'variant':>9}{'new':>7}{'repeats on page':>17}")
    for spec in args.runs:
        label = spec.partition("=")[0]
        if spec == "gold":
            pages = load_html(VAL)  # new pages: how much a real new page reuses training shapes
            label = "gold val"
        else:
            pages = {}
            for raw in sorted((ROOT / spec.partition("=")[2]).glob("*/sample_*/raw_output.txt")):
                html = extract_html(raw.read_text(encoding="utf-8"))
                if html is not None:
                    pages[raw.parent.parent.name] = html
        shares, counts, lengths, buckets, repeats, total, figures = [], [], [], Counter(), 0, 0, 0
        for html in pages.values():
            shapes = page_shapes(html)
            shares.append(path_share(html))
            counts.append(len(shapes))
            lengths += [len(s.split()) for s in shapes]
            repeats += sum(c - 1 for c in Counter(shapes).values() if c > 1)
            total += len(shapes)
            for s in (s for s in shapes if len(s.split()) >= FIGURE):
                figures += 1
                best = process.extractOne(s, library, scorer=fuzz.ratio)[1] if library else 0
                buckets["copy" if best >= 90 else "variant" if best >= 70 else "new"] += 1
        n, f = max(1, total), max(1, figures)
        print(f"{label:10}{len(pages):>6}{100 * statistics.mean(shares):>10.0f}%{statistics.mean(counts):>11.1f}"
              f"{statistics.median(lengths) if lengths else 0:>10.0f}"
              f"{figures / max(1, len(pages)):>13.1f}"
              f"{100 * buckets['copy'] / f:>6.0f}%{100 * buckets['variant'] / f:>8.0f}%{100 * buckets['new'] / f:>6.0f}%"
              f"{100 * repeats / n:>16.0f}%")


if __name__ == "__main__":
    main()
