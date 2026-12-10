"""Are numbers that follow from the page so far easier for the model than free choices? (Part 3)

    python scripts/derived_values.py runs/token_errors/h1/pages.jsonl

Reads the per-token results of scripts/token_errors.py and groups the gold pages' numbers (outside
path data) by how they relate to the numbers before them with the same role: the same element,
attribute and place in the attribute (translate's first number, say):

    same as last      equals the previous number in that role (a row of icons at one y)
    same as earlier   equals an earlier one, not the last
    even spacing      continues the last step (x = 100, 300, 500 -> 700)
    first             the first number in that role on the page
    other             none of these: a free choice, as far as the page so far tells

If the model used the page so far, the first three would be far easier than "other". Path data (d,
points) is reported apart: its numbers are one shape's outline, not separate placements.

Also checks whether text widths follow a rule: textLength divided by the words' natural width in
Arial (Liberation Sans, the same metrics) at that font size. A ratio that hardly varies means the
width could be measured instead of guessed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from token_errors import ATTR, NOT_NUMBER, NUMBER, TAG, TEXT_ATTRS  # noqa: E402

PATH_ATTRS = {"d", "points"}
RELATIONS = ["same as last", "same as earlier", "even spacing", "first", "other", "path data"]
PAGE_FILES = ["data/training/sft_val.jsonl", "data/training/overfit_48.jsonl"]


def page_numbers(html: str) -> list[dict]:
    """Every number in the attributes of html: its span, value, role and relation to earlier ones."""
    out, history = [], defaultdict(list)
    for m in TAG.finditer(html):
        tag = m.group(0)
        name_match = re.match(r"<\s*([\w:-]+)", tag)
        if tag.startswith("<!--") or not name_match:
            continue
        element = name_match.group(1).lower()
        for a in ATTR.finditer(tag):
            attr = a.group(1).lower()
            if attr in TEXT_ATTRS:
                continue
            value = a.group(3) if a.group(3) is not None else a.group(4)
            start = m.start() + a.start(2) + 1
            masked = [(w.start(), w.end()) for w in NOT_NUMBER.finditer(value)]
            numbers = [n for n in NUMBER.finditer(value) if not any(x <= n.start() < y for x, y in masked)]
            for index, n in enumerate(numbers):
                v = float(n.group(0))
                if attr in PATH_ATTRS:
                    relation = "path data"
                else:
                    seen = history[(element, attr, index)]
                    if not seen:
                        relation = "first"
                    elif v == seen[-1]:
                        relation = "same as last"
                    elif v in seen:
                        relation = "same as earlier"
                    elif len(seen) >= 2 and seen[-1] != seen[-2] and v - seen[-1] == seen[-1] - seen[-2]:
                        relation = "even spacing"
                    else:
                        relation = "other"
                    seen.append(v)
                out.append({"start": start + n.start(), "end": start + n.end(), "value": v, "attr": attr,
                            "element": element, "relation": relation})
    return out


FONTS = {"regular": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "bold": "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"}  # Arial's metrics


def text_width_rule(html: str) -> list[tuple[str, float]]:
    """For each text element that sets textLength and font-size: (its words, textLength divided by
    the words' natural width in Arial at that size, bold if font-weight >= 600)."""
    from PIL import ImageFont

    out = []
    for m in re.finditer(r"<text\b([^>]*)>([^<]*)</text>", html):
        attrs, words = m.group(1), m.group(2).strip()
        length = re.search(r'textLength="([\d.]+)"', attrs)
        size = re.search(r'font-size="([\d.]+)"', attrs)
        weight = re.search(r'font-weight="(\d+|bold)"', attrs)
        if not (length and size and words):
            continue
        bold = weight is not None and (weight.group(1) == "bold" or int(weight.group(1)) >= 600)
        natural = ImageFont.truetype(FONTS["bold" if bold else "regular"], 1000).getlength(words) / 1000
        out.append((words, float(length.group(1)) / (natural * float(size.group(1)))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("pages", type=Path, help="pages.jsonl from scripts/token_errors.py")
    args = parser.parse_args()

    gold = {}
    for path in PAGE_FILES:
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                gold[record["id"]] = record["messages"][2]["content"].strip()

    # per (model, page set): relation -> list of (all digits right, loss of the number)
    groups: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for line in args.pages.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        html = gold[r["page"]]
        text = "".join(r["gold"])
        offset = text.find(html)
        if offset < 0:
            sys.exit(f"{r['page']}: the gold page is not in the saved tokens")
        bounds, pos = [], 0
        for piece in r["gold"]:
            bounds.append((pos - offset, pos + len(piece) - offset))
            pos += len(piece)
        numbers = page_numbers(html)
        # tokens of each number: a sweep, both lists are in page order
        k, key = 0, (r["model"], r["set"] + (" seen" if r["seen"] else ""))
        for number in numbers:
            while k < len(bounds) and bounds[k][1] <= number["start"]:
                k += 1
            j, right, loss = k, True, 0.0
            while j < len(bounds) and bounds[j][0] < number["end"]:
                right = right and r["correct"][j]
                loss += r["loss"][j]
                j += 1
            groups[key][number["relation"]].append((right, loss))

    print(f"\n{'model':8}{'pages':14}{'relation':17}{'numbers':>8}{'% all right':>13}{'mean loss':>11}")
    for (model, page_set), by_relation in groups.items():
        for relation in RELATIONS:
            rows = by_relation.get(relation)
            if rows:
                print(f"{model:8}{page_set:14}{relation:17}{len(rows):>8}"
                      f"{100 * sum(ok for ok, _ in rows) / len(rows):>12.1f}%{statistics.mean(l for _, l in rows):>11.3f}")
        print()

    print("Text widths: textLength / the words' natural width in Arial (1.000 = exactly the natural width)")
    every = []
    for pid in sorted(gold):
        if pid.endswith("_short") or not pid[-1].isdigit():  # copies and variants repeat their page
            continue
        for words, ratio in text_width_rule(gold[pid]):
            every.append(ratio)
            print(f"  {pid:10}{ratio:7.3f}  {words[:50]}")
    if len(every) > 1:
        print(f"  all: mean {statistics.mean(every):.3f}, spread (sd) {statistics.stdev(every):.3f}, "
              f"{len(every)} texts")

if __name__ == "__main__":
    main()
