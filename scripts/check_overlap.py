"""Check that the test set doesn't repeat what training saw.

    python scripts/check_overlap.py
    python scripts/check_overlap.py --train data/prompts/seed_train.jsonl data/prompts/seed_val.jsonl \
        --test data/prompts/worksheet_test.jsonl --threshold 90 --max-share 0.5

A test label matches when it is the same as a training label, or nearly (rapidfuzz ratio at or
above --threshold, after lower-casing and dropping punctuation). A test prompt is flagged when its
title matches a training title, or when more than --max-share of its labels match. Topic overlap
alone (both mention HIV, pills, doctors) is expected and allowed. Exits 1 if anything is flagged.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.prompts import load_prompts  # noqa: E402


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w%+=]+", " ", text.casefold()).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", type=Path,
                        default=[ROOT / "data/prompts/seed_train.jsonl", ROOT / "data/prompts/seed_val.jsonl"])
    parser.add_argument("--test", type=Path, default=ROOT / "data/prompts/worksheet_test.jsonl")
    parser.add_argument("--threshold", type=float, default=90)
    parser.add_argument("--max-share", type=float, default=0.5)
    args = parser.parse_args()

    train = [p for path in args.train for p in load_prompts(path, allow_test=False)]
    test = load_prompts(args.test, allow_test=True)
    train_titles = sorted({norm(p.required_text[0]) for p in train})
    train_labels = sorted({norm(t) for p in train for t in p.required_text[1:]})

    def match(text: str, choices: list[str]) -> tuple[str, float] | None:
        hit = process.extractOne(norm(text), choices, scorer=fuzz.ratio, score_cutoff=args.threshold)
        return (hit[0], hit[1]) if hit else None

    flagged, matched_labels = [], {}
    for prompt in test:
        title_hit = match(prompt.required_text[0], train_titles)
        labels = prompt.required_text[1:]
        hits = {label: h for label in labels if (h := match(label, train_labels))}
        matched_labels.update(hits)
        share = len(hits) / len(labels) if labels else 0.0
        if title_hit or share > args.max_share:
            flagged.append((prompt.id, title_hit, share, hits))

    print(f"{len(test)} test prompts against {len(train)} training prompts "
          f"({len(train_titles)} titles, {len(train_labels)} labels)")
    if matched_labels:
        print("test labels that also appear in training:")
        for label, (hit, score) in sorted(matched_labels.items()):
            print(f"  {label!r} ~ {hit!r} ({score:.0f})")
    for ident, title_hit, share, hits in flagged:
        print(f"FLAGGED {ident}: title match {title_hit}, {share:.0%} of labels match")
    if flagged:
        sys.exit(1)
    print("no test prompt flagged")


if __name__ == "__main__":
    main()
