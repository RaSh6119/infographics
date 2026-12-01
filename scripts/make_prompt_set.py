"""Generate the worksheet prompt set (the held-out test set) and lock it.

    python scripts/make_prompt_set.py --per-blueprint 5 --seed 0

Every fact group in data/facts/prep_worksheet.yaml is in the test split; training and validation
prompts come from the gold pages instead (scripts/make_seed_prompt_set.py). A split with no
prompts is not written.

Writes data/prompts/<name>_test.jsonl (gitignored: it carries the clinic worksheet's content) and
data/prompts/<name>_test.sha256 (tracked). The hash file is how the test split stays
locked: tests/test_promptgen.py fails if the test file changes after the hash was recorded, and this
script refuses to overwrite a locked test split unless --relock is given.

Every record is read back through the harness loader, so a set that writes is a set that loads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.prompts import load_prompts  # noqa: E402
from infographics.promptgen import generate_records, load_fact_bank, load_prompt_space  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--facts", default=ROOT / "data/facts/prep_worksheet.yaml", type=Path)
    parser.add_argument("--space", default=ROOT / "configs/prompt_space.yaml", type=Path)
    parser.add_argument("--out-dir", default=ROOT / "data/prompts", type=Path)
    parser.add_argument("--name", default="worksheet", help="file prefix (default worksheet)")
    parser.add_argument("--per-blueprint", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-draft", action="store_true",
                        help="use unapproved blueprints (pipeline tests only; do not train on these)")
    parser.add_argument("--relock", action="store_true",
                        help="overwrite an existing locked test split and record its new hash")
    args = parser.parse_args()

    bank = load_fact_bank(args.facts)
    space = load_prompt_space(args.space)
    records = generate_records(bank, space, args.per_blueprint, args.seed, args.allow_draft)

    hash_path = args.out_dir / f"{args.name}_test.sha256"
    if hash_path.exists() and not args.relock:
        sys.exit(f"{hash_path} exists: the test split is locked. Pass --relock to replace it.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = args.out_dir / f"{args.name}_{split}.jsonl"
        rows = [r for r in records if r["split"] == split]
        if not rows:
            path.unlink(missing_ok=True)
            continue
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        loaded = load_prompts(path, allow_test=True)
        types = Counter(p.type for p in loaded)
        print(f"{path.relative_to(ROOT)}: {len(loaded)} prompts, "
              f"{len({p.group for p in loaded})} groups, types {dict(sorted(types.items()))}")

    if args.allow_draft:
        # A draft set is for testing the pipeline, so it doesn't lock the test split.
        print("WARNING: built from unapproved blueprints; test split NOT locked. "
              "Regenerate after review before training.")
        return
    test_path = args.out_dir / f"{args.name}_test.jsonl"
    hash_path.write_text(f"{sha256(test_path)}  {test_path.name}\n", encoding="utf-8")
    print(f"locked {test_path.name}: {hash_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
