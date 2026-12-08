"""GRPO prompts from the gold pages' seeds (see src/infographics/promptgen/seeds.py).

    python scripts/make_seed_prompt_set.py --seed 0

Writes data/prompts/seed_{train,val}.jsonl: each seed's own prompt plus variants (configs/
seed_prompt_space.yaml). Val prompts come only from the held-out seeds, so no val prompt shares a
page with training. The test set is the worksheet (scripts/make_prompt_set.py); "test" seeds are
skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.prompts import load_prompts  # noqa: E402
from infographics.promptgen.seeds import SEEDS_PATH, SPLIT_NAMES, expand_seed, load_seed_space, load_seeds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default=SEEDS_PATH, type=Path)
    parser.add_argument("--space", default=ROOT / "configs" / "seed_prompt_space.yaml", type=Path)
    parser.add_argument("--out-dir", default=ROOT / "data" / "prompts", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    space = load_seed_space(args.space)
    by_split: dict[str, list[dict]] = {"train": [], "val": []}
    for seed in load_seeds(args.seeds):
        split = SPLIT_NAMES[seed["split"]]
        if split == "test" or seed.get("sft_only"):  # sft_only: layout variants of a seed's page
            continue
        rng = random.Random(f"{args.seed}:{seed['id']}")  # one stream per seed: adding a seed changes no other
        records = expand_seed(seed, space, space["per_seed"][split], rng)
        if len(records) < space["per_seed"][split]:
            print(f"  seed {seed['id']}: only {len(records)} distinct prompts")
        by_split[split] += records

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in by_split.items():
        path = args.out_dir / f"seed_{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        loaded = load_prompts(path, allow_test=False)
        per_seed = Counter(p.group for p in loaded)
        print(f"{path.relative_to(ROOT)}: {len(loaded)} prompts from {len(per_seed)} seeds, "
              f"types {dict(sorted(Counter(p.type for p in loaded).items()))}")


if __name__ == "__main__":
    main()
