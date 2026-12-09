"""Overfitting tests (target checks, Part 2): training sets of 1, 10 and 48 examples, and the prompts
to generate them from.

    python scripts/make_overfit_sets.py

Built from data/training/sft_train_short_hybrid.jsonl (committed) with the think block removed, so
the answers are the plain HTML (the v3a format: same prompts and HTML as every v3 run). Writes:

    data/training/overfit_1.jsonl    page 06 (illustration style, mid-length)
    data/training/overfit_10.jsonl   10 approved pages, full prompts
    data/training/overfit_48.jsonl   all 48 examples (24 pages, full and short prompts)
    data/prompts/overfit_eval.jsonl  the 15 approved pages' full prompts, from seed_train.jsonl (the
                                     SFT prompts are identical to these): a model's training pages
                                     plus the ones it never saw, as a control

Used by configs/training/overfit_*.yaml.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "training" / "sft_train_short_hybrid.jsonl"
SEED_TRAIN = ROOT / "data" / "prompts" / "seed_train.jsonl"

SUBSETS = {
    "overfit_1": ["seed_06"],
    # 8 illustration pages and 2 card pages, as in the full training set; includes page 06
    "overfit_10": ["seed_01", "seed_02", "seed_05", "seed_06", "seed_08", "seed_10", "seed_13",
                   "seed_14", "seed_17", "seed_19"],
    "overfit_48": None,  # everything
}


def main() -> None:
    records = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    for record in records:
        record["messages"][2].pop("reasoning_content", None)
    by_id = {r["id"]: r for r in records}

    for name, ids in SUBSETS.items():
        chosen = records if ids is None else [by_id[i] for i in ids]
        path = ROOT / "data" / "training" / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(chosen)} examples")

    approved = [r["id"] for r in records if not r["id"].endswith("_short") and r["id"][-1].isdigit()]
    prompts = {json.loads(line)["id"]: line for line in SEED_TRAIN.read_text(encoding="utf-8").splitlines()}
    for pid in approved:  # generation must see exactly the training prompt
        if json.loads(prompts[pid])["prompt"] != by_id[pid]["messages"][1]["content"]:
            raise SystemExit(f"{pid}: seed_train prompt differs from the SFT prompt")
    out = ROOT / "data" / "prompts" / "overfit_eval.jsonl"
    out.write_text("".join(prompts[pid] + "\n" for pid in approved), encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(approved)} prompts ({', '.join(approved)})")


if __name__ == "__main__":
    main()
