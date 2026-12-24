"""Build six nested full-prompt SFT datasets with python scripts/make_scaling_sets.py."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.promptgen.seeds import load_seeds
from infographics.promptgen.sft import ft_system_prompt, sft_example

# Each group adds to the previous subset.
ADDITIONS = {
    1: ["06"],
    5: ["01", "13", "17", "n01"],
    10: ["02", "10", "15", "18", "n03"],
    20: ["03", "05", "08", "12", "14", "16", "19", "n02", "n04", "n05"],
    25: ["n06", "n07", "n08", "17a", "18a"],
    32: ["17b", "17c", "18b", "18c", "19a", "19b", "19c"],
}


def main():
    all_seeds = load_seeds()
    seeds = {s["id"]: s for s in all_seeds if s["split"] == "train"}
    system = ft_system_prompt()
    output = ROOT / "data" / "training" / "scaling"
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for size, ids in ADDITIONS.items():
        for sid in ids:
            example = sft_example(seeds[sid], system)
            rows[sid] = json.dumps(example, ensure_ascii=False)
        if len(rows) != size:
            raise ValueError(f"Expected {size} distinct training examples, got {len(rows)}")
        path = output / f"sft_{size}.jsonl"
        path.write_text("\n".join(rows.values()) + "\n", encoding="utf-8")
        print(f"{path.name}: {size} examples")

    validation = [sft_example(s, system) for s in all_seeds if s["split"] == "heldout"]
    path = output / "sft_val.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in validation), encoding="utf-8")
    print(f"{path.name}: {len(validation)} validation examples")


if __name__ == "__main__":
    main()
