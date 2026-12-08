"""Write the SFT warm-up set from the gold pages (see src/infographics/promptgen/sft.py).

    python scripts/make_sft_set.py
    python scripts/make_sft_set.py --short-copies   # also a short-prompt copy of each train page

Writes data/training/sft_{train,val}.jsonl (gitignored), one chat per line in the messages format
TRL's SFTTrainer reads: {"id", "split", "messages": [system, user, assistant]}. Every answer is
rendered once, with the symbol library injected, and must pass the render gate.

--short-copies adds, for each train page, a copy whose prompt leaves out the main message and the
pictures (like the worksheet test prompts), with the same answer. Train rows then go to
sft_train_short.jsonl (configs/training/sft_lora_v2.yaml); sft_val.jsonl is unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.harness.renderer import Renderer  # noqa: E402
from infographics.harness.symbols import inject_library  # noqa: E402
from infographics.promptgen.seeds import SEEDS_PATH, load_seeds  # noqa: E402
from infographics.promptgen.sft import ft_system_prompt, sft_example  # noqa: E402

CHARS_PER_TOKEN = 3.0  # rough, for SVG-heavy HTML; measure with the real tokenizer on the server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default=SEEDS_PATH, type=Path)
    parser.add_argument("--out-dir", default=ROOT / "data" / "training", type=Path)
    parser.add_argument("--short-copies", action="store_true", help="add a short-prompt copy of each train page")
    args = parser.parse_args()

    system = ft_system_prompt()
    seeds = load_seeds(args.seeds)
    examples = [sft_example(seed, system, args.seeds.parent) for seed in seeds]
    if args.short_copies:
        examples += [sft_example(seed, system, args.seeds.parent, short=True)
                     for seed in seeds if seed["split"] == "train"]
    scratch = args.out_dir / "sft_check"
    scratch.mkdir(parents=True, exist_ok=True)
    with Renderer() as renderer:
        for example in examples:
            result = renderer.render(inject_library(example["messages"][2]["content"]),
                                     scratch / f"{example['id']}.png")
            if not result.ok:
                sys.exit(f"{example['id']}: the SFT answer fails the render gate: {result.failures}")

    print(f"system prompt: {len(system)} chars (~{len(system) / CHARS_PER_TOKEN:.0f} tokens)")
    for split in ("train", "val"):
        rows = [e for e in examples if e["split"] == split]
        name = "train_short" if split == "train" and args.short_copies else split
        path = args.out_dir / f"sft_{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        answers = [len(r["messages"][2]["content"]) for r in rows]
        print(f"{path.relative_to(ROOT)}: {len(rows)} examples; answer length {min(answers)}-{max(answers)} "
              f"chars (~{min(answers) / CHARS_PER_TOKEN:.0f}-{max(answers) / CHARS_PER_TOKEN:.0f} tokens)")


if __name__ == "__main__":
    main()
