"""Token lengths of the SFT examples and GRPO prompts with a model's own tokenizer, to set the
training length limits.

    python scripts/measure_tokens.py --model configs/models/qwen3_5_9b.yaml

Needs transformers (downloads only the tokenizer).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from infographics.backends.factory import load_model_config  # noqa: E402
from infographics.training.data import grpo_rows, sft_rows  # noqa: E402


def count(tokenizer, messages: list[dict], generation_prompt: bool) -> int:
    # Render to text, then count: apply_chat_template(tokenize=True) returns a dict in newer
    # transformers, so its len() would be the number of keys.
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                         enable_thinking=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="a file in configs/models/")
    parser.add_argument("--sft", nargs="+", type=Path,
                        default=[ROOT / "data/training/sft_train.jsonl", ROOT / "data/training/sft_val.jsonl"])
    parser.add_argument("--prompts", nargs="+", type=Path,
                        default=[ROOT / "data/prompts/seed_train.jsonl", ROOT / "data/prompts/seed_val.jsonl"])
    args = parser.parse_args()

    config = load_model_config(args.model)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["checkpoint"])

    answers, totals = [], []
    for path in args.sft:
        for row in sft_rows(path):
            prompt = count(tokenizer, row["messages"][:2], generation_prompt=True)
            total = count(tokenizer, row["messages"], generation_prompt=False)
            answers.append(total - prompt)
            totals.append(total)
    prompts = [count(tokenizer, row["prompt"], generation_prompt=True)
               for path in args.prompts for row in grpo_rows(path)[0]]

    print(f"{config['name']} tokenizer")
    print(f"SFT examples ({len(totals)}): answer min {min(answers)}, max {max(answers)}; "
          f"whole example max {max(totals)}")
    print(f"GRPO prompts ({len(prompts)}): min {min(prompts)}, max {max(prompts)}")
    print(f"Suggested: SFT max_length >= {max(totals)}, GRPO max_prompt_length >= {max(prompts)}, "
          f"max_completion_length >= {max(answers)} plus headroom")


if __name__ == "__main__":
    main()
