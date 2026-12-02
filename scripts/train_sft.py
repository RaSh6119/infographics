"""SFT warm-up: LoRA on the gold pages, loss on the HTML answer only (plan Phase 2).

    python scripts/train_sft.py --config configs/training/sft_lora.yaml
    python scripts/train_sft.py --config configs/training/sft_lora.yaml --show-example  # check formatting
    python scripts/train_sft.py --config configs/training/sft_lora.yaml --max-steps 2   # quick test

Saves the adapter after every epoch in checkpoints/sft/<run>/checkpoint-<step>/, each with a
model.yaml for scripts/run_setup.py (served by vLLM with --enable-lora). Pick the best epoch by
scoring seed_val with scripts/score_reward.py, not by training loss.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.backends.factory import load_model_config  # noqa: E402
from infographics.training.data import sft_rows  # noqa: E402
from infographics.training.serving import write_model_configs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name", help="defaults to the config file's name")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick test")
    parser.add_argument("--show-example", action="store_true",
                        help="print the first example as the trainer sees it, then stop")
    args = parser.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = load_model_config(ROOT / config["model"])
    run_name = args.run_name or args.config.stem
    out_dir = ROOT / "checkpoints" / "sft" / run_name

    # Prompt (system + user) and completion (the gold HTML): TRL trains on the completion only.
    rows = [{"prompt": r["messages"][:2], "completion": r["messages"][2:]} for r in sft_rows(ROOT / config["train"])]
    template_kwargs = model_config.get("extra_body", {}).get("chat_template_kwargs")  # e.g. thinking off
    if template_kwargs:
        rows = [{**row, "chat_template_kwargs": template_kwargs} for row in rows]

    trainer = SFTTrainer(
        model=model_config["model"],
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=config["lora"]["r"], lora_alpha=config["lora"]["alpha"],
                               lora_dropout=config["lora"]["dropout"], target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(out_dir),
            model_init_kwargs={"revision": model_config["checkpoint"], "dtype": "bfloat16"},
            learning_rate=config["learning_rate"],
            num_train_epochs=config["epochs"],
            max_steps=args.max_steps,
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["grad_accum"],
            max_length=config["max_length"],
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=1,
            save_strategy="epoch",
            report_to="none",
        ),
    )

    if args.show_example:
        example = trainer.train_dataset[0]
        tokenizer = trainer.processing_class
        print(tokenizer.decode(example["input_ids"]))
        trained = [label for label in example["labels"] if label != -100]
        print(f"\n--- {len(example['input_ids'])} tokens, {len(trained)} trained on. Trained part starts:")
        print(tokenizer.decode(trained[:60]))
        return

    longest = max(len(e["input_ids"]) for e in trainer.train_dataset)
    if longest >= config["max_length"]:
        sys.exit(f"an example has {longest} tokens; raise max_length above it so no answer is cut")

    trainer.train()

    base = f"{model_config['model']} --revision {model_config['checkpoint']}"
    print("\nServe the epochs for evaluation:\n  "
          + write_model_configs(out_dir, run_name, model_config, base, config["lora"]["r"]))


if __name__ == "__main__":
    main()
