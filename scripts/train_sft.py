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

    trainer = SFTTrainer(
        model=model_config["model"],
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=config["lora"]["r"], lora_alpha=config["lora"]["alpha"],
                               lora_dropout=config["lora"]["dropout"], target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(out_dir),
            model_init_kwargs={"revision": model_config["checkpoint"], "torch_dtype": "bfloat16"},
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
        mask = example.get("completion_mask") or [1] * len(example["input_ids"])
        trained = [t for t, m in zip(example["input_ids"], mask) if m]
        print(f"\n--- {len(example['input_ids'])} tokens, {len(trained)} trained on. Trained part starts:")
        print(tokenizer.decode(trained[:60]))
        return

    longest = max(len(e["input_ids"]) for e in trainer.train_dataset)
    if longest >= config["max_length"]:
        sys.exit(f"an example has {longest} tokens; raise max_length above it so no answer is cut")

    trainer.train()

    # One model config per saved epoch, for evaluation with scripts/run_setup.py.
    for checkpoint in sorted(out_dir.glob("checkpoint-*")):
        served = f"{run_name}-{checkpoint.name}"
        (checkpoint / "model.yaml").write_text(yaml.safe_dump({
            **model_config,
            "name": served,
            "model": served,
            "checkpoint": f"{model_config['checkpoint']}+{checkpoint.relative_to(ROOT)}",
        }, sort_keys=False), encoding="utf-8")
    modules = " ".join(f"{run_name}-{c.name}={c}" for c in sorted(out_dir.glob("checkpoint-*")))
    print(f"\nServe the epochs for evaluation:\n  vllm serve {model_config['model']} "
          f"--revision {model_config['checkpoint']} --enable-lora --max-lora-rank {config['lora']['r']} "
          f"--lora-modules {modules}")


if __name__ == "__main__":
    main()
