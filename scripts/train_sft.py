"""SFT warm-up: LoRA on the gold pages, loss on the HTML answer only (plan Phase 2).

    python scripts/train_sft.py --config configs/training/sft_lora.yaml
    python scripts/train_sft.py --config configs/training/sft_lora.yaml --show-example  # check formatting
    python scripts/train_sft.py --config configs/training/sft_lora.yaml --max-steps 2   # quick test

Saves the adapter after every epoch in checkpoints/sft/<run>/checkpoint-<step>/, each with a
model.yaml for scripts/run_setup.py (served by vLLM with --enable-lora). Pick the best epoch by
scoring seed_val with scripts/score_reward.py, not by training loss.

Optional config keys:
    thinking: true   train with Qwen's think block on (for answers with a plan, make_sft_set.py
                     --plans); the written model.yaml then asks for thinking at generation too
    kl_beta: 0.1     add beta x KL(fine-tuned || base) on the answer tokens (training/kl_sft.py)
    save_steps: 20   save a checkpoint every 20 updates instead of every epoch
    save_epochs: [1, 2, 4]   keep only checkpoints at these completed epochs
    validation: path   measure train and validation loss in evaluation mode every epoch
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


def build_trainer(config: dict, out_dir: Path, max_steps: int = -1):
    """The trainer for a training config, with its dataset tokenized. Returns (trainer, model_config),
    model_config with thinking switched on if the config asks for it. Also used by
    scripts/check_targets.py, so the checks see exactly the tokens training sees."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    model_config = load_model_config(ROOT / config["model"])

    if config.get("thinking"):  # think block on, in training and in the served model.yaml
        extra = dict(model_config.get("extra_body", {}))
        extra["chat_template_kwargs"] = {**extra.get("chat_template_kwargs", {}), "enable_thinking": True}
        model_config = {**model_config, "extra_body": extra}

    # Prompt (system + user) and completion (the gold HTML, with any plan as reasoning_content):
    # TRL trains on the completion only.
    template_kwargs = model_config.get("extra_body", {}).get("chat_template_kwargs")  # e.g. thinking off

    def dataset(path):
        rows = []
        for record in sft_rows(ROOT / path):
            messages = record["messages"]
            if "reasoning_content" in messages[2] and not config.get("thinking"):
                sys.exit(f"{path} contains plans but the config doesn't set thinking: true")
            row = {"prompt": messages[:2], "completion": messages[2:]}
            if template_kwargs:
                row["chat_template_kwargs"] = template_kwargs
            rows.append(row)
        return Dataset.from_list(rows)

    train = dataset(config["train"])
    evaluation = None
    if config.get("validation"):
        evaluation = {"train": train, "val": dataset(config["validation"])}

    class SaveEpochs(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_save = state.epoch in config["save_epochs"]
            return control

    trainer_class, extra_args = SFTTrainer, {}
    if config.get("kl_beta"):
        from infographics.training.kl_sft import KLSFTTrainer
        trainer_class, extra_args = KLSFTTrainer, {"kl_beta": float(config["kl_beta"])}

    trainer = trainer_class(
        **extra_args,
        model=model_config["model"],
        train_dataset=train,
        eval_dataset=evaluation,
        callbacks=[SaveEpochs()] if config.get("save_epochs") else None,
        peft_config=LoraConfig(r=config["lora"]["r"], lora_alpha=config["lora"]["alpha"],
                               lora_dropout=config["lora"]["dropout"], target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=str(out_dir),
            model_init_kwargs={"revision": model_config["checkpoint"], "dtype": "bfloat16"},
            learning_rate=config["learning_rate"],
            seed=config.get("seed", 42),
            eval_strategy="epoch" if evaluation else "no",
            per_device_eval_batch_size=1,
            prediction_loss_only=True,
            num_train_epochs=config["epochs"],
            max_steps=max_steps,
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["grad_accum"],
            max_length=config["max_length"],
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=1,
            # save_steps: N saves every N updates instead of every epoch (long runs on tiny sets)
            save_strategy="steps" if config.get("save_steps") else "epoch",
            save_steps=config.get("save_steps") or 500,
            report_to="none",
        ),
    )
    return trainer, model_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name", help="defaults to the config file's name")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early, for a quick test")
    parser.add_argument("--show-example", action="store_true",
                        help="print the first example as the trainer sees it, then stop")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_name = args.run_name or args.config.stem
    out_dir = ROOT / "checkpoints" / "sft" / run_name
    trainer, model_config = build_trainer(config, out_dir, args.max_steps)

    if args.show_example:
        example = trainer.train_dataset[0]
        tokenizer = trainer.processing_class
        print(tokenizer.decode(example["input_ids"]))
        trained = [label for label in example["labels"] if label != -100]
        print(f"\n--- {len(example['input_ids'])} tokens, {len(trained)} trained on. Trained part starts:")
        print(tokenizer.decode(trained[:60]))
        return

    for split, data in (trainer.eval_dataset or {"train": trainer.train_dataset}).items():
        longest = max(len(e["input_ids"]) for e in data)
        if longest >= config["max_length"]:
            sys.exit(f"{split} example has {longest} tokens; raise max_length above it so no answer is cut")

    trainer.train()

    base = f"{model_config['model']} --revision {model_config['checkpoint']}"
    print("\nServe the epochs for evaluation:\n  "
          + write_model_configs(out_dir, run_name, model_config, base, config["lora"]["r"]))


if __name__ == "__main__":
    main()
