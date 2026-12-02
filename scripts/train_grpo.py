"""GRPO from the best SFT epoch, with the fine-tuning reward (plan Phase 3).

    # GPU 1: the judge server (see configs/judges/). GPU 0:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_grpo.py --config configs/training/grpo.yaml --max-steps 2
    CUDA_VISIBLE_DEVICES=0 python scripts/train_grpo.py --config configs/training/grpo.yaml
    ... --no-judge    # checklist-only reward: Ablation 2, or a test without the judge server

Each step writes pages_per_prompt pages for prompts_per_step prompts, scores them all together (so
the judge sees whole groups), then updates a new LoRA on top of the merged SFT model. Adapters go to
checkpoints/grpo/<run>/checkpoint-<step>/; every page's scores and some sample pages to rewards/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.backends.factory import load_model_config  # noqa: E402
from infographics.rewards.reward import InfographicReward, load_reward_config  # noqa: E402
from infographics.rewards.visual_judge import judge_from_config  # noqa: E402
from infographics.training.data import grpo_rows  # noqa: E402
from infographics.training.serving import write_model_configs  # noqa: E402


def merge_sft(model_config: dict, adapter: Path) -> Path:
    """The base model with the SFT adapter merged in, saved once per adapter."""
    merged = ROOT / "checkpoints" / "merged" / f"{adapter.parent.name}-{adapter.name}"
    if (merged / "DONE").exists():
        return merged
    from peft import PeftModel
    from transformers import AutoProcessor
    from trl.trainer.utils import create_model_from_path  # the class TRL trained, so the adapter fits

    model = create_model_from_path(model_config["model"], revision=model_config["checkpoint"], dtype="bfloat16")
    PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().save_pretrained(merged)
    AutoProcessor.from_pretrained(model_config["model"], revision=model_config["checkpoint"]).save_pretrained(merged)
    (merged / "DONE").touch()
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name", help="defaults to the config file's name")
    parser.add_argument("--max-steps", type=int, help="override the config, for a quick test")
    parser.add_argument("--no-judge", action="store_true", help="checklist-only reward")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = load_model_config(ROOT / config["model"])
    adapter = ROOT / config["sft_adapter"]
    run_name = args.run_name or args.config.stem + ("_nojudge" if args.no_judge else "")
    out_dir = ROOT / "checkpoints" / "grpo" / run_name
    pages = config["prompts_per_step"] * config["pages_per_prompt"]
    if not adapter.exists():
        sys.exit(f"{adapter} doesn't exist; set sft_adapter to the best SFT epoch")
    if out_dir.exists():
        sys.exit(f"{out_dir} exists; pass another --run-name")
    if pages % config["batch_size"]:
        sys.exit("batch_size must divide prompts_per_step x pages_per_prompt")

    rows, prompts = grpo_rows(ROOT / config["prompts"])
    reward_config = load_reward_config(ROOT / config["reward"])
    if args.no_judge:
        reward_config["w_visual"] = 0.0
    judge = judge_from_config(reward_config["judge"]) if reward_config["w_visual"] > 0 else None
    reward = InfographicReward({p.id: p for p in prompts}, reward_config, out_dir / "rewards", judge=judge)

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    base = merge_sft(model_config, adapter)
    batches = pages // config["batch_size"]
    trainer = GRPOTrainer(
        model=str(base),
        reward_funcs=[reward],
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=config["lora"]["r"], lora_alpha=config["lora"]["alpha"],
                               target_modules="all-linear", task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=str(out_dir),
            model_init_kwargs={"dtype": "bfloat16"},
            learning_rate=config["learning_rate"],
            max_steps=args.max_steps or config["max_steps"],
            num_generations=config["pages_per_prompt"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=batches,  # one update per step ...
            steps_per_generation=batches,         # ... from pages generated and scored together
            max_completion_length=config["max_completion"],
            temperature=config["temperature"],
            beta=config["kl_beta"],
            chat_template_kwargs=model_config.get("extra_body", {}).get("chat_template_kwargs"),
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=config["vllm_memory"],
            vllm_max_model_length=config["max_model_length"],
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=1,
            save_steps=config["save_every"],
            report_to="none",
        ),
    )
    try:
        trainer.train()
    finally:
        reward.close()
        if judge is not None:
            print("judge:", judge.stats.to_dict())
    print("\nServe the checkpoints for evaluation:\n  "
          + write_model_configs(out_dir, run_name, model_config, str(base), config["lora"]["r"]))


if __name__ == "__main__":
    main()
