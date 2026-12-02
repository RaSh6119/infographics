"""Make saved LoRA checkpoints usable by scripts/run_setup.py."""

from __future__ import annotations

from pathlib import Path

import yaml


def write_model_configs(out_dir: Path, run_name: str, model_config: dict, base: str, rank: int) -> str:
    """Write a model.yaml into every out_dir/checkpoint-*, and return the vLLM command that serves
    them. base is what vLLM loads: a model id with its --revision, or a local folder."""
    checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
    for checkpoint in checkpoints:
        served = f"{run_name}-{checkpoint.name}"
        (checkpoint / "model.yaml").write_text(yaml.safe_dump({
            **model_config, "name": served, "model": served,
            "checkpoint": f"{model_config['checkpoint']}+{checkpoint}",
        }, sort_keys=False), encoding="utf-8")
    modules = " ".join(f"{run_name}-{c.name}={c}" for c in checkpoints)
    return f"vllm serve {base} --enable-lora --max-lora-rank {rank} --lora-modules {modules}"
