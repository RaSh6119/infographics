"""Copies of model configs with fixed decoding settings, for scripts/run_setup.py.

    python scripts/make_sampling_configs.py --run overfit_10 --name greedy --temperature 0
    python scripts/make_sampling_configs.py --run overfit_10 --name t07 --temperature 0.7 --top-p 0.8 --top-k 20
    python scripts/make_sampling_configs.py --model configs/models/qwen3_5_9b.yaml --name greedy --temperature 0

--run takes every checkpoints/sft/<run>/checkpoint-*/model.yaml (written by train_sft.py; add
--checkpoints 60,300 to pick some); --model takes one config, e.g. the untrained model. Each copy is
written to checkpoints/sampling/<model name>__<name>.yaml and prints its run_setup.py --run-name,
the same name. Thinking stays as the source config sets it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checkpoints" / "sampling"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a training run in checkpoints/sft/")
    source.add_argument("--model", type=Path, help="one model config")
    parser.add_argument("--checkpoints", help="comma-separated steps to keep, e.g. 60,300 (default: all)")
    parser.add_argument("--name", required=True, help="suffix for the copies, e.g. greedy or t07")
    parser.add_argument("--temperature", type=float, required=True, help="0 = greedy")
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--max-tokens", type=int, default=12288, help="default: as the earlier t07 runs")
    args = parser.parse_args()

    if args.run:
        sources = sorted((ROOT / "checkpoints" / "sft" / args.run).glob("checkpoint-*/model.yaml"),
                         key=lambda p: int(p.parent.name.split("-")[1]))
        if args.checkpoints:
            keep = {f"checkpoint-{s.strip()}" for s in args.checkpoints.split(",")}
            sources = [p for p in sources if p.parent.name in keep]
    else:
        sources = [args.model if args.model.is_absolute() else ROOT / args.model]
    if not sources:
        raise SystemExit("no model configs found")

    OUT.mkdir(parents=True, exist_ok=True)
    for path in sources:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        extra = dict(config.get("extra_body") or {})
        for key, value in (("top_p", args.top_p), ("top_k", args.top_k)):
            if value is not None:
                extra[key] = value
            else:
                extra.pop(key, None)
        config.update({"temperature": args.temperature, "max_tokens": args.max_tokens, "extra_body": extra})
        name = f"{config['name']}__{args.name}"
        out = OUT / f"{name}.yaml"
        out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"{out.relative_to(ROOT)}  (--run-name {name})")


if __name__ == "__main__":
    main()
