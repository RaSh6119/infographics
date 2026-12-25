"""Run the 101-image experiment. See docs/scaling_generation.md."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infographics.backends.factory import load_model_config
from infographics.harness.prompts import load_prompts
from infographics.promptgen.seeds import load_seeds, seed_to_record

# Lowest validation loss among saved checkpoints. Step 30 for SFT-10 and
# step 96 for SFT-32 were evaluated but not saved.
STEPS = {1: 10, 5: 30, 10: 40, 20: 40, 25: 50, 32: 64}
BASE = ROOT / "configs/models/qwen3_5_9b.yaml"
MODELS = {"baseline": BASE}
for size, step in STEPS.items():
    MODELS[f"scaling_{size}"] = ROOT / f"checkpoints/sft/scaling_{size}/checkpoint-{step}/model.yaml"


def prompt_sets():
    seeds = {s["id"]: s for s in load_seeds()}
    groups = {
        "reproduction": [seed_to_record(seeds[i]) for i in ("06", "01", "13", "17", "n01")],
        "modified": [],
        "validation": [seed_to_record(seeds[i]) for i in ("04", "07", "09", "11")],
        "test": [seed_to_record(seeds[i]) for i in ("20", "21", "22")],
    }
    original = groups["reproduction"][0]["prompt"]
    # Reserve v101-v103 to avoid reusing the existing seed_train variant IDs.
    for number, change in enumerate(("rephrase", "layout", "less_guidance"), 101):
        record = seed_to_record(seeds["06"], f"seed_06_v{number:03}", variant={"change": change})
        if change == "rephrase":
            record["prompt"] = (
                "Design a patient infographic for people taking daily HIV treatment. "
                "Illustrate eight ways to stay healthy and the outcome they support. "
                "Keep the title and labels exactly as supplied.\n\n" + original[original.index("Title:"):]
            )
        elif change == "layout":
            lines = original.splitlines()
            index = next(i for i, line in enumerate(lines) if line.startswith("Layout:"))
            lines[index] = ("Layout: arrange the eight steps in two rows of four illustrated cards. "
                            "Place the outcome in a full-width panel underneath.")
            record["prompt"] = "\n".join(lines)
        else:
            record = seed_to_record(seeds["06"], record["id"], hide=("layout", "pictures"),
                                    variant=record["meta"]["variant"])
            record["prompt"] = ("Choose the layout and illustrations yourself. " + record["prompt"])
        groups["modified"].append(record)
    return groups


def serve():
    base = load_model_config(BASE)
    modules = []
    for name, path in MODELS.items():
        if name == "baseline":
            continue
        model = load_model_config(path)
        if model["model"] != f"{name}-{path.parent.name}" or not (path.parent / "adapter_config.json").is_file():
            sys.exit(f"Check adapter files and model name in {path.parent}")
        modules.append(f"{model['model']}={path.parent}")
    subprocess.run(["vllm", "serve", base["model"], "--revision", base["checkpoint"],
                    "--enable-lora", "--max-lora-rank", "16", "--max-loras", str(len(modules)),
                    "--lora-modules", *modules], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "serve", "generate", "test"])
    action = parser.parse_args().action
    if action == "serve":
        serve()
        return

    folder = ROOT / "runs/scaling_inputs"
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    for group, records in prompt_sets().items():
        if action != "prepare" and (group == "test") != (action == "test"):
            continue
        path = folder / f"scaling_{group}.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        if path.exists() and path.read_text(encoding="utf-8") != content:
            sys.exit(f"Prompt set changed: {path}. Archive the old inputs and runs before continuing.")
        path.write_text(content, encoding="utf-8")
        prompts = load_prompts(path, allow_test=group == "test")
        count = 0
        for name, model in MODELS.items():
            ids = [p.id for p in prompts]
            if group == "reproduction" and name == "scaling_1":
                ids = ["seed_06"]
            count += len(ids)
            if action != "prepare":
                subprocess.run([sys.executable, str(ROOT / "scripts/run_setup.py"),
                                "--setup", "s6_finetuned", "--model", str(model),
                                "--prompts", str(path), "--prompt-ids", ",".join(ids),
                                "--samples", "1", "--run-name", name], check=True)
        print(f"{group}: {len(prompts)} prompts, {count} planned generations")
        total += count
    print(f"Total planned: {total}")


if __name__ == "__main__":
    main()
