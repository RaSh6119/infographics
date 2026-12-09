"""Check the SFT targets as training sees them, without training (target checks, steps 4 and 5).

    CUDA_VISIBLE_DEVICES=0 python scripts/check_targets.py --config configs/training/sft_v3d_hybrid.yaml

Builds the trainer exactly as scripts/train_sft.py does (it loads the model, so it needs a GPU,
but trains nothing), passes each example through the trainer's data collator, and checks:

Step 4, the trained tokens (the ones with a loss):
    html        the answer HTML appears in them exactly, character for character
    reasoning   the think-block text too, if the example has one
    eos         the last trained token is the end-of-turn token, so the model learns to stop
    contiguous  the prompt is all untrained and everything after it is trained (no holes)
    fits        the example is shorter than max_length, so nothing was cut
Each example's trained HTML is saved for opening in a browser.

Step 5, the prompt at training vs at generation:
    prompt      the untrained prefix equals what the chat template builds for generation (system +
                user message, add_generation_prompt, the thinking setting of the served model.yaml)
    system      the system prompt equals what setup s6_finetuned sends today (ft_system_prompt())
    served      each checkpoint's model.yaml asks for the same thinking setting as training

Output: runs/target_check/step4/<example id>.html, report.json, and a summary on screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from infographics.harness.symbols import inject_library  # noqa: E402
from infographics.promptgen.sft import ft_system_prompt  # noqa: E402
from train_sft import build_trainer  # noqa: E402


def first_difference(a: str, b: str) -> dict | None:
    """Where two texts first differ, with some context from each; None if they are equal."""
    if a == b:
        return None
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {"at": at, "lengths": [len(a), len(b)], "trained": a[max(0, at - 80):at + 80],
            "answer": b[max(0, at - 80):at + 80]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-name", help="checkpoints to check; defaults to the config file's name")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "target_check" / "step4")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_name = args.run_name or args.config.stem
    trainer, model_config = build_trainer(config, ROOT / "checkpoints" / "sft" / run_name)
    processor = trainer.processing_class  # Qwen3.5 loads as a vision-language model: a processor
    tokenizer = getattr(processor, "tokenizer", processor)
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    template_kwargs = model_config.get("extra_body", {}).get("chat_template_kwargs", {})
    thinking = bool(template_kwargs.get("enable_thinking"))
    system_now = ft_system_prompt()

    records = [json.loads(line) for line in (ROOT / config["train"]).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if len(records) != len(trainer.train_dataset):
        sys.exit(f"{len(records)} records but {len(trainer.train_dataset)} dataset rows")
    args.out.mkdir(parents=True, exist_ok=True)

    rows, glues, templates_agree = [], {}, []
    for record, example in zip(records, trainer.train_dataset):
        batch = trainer.data_collator([example])
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        trained_at = [i for i, label in enumerate(labels) if label != -100]
        first = trained_at[0] if trained_at else len(ids)
        trained_ids = [ids[i] for i in trained_at]
        trained = tokenizer.decode(trained_ids, skip_special_tokens=False)

        answer = record["messages"][2]
        html, reasoning = answer["content"], answer.get("reasoning_content")
        glue = trained.replace(html.strip(), "[HTML]")
        if reasoning:
            glue = glue.replace(reasoning, "[REASONING]")
        glues[glue] = glues.get(glue, 0) + 1

        # The trained HTML as the model learns it: after the think block, without the end token.
        trained_html = trained.split("</think>")[-1].replace("<|im_end|>", "").strip()
        (args.out / f"{record['id']}.html").write_text(inject_library(trained_html), encoding="utf-8")

        generation = tokenizer.apply_chat_template(record["messages"][:2], tokenize=False,
                                                   add_generation_prompt=True, **template_kwargs)
        if processor is not tokenizer:  # vLLM may use either template: they must agree
            try:
                via_processor = processor.apply_chat_template(record["messages"][:2], tokenize=False,
                                                              add_generation_prompt=True, **template_kwargs)
            except Exception as error:  # noqa: BLE001
                via_processor = f"(processor template failed: {error})"
            templates_agree.append(via_processor == generation)
        prompt = tokenizer.decode(ids[:first], skip_special_tokens=False)
        mismatch = next((i for i, (a, b) in enumerate(zip(prompt, generation)) if a != b),
                        None if len(prompt) == len(generation) else min(len(prompt), len(generation)))

        rows.append({
            "id": record["id"],
            "tokens": len(ids),
            "trained": len(trained_ids),
            # The chat template trims the answer (content|trim), so compare without end whitespace.
            "html": trained_html == html.strip(),
            "html_mismatch": first_difference(trained_html, html.strip()),
            "reasoning": (reasoning in trained) if reasoning else None,
            "eos": eos_id in trained_ids[-2:],  # the template may add "\n" after the end token
            "contiguous": trained_at == list(range(first, first + len(trained_at))),
            "fits": len(ids) < config["max_length"],
            "prompt": mismatch is None,
            "prompt_mismatch": None if mismatch is None else {
                "at": mismatch, "training": prompt[max(0, mismatch - 60):mismatch + 60],
                "generation": generation[max(0, mismatch - 60):mismatch + 60]},
            "system": record["messages"][0]["content"] == system_now,
            "trained_tail": tokenizer.decode(trained_ids[-3:], skip_special_tokens=False),
        })

    served = {}
    for model_yaml in sorted((ROOT / "checkpoints" / "sft" / run_name).glob("checkpoint-*/model.yaml")):
        kwargs = (yaml.safe_load(model_yaml.read_text()).get("extra_body") or {}).get("chat_template_kwargs") or {}
        served[model_yaml.parent.name] = bool(kwargs.get("enable_thinking")) == thinking

    (args.out / "report.json").write_text(json.dumps({"rows": rows, "glue": glues, "served": served}, indent=1))

    checks = ["html", "reasoning", "eos", "contiguous", "fits", "prompt", "system"]
    print(f"\n{'example':18}{'tokens':>7}{'trained':>8}  " + " ".join(f"{c:>10}" for c in checks))
    for r in rows:
        marks = " ".join(f"{('-' if r[c] is None else 'ok' if r[c] else 'FAIL'):>10}" for c in checks)
        print(f"{r['id']:18}{r['tokens']:>7}{r['trained']:>8}  {marks}")
    print("\nPassed: " + ", ".join(
        f"{c} {sum(1 for r in rows if r[c])}/{sum(1 for r in rows if r[c] is not None)}" for c in checks))
    print(f"\nThinking in training: {thinking}. Served model.yaml files with the same setting: "
          f"{sum(served.values())}/{len(served)}" + ("" if served else " (no checkpoints found)"))
    if templates_agree:
        print(f"Processor and tokenizer chat templates give the same prompt: "
              f"{sum(templates_agree)}/{len(templates_agree)}")
    print("\nTrained text around the answer (what besides the answer gets a loss):")
    for glue, count in glues.items():
        print(f"  {count} examples: {glue[:300]!r}" + (" ..." if len(glue) > 300 else ""))
    for r in rows:
        if r["html_mismatch"]:
            m = r["html_mismatch"]
            print(f"\n{r['id']}: trained HTML differs from the answer at character {m['at']} "
                  f"(lengths {m['lengths'][0]} vs {m['lengths'][1]})\n  trained: {m['trained']!r}"
                  f"\n  answer:  {m['answer']!r}")
            break
    for r in rows:
        if r["prompt_mismatch"]:
            m = r["prompt_mismatch"]
            print(f"\n{r['id']}: prompt differs at character {m['at']}\n  training:   {m['training']!r}"
                  f"\n  generation: {m['generation']!r}")
            break
    print(f"\nTrained HTML of each example: {args.out}/<id>.html")


if __name__ == "__main__":
    main()
