"""Score logged SFT runs. See docs/scaling_evaluation.md for metric scope and optional models."""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapidfuzz import fuzz

from compare_to_targets import LABELS_JS, label_match, pixel_diff
from infographics.backends.factory import load_model_config, make_backend
from infographics.harness.extract import extract_html
from infographics.harness.prompts import Prompt
from infographics.harness.renderer import Renderer
from infographics.harness.symbols import inject_library, strip_library
from infographics.metrics import scaling
from infographics.metrics.embedding import EMBEDDERS, load_encoders, load_image
from infographics.metrics.ocr_text import OcrReader, score_image
from infographics.promptgen.seeds import gold_html, load_seeds, seed_to_record
from infographics.rewards.checklist import score_checklist
from infographics.rewards.page_text import analyze_page
from infographics.rewards.reward import FORBIDDEN, load_reward_config


class EvaluationRenderer(Renderer):
    async def _inspect(self, page, out_png):
        labels = await page.evaluate(LABELS_JS)
        boxes = await page.evaluate("""() => [...document.querySelectorAll('svg use')]
            .filter(e => !e.closest('defs,symbol') && e.checkVisibility({opacityProperty:true,visibilityProperty:true}))
            .map(e => e.getBoundingClientRect()).filter(r => r.width >= 4 && r.height >= 4)
            .map(r => [Math.max(0,r.left), Math.max(0,r.top),
                       Math.min(document.documentElement.scrollWidth,r.right),
                       Math.min(document.documentElement.scrollHeight,r.bottom)])
            .filter(([x,y,r,b]) => r>x && b>y)""")
        return {**await super()._inspect(page, out_png), "labels": labels, "boxes": boxes}


def score_sample(folder, seeds, renderer, temp, config, reader, encoders, judge, args):
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    p = record["prompt"]
    seed = seeds.get(re.sub(r"_v\d+$", "", p["id"]))
    if seed and seed["split"] == "test" and not args.allow_test:
        raise ValueError("Test evaluation requires --allow-test")
    meta = seed_to_record(seed)["meta"] if seed else {}
    prompt = Prompt(p["id"], p["type"], p["text"], tuple(p["required_text"]), meta=meta)
    row = {"prompt_id": prompt.id, "sample": folder.name, "render_ok": 0, "reward": 0.,
           "family": (seed.get("variant_of") or seed["id"]) if seed else prompt.id,
           "split": seed["split"] if seed else "unmapped"}
    raw = folder / "raw_output.txt"
    html = extract_html(raw.read_text(encoding="utf-8")) if raw.exists() else None
    if not html:
        return {**row, "failures": ["no_html"]}
    blocked = [name for name, pattern in FORBIDDEN.items() if pattern.search(html)]
    if blocked:
        return {**row, "failures": blocked}

    png = temp / "output.png"
    result = renderer.render(inject_library(html), png, inspect=True)
    if not result.ok:
        return {**row, "failures": [failure.kind for failure in result.failures]}
    info = result.inspection
    page = analyze_page(info, png)
    check = score_checklist(prompt, html, page, png, config)
    row.update(render_ok=1, reward=round(check.score * check.components["supported"], 6),
               **check.components, unsupported=check.details["unsupported"])
    image = load_image(png).convert("RGB")
    if reader:
        ocr, _ = score_image(image, prompt.required_text, reader)
        row.update(text_fidelity=ocr.text_fidelity, word_recall=ocr.word_recall,
                   phrase_recall=ocr.phrase_recall, missing=ocr.missing)
    if judge:
        items = seed["prompt"]["items"] if seed else [{"label": t} for t in prompt.required_text]
        row.update(scaling.relevance(judge, png, prompt.prompt, items))

    # Only the original prompt has a paired layout. A rephrasing may request a new design.
    paired = seed and prompt.prompt == seed_to_record(seed)["prompt"]
    if paired:
        target = strip_library(gold_html(seed)).strip()
        ref = temp / "reference.png"
        reference = renderer.render(inject_library(target), ref, inspect=True)
        if not reference.ok:
            raise ValueError(f"Invalid reference {prompt.id}: {reference.failures}")
        gold = load_image(ref).convert("RGB")
        other = reference.inspection
        labels, placed, distance = label_match(other["labels"], info["labels"])
        row.update(html_exact=int(html.strip() == target), html_similarity=fuzz.ratio(html.strip(), target)/100,
                   label_recall=labels, placed=placed, label_px=distance,
                   pixel_diff_pct=pixel_diff(png, ref), ssim=scaling.compare_images(image, gold))
        row.update(scaling.svg_metrics(html, target))
        row.update(scaling.icon_metrics(image, info["boxes"], gold, other["boxes"]))
        if args.lpips:
            row["lpips"] = scaling.perceptual_distance(image, gold)
    for name, (embed, text) in encoders.items():
        vectors = embed([image, gold] if paired else [image])
        if paired:
            row[name] = float(vectors[0] @ vectors[1])
        if text and args.prompt_similarity:
            row["prompt_cosine"] = float(vectors[0] @ text(prompt.prompt))
    return row


def summarize(rows):
    """Average samples within prompts, prompts within families, then families equally."""
    summary = {}
    for key in sorted(set().union(*rows)):
        groups = {}
        for row in rows:
            if type(row.get(key)) in (float, int):
                groups.setdefault(row["family"], {}).setdefault(row["prompt_id"], []).append(row[key])
        if groups:
            means = [statistics.mean(statistics.mean(values) for values in prompts.values())
                     for prompts in groups.values()]
            summary[key] = {"mean": statistics.mean(means), "families": len(groups),
                            "samples": sum(len(v) for g in groups.values() for v in g.values())}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--judge", type=Path)
    for flag in ["ocr", "embeddings", "prompt-similarity", "lpips", "allow-test"]:
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    seeds = {"seed_" + seed["id"]: seed for seed in load_seeds()}
    reader = OcrReader() if args.ocr else None
    judge = make_backend(load_model_config(args.judge)) if args.judge else None
    encoders = {name: load_encoders(spec) for name, spec in EMBEDDERS.items()
                if args.embeddings or (name == "siglip" and args.prompt_similarity)}
    config = load_reward_config()["checklist"]
    with EvaluationRenderer() as renderer, TemporaryDirectory() as tmp:
        for run in args.runs:
            rows = []
            for record in sorted(run.glob("*/sample_*/record.json")):
                rows.append(score_sample(record.parent, seeds, renderer, Path(tmp), config,
                                         reader, encoders, judge, args))
            if not rows:
                parser.error(f"No logged samples in {run}")
            (run / "scaling.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            summary = {"metrics": summarize(rows), "judge_errors": sum("judge_error" in r for r in rows),
                       "options": {k: v for k, v in vars(args).items() if k != "runs"}}
            (run / "scaling_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            print(f"{run}: {len(rows)} samples, {sum(r['render_ok'] for r in rows)} passed")


if __name__ == "__main__":
    main()
