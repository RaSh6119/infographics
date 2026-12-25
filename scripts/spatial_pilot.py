"""Page 06 position pilot. Run prepare, generate, then score. See docs/spatial_pilot.md."""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

from generate_scaling import MODELS, ROOT
from infographics.harness.prompts import load_prompts
from infographics.harness.renderer import Renderer
from infographics.promptgen.seeds import gold_html, load_seeds, seed_to_record

INPUT = ROOT / "runs/spatial_inputs"
RUNS = ROOT / "runs/spatial_06"
PROMPTS = INPUT / "spatial_06.jsonl"
# Each digit identifies the original component occupying this clockwise slot.
ORDERS = {"original": "12345678", "swap": "62345178", "shuffle": "61732584"}
SLOTS = ["10:30–12", "12–1:30", "1:30–3", "3–4:30", "4:30–6", "6–7:30", "7:30–9", "9–10:30"]

# Page 06 uses both inline drawings and symbol references. Bound each drawing by its
# first element. Offsets in the original SVG units preserve upright text and icon sizes.
STARTS = ['<text font-size="34"', '<circle cx="930"', '<use href="#group"',
          '<use href="#exercise"', '<rect x="822"', '<circle cx="600"',
          '<use href="#doctor"', '<use href="#therapy"', '<polygon points="1447.0']
# Source component, destination slot -> icon dx/dy and label dx/dy.
MOVES = {
    ("1", "6"): (0, 618, 15, 964),
    ("6", "1"): (20, -615, 18, -950),
    ("1", "2"): (235, -30, 315, -26),
    ("2", "5"): (-12, 772, 74, 763),
    ("3", "4"): (-19, 296, -20, 142),
    ("4", "8"): (-864, -324, -535, -270),
    ("5", "6"): (-290, 0, -390, 0),
    ("7", "3"): (830, -403, 490, -145),
    ("8", "7"): (6, 365, 12, 132),
}


def translate(svg, x, y):
    return f'<g transform="translate({x},{y})">{svg}</g>'


def reference(html, order):
    start = html.index('<g transform="scale(1.0825)">')
    bounds = [html.index(marker, start) for marker in STARTS]
    parts = [html[:bounds[0]]]
    for i, (a, b) in enumerate(zip(bounds, bounds[1:]), 1):
        block = html[a:b]
        target = order.index(str(i)) + 1
        if target == i:
            parts.append(block)
            continue
        label, = re.findall(r"<text\b.*?</text>", block, re.S)
        icon = block.replace(label, "")
        dx, dy, tx, ty = MOVES[str(i), str(target)]
        if i == 3:  # Place the table below the label in the lower-right wedge.
            split = icon.index('<use href="#friends"')
            icon = translate(icon[:split], 29, 44) + icon[split:]
        if i == 5:  # Move the cross above the figures on the right edge of the left wedge.
            split = icon.index("<circle")
            icon = translate(icon[:split], 145, 0) + icon[split:]
        parts.extend([translate(icon, dx, dy), translate(label, tx, ty)])
    return "".join(parts) + html[bounds[-1]:]


def prepare():
    INPUT.mkdir(parents=True, exist_ok=True)
    seed = next(s for s in load_seeds() if s["id"] == "06")
    base = seed_to_record(seed)
    labels = [item["label"] for item in seed["prompt"]["items"][:8]]
    prompts = []
    with Renderer() as renderer:
        for name, order in ORDERS.items():
            html = reference(gold_html(seed), order)
            (INPUT / f"{name}.html").write_text(html, encoding="utf-8")
            render = renderer.render(html, INPUT / f"{name}.png")
            if not render.ok:
                sys.exit(str(render.failures))
            if name == "original":
                continue
            positions = "\n".join(f"- {slot}: {labels[int(i)-1]}" for slot, i in zip(SLOTS, order))
            request = (
                "\n\nPut the circle on the left and the arrow and Undetectable outcome on the right. "
                "Use eight equal wedges. Put each label and its matching picture together inside "
                "the specified wedge. Keep everything upright. Clock positions below refer to the "
                "circle, with 12 at the top and 3 on the right. Do not print clock times.\n" + positions
            )
            prompts.append({**base, "id": f"spatial_06_{name}", "prompt": base["prompt"] + request})
    PROMPTS.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts), encoding="utf-8")
    print(f"{len(load_prompts(PROMPTS))} prompts x {len(MODELS)} models. References in {INPUT}")
    RUNS.mkdir(parents=True, exist_ok=True)
    sheet = RUNS / "review.csv"
    if not sheet.exists():
        with sheet.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "task", "part", *labels])
            for model in MODELS:
                for task in ("swap", "shuffle"):
                    for part in ("icon", "label"):
                        writer.writerow([model, task, part, *([""] * 8)])


def generate():
    for model, config in MODELS.items():
        subprocess.run([sys.executable, str(ROOT / "scripts/run_setup.py"),
                        "--setup", "s6_finetuned", "--model", str(config), "--prompts", str(PROMPTS),
                        "--samples", "1", "--run-name", model], check=True)


def metrics(task, icons, labels):
    """One observed wedge per component in original order. M/O/A never earn credit."""
    target = ORDERS[task]
    moved = [i for i, digit in enumerate(target, 1) if str(i) != digit]
    scores = {}
    for name, values in (("icon", icons), ("label", labels)):
        if len(values) != 8 or any(v not in set("12345678MOA") for v in values):
            raise ValueError(f"Fill all eight {name} cells with 1–8, M, O or A")
        positions = [v for v in values if v.isdigit()]
        if len(set(positions)) != len(positions):
            raise ValueError(f"Multiple {name}s in one wedge: mark the collision A")
        for status, code in (("missing", "M"), ("outside", "O"), ("ambiguous", "A")):
            scores[f"{name}_{status}"] = values.count(code)
        for key, order in (("target", target), ("original", ORDERS["original"])):
            errors = []
            for i in moved:
                slot = order.index(str(i)) + 1
                if values[i-1].isdigit():
                    delta = abs(int(values[i-1]) - slot)
                    errors.append(min(delta, 8-delta) * 45)
            scores[f"{name}_{key}_rate"] = errors.count(0) / len(moved)
            scores[f"{name}_{key}_degrees"] = sum(errors) / len(errors) if errors else None
    def correct(i):
        return icons[i-1] == labels[i-1] == str(target.index(str(i)) + 1)
    scores["moved_pairs_correct"] = sum(correct(i) for i in moved)
    scores["moved_pairs_total"] = len(moved)
    scores["pair_accuracy"] = scores["moved_pairs_correct"] / len(moved)
    scores["all_pairs_correct"] = sum(correct(i) for i in range(1, 9))
    return scores


def score():
    with (RUNS / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        reviews = {(m, task, part): values for m, task, part, *values in reader}
    rows = []
    for model in MODELS:
        for task in ("swap", "shuffle"):
            folder = RUNS / model / f"spatial_06_{task}" / "sample_1"
            record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
            ok = record["render"]["ok"]
            icons, labels = (reviews[model, task, part] for part in ("icon", "label"))
            if not ok:
                icons = labels = ["M"] * 8
            try:
                scores = metrics(task, icons, labels)
            except ValueError as exc:
                sys.exit(f"{model} {task}: {exc}")
            rows.append(dict(model=model, task=task, render_ok=ok,
                             finish_reason=record["extra"]["finish_reason"], **scores))
    with (RUNS / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} pages in {RUNS / 'scores.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "generate", "score"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "generate":
        generate()
    else:
        score()
