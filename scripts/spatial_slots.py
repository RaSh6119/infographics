"""Assign page 06 pairs to fixed wedges. Run with --preview for local references."""
import argparse
import csv
import json
from math import cos, radians, sin

from spatial_pilot import MODELS, ORDERS, ROOT, SLOTS, STARTS, Renderer, gold_html, load_seeds
from infographics.backends.factory import load_model_config, make_backend

OUT = ROOT / "runs/spatial_slots_06"
# Keep pair IDs independent of the original wedge numbers.
PAIR_IDS = "38517246"
# Centers and longest sides of the eight original SVG groups, in page 06 units.
BOXES = [(625, 563, 329), (933, 544, 306), (1123, 778, 388), (1166, 1092, 317),
         (963, 1224, 378), (609, 1236, 334), (449, 1074, 379), (442, 733, 421)]


def render_slots(html, slots):
    start = html.index('<g transform="scale(1.0825)">')
    bounds = [html.index(marker, start) for marker in STARTS]
    parts = [html[:bounds[0]]]
    for i, slot in enumerate(slots):
        angle = radians(-112.5 + 45 * (slot - 1))
        x, y = 769 + 425 * cos(angle), 915 + 425 * sin(angle)
        cx, cy, size = BOXES[i]
        parts.append(f'<g transform="translate({x},{y}) scale({240/size}) translate(-{cx},-{cy})">'
                     + html[bounds[i]:bounds[i+1]] + '</g>')
    return "".join(parts) + html[bounds[-1]:]


def prompt(items, order):
    lines = ["Assign each picture and label together to one wedge of a clock face.",
             "Slots clockwise from the upper left, given as clock intervals:"]
    lines.extend(f"Slot {i}: {slot}" for i, slot in enumerate(SLOTS, 1))
    lines.append("Required placements:")
    for i, digit in enumerate(PAIR_IDS, 1):
        item = items[int(digit) - 1]
        interval = SLOTS[order.index(digit)]
        lines.append(f"Pair {i}: {item['label']} ({item['depicts']}) belongs at {interval}.")
    lines.append("Return only a JSON array of eight integers in pair order 1 through 8. "
                 "The first integer is the slot for pair 1, and so on. Use each slot 1-8 once.")
    return "\n".join(lines)


def score(task, raw):
    try:
        slots = json.loads(raw)
    except json.JSONDecodeError:
        slots = None
    original = list(range(1, 9))
    valid = (isinstance(slots, list) and all(type(s) is int for s in slots)
             and sorted(slots) == original)
    # Convert the answer back to original component order for scoring and rendering.
    slots = [slots[PAIR_IDS.index(str(i))] for i in original] if valid else []
    target = [ORDERS[task].index(str(i)) + 1 for i in original]
    moved = [i for i in range(8) if target[i] != original[i]]
    return dict(valid=valid, slots=slots, target=target, exact=slots == target,
                correct=sum(a == b for a, b in zip(slots, target)),
                moved_total=len(moved),
                moved_correct=sum(slots[i] == target[i] for i in moved if valid),
                kept_original=sum(slots[i] == original[i] for i in moved if valid))


def main(preview):
    seed = next(s for s in load_seeds() if s["id"] == "06")
    items = seed["prompt"]["items"][:8]
    html = gold_html(seed)
    folder = OUT / "preview" if preview else OUT
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with Renderer() as renderer:
        for model, path in ({"reference": None} if preview else MODELS).items():
            if not preview:
                backend = make_backend(dict(load_model_config(path), max_tokens=128))
            for task, order in ORDERS.items():
                request = prompt(items, order)
                (folder / f"{task}.txt").write_text(request, encoding="utf-8")
                stem = folder / f"{model}_{task}"
                record = stem.with_suffix(".json")
                if preview:
                    raw = json.dumps([order.index(digit) + 1 for digit in PAIR_IDS])
                elif record.exists():
                    saved = json.loads(record.read_text(encoding="utf-8"))
                    if saved["prompt"] != request:
                        raise ValueError(f"Prompt changed for {record}. Archive the previous run first.")
                    raw = saved["answer"]
                else:
                    result = backend.generate([{"role": "user", "content": request}], temperature=0, seed=42)
                    raw = result.text
                    record.write_text(json.dumps(dict(prompt=request, answer=raw, model=backend.model,
                                                      finish_reason=result.finish_reason)), encoding="utf-8")
                scores = score(task, raw)
                rows.append(dict(model=model, task=task, **scores))
                print(model, task, scores["correct"], "/ 8" if scores["valid"] else "invalid")
                if scores["valid"]:
                    page = render_slots(html, scores["slots"])
                    result = renderer.render(page, stem.with_suffix(".png"))
                    if not result.ok:
                        raise RuntimeError(result.failures)
    with (folder / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    main(parser.parse_args().preview)
