"""Assign icon-label pairs to fixed slots. Use --multi for the five-page follow-up."""
import argparse
import csv
import json
import re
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


def score(task, raw, pair_ids=PAIR_IDS, orders=ORDERS):
    try:
        slots = json.loads(raw)
    except json.JSONDecodeError:
        slots = None
    original = list(range(1, len(pair_ids) + 1))
    valid = (isinstance(slots, list) and all(type(s) is int for s in slots)
             and sorted(slots) == original)
    # Convert the answer back to original component order for scoring and rendering.
    slots = [slots[pair_ids.index(str(i))] for i in original] if valid else []
    target = [orders[task].index(str(i)) + 1 for i in original]
    moved = [i for i in range(len(original)) if target[i] != original[i]]
    return dict(valid=valid, slots=slots, target=target, exact=slots == target,
                correct=sum(a == b for a, b in zip(slots, target)),
                moved_total=len(moved),
                moved_correct=sum(slots[i] == target[i] for i in moved if valid),
                kept_original=sum(slots[i] == original[i] for i in moved if valid))


# First movable item (zero-based), columns, presentation A/B, swap and shuffle.
# Orders list original components in destination slot order, left to right by row.
PAGES = {
    "01": (0, 4, "38517246", "64271583", "17345628", "67418253"),
    "17": (0, 3, "362514", "415263", "153426", "645132"),
    "19": (0, 3, "524163", "361425", "623451", "351624"),
    "n01": (1, 3, "213", "132", "321", "231"),
    "n02": (2, 3, "246135", "531642", "124356", "462513"),
}


def grid_prompt(seed, pairs, order):
    first, cols, *_ = PAGES[seed["id"]]
    columns = {3: ["left", "middle", "right"],
               4: ["far left", "inner left", "inner right", "far right"]}[cols]
    rows = [""] if len(order) == cols else ["top ", "bottom "]
    positions = [row + col for row in rows for col in columns]
    lines = [seed["prompt"]["title"], "Assign each listed picture and label together to one slot."]
    lines.extend(f"Slot {i}: {pos}" for i, pos in enumerate(positions, 1))
    lines.append("Required placements:")
    for i, digit in enumerate(pairs, 1):
        item = seed["prompt"]["items"][first + int(digit) - 1]
        lines.append(f"Pair {i}: {item['label']} ({item['depicts']}) belongs at {positions[order.index(digit)]}.")
    lines.append(f"Return only a JSON array of {len(order)} integers in pair order. "
                 f"The first integer is the slot for pair 1, and so on. Use each slot 1-{len(order)} once.")
    return "\n".join(lines)


def render_grid(page, html, slots):
    # Move whole SVG groups. Only the staggered circles on 01 vary in size.
    markers = {"01": '<circle class="ring" cx="([.0-9]+)" cy="([.0-9]+)" r="([.0-9]+)"',
               "17": '<rect x="(\\d+)" y="(\\d+)" width="486"',
               "19": '<rect x="(\\d+)" y="(\\d+)" width="318"',
               "n01": '<rect x="([.0-9]+)" y="([.0-9]+)" width="318.0"',
               "n02": '<circle cx="([.0-9]+)" cy="([.0-9]+)" r="44"'}
    head, body = html.split("</defs>", 1)
    groups = list(re.finditer(markers[page], body))
    if len(groups) != len(slots):
        raise ValueError(f"Check SVG group boundaries on {page}")
    end = {"01": "<!-- Code -->", "n02": '<rect x="715.0"'}.get(page, "</svg>")
    bounds = [m.start() for m in groups] + [body.index(end, groups[-1].end())]
    parts = [head, "</defs>", body[:bounds[0]]]
    for i, slot in enumerate(slots):
        x, y, *radius = map(float, groups[i].groups())
        tx, ty, *dest = map(float, groups[slot-1].groups())
        scale = dest[0] / radius[0] if radius else 1
        parts.append(f'<g transform="translate({tx},{ty}) scale({scale}) translate({-x},{-y})">'
                     + body[bounds[i]:bounds[i+1]] + '</g>')
    return "".join(parts) + body[bounds[-1]:]


def cases(seeds, multi):
    if not multi:
        items = seeds["06"]["prompt"]["items"][:8]
        for task, order in ORDERS.items():
            yield "06", "", task, PAIR_IDS, ORDERS, prompt(items, order)
        return
    for page, (_, _, a, b, swap, shuffle) in PAGES.items():
        orders = dict(original="12345678"[:len(a)], swap=swap, shuffle=shuffle)
        for variant, pairs in (("A", a), ("B", b)):
            for task, order in orders.items():
                yield page, variant, task, pairs, orders, grid_prompt(seeds[page], pairs, order)


def main(preview, multi=False):
    seeds = {seed["id"]: seed for seed in load_seeds()}
    folder = ROOT / "runs/spatial_slots_multi" if multi else OUT
    if preview:
        folder = folder / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with Renderer() as renderer:
        for model, path in ({"reference": None} if preview else MODELS).items():
            trained = set()
            if multi and model.startswith("scaling_"):
                data = ROOT / f"data/training/scaling/sft_{model.split('_')[1]}.jsonl"
                trained = {json.loads(line)["id"] for line in data.read_text(encoding="utf-8").splitlines()}
            if not preview:
                backend = make_backend(dict(load_model_config(path), max_tokens=128))
            for page, variant, task, pairs, orders, request in cases(seeds, multi):
                name = f"{page}_{variant}_{task}" if multi else task
                (folder / f"{name}.txt").write_text(request, encoding="utf-8")
                stem = folder / f"{model}_{name}"
                record = stem.with_suffix(".json")
                if preview:
                    raw = json.dumps([orders[task].index(digit) + 1 for digit in pairs])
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
                scores = score(task, raw, pairs, orders)
                meta = dict(page=page, variant=variant, pairs=pairs, seen=f"seed_{page}" in trained,
                            total=len(pairs)) if multi else {}
                rows.append(dict(model=model, task=task, **meta, **scores))
                print(model, name, scores["correct"], f"/ {len(pairs)}" if scores["valid"] else "invalid")
                if scores["valid"]:
                    html = gold_html(seeds[page])
                    output = (render_grid(page, html, scores["slots"]) if multi
                              else render_slots(html, scores["slots"]))
                    result = renderer.render(output, stem.with_suffix(".png"))
                    if not result.ok:
                        raise RuntimeError(result.failures)
    with (folder / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--multi", action="store_true")
    args = parser.parse_args()
    main(args.preview, args.multi)
