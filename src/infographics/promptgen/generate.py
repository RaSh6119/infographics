"""Turn fact-bank blueprints into prompt records: blueprint x title x item subset x audience x
design notes x call to action.

Facts come only from the blueprints' labels, so a generated prompt never states anything the fact
bank doesn't. Generation is deterministic for a given seed. Each blueprint's split is its group's,
so the held-out test set never shares a fact group with training.

These prompts are the held-out test set; the model is trained on the gold pages' seed prompts
(promptgen/seeds.py). So the text follows the seed prompts' format, minus the parts the worksheet
has no source for (main message, picture descriptions), which training variants also drop
sometimes:

    Create an HIV infographic for patients.

    Title: Getting Started on PrEP Pills
    Layout: 4 steps in order.
    Labels (use as labels only, spelled exactly):
    - Blood work and HIV test
    ...
    Call to action (use as a label): Talk with your provider
    Design notes: Use gender-neutral figures.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from infographics.harness.prompts import INFOGRAPHIC_TYPES, SAFE_ID, SPLITS

MAX_LABEL_WORDS = 8  # the style asks for 1-6; a little slack for labels like "Vaginal sex or ..."
LABELS_HEADER = "Labels (use as labels only, spelled exactly):"
MAX_ATTEMPTS_PER_PROMPT = 50  # sampling stops early when a blueprint has few distinct prompts


@dataclass(frozen=True)
class Blueprint:
    id: str
    group: str
    type: str
    approved: bool
    titles: tuple[str, ...]
    items: tuple[Any, ...]  # strings, or (label, value) pairs for statistical and timeline
    sides: tuple[tuple[str, tuple[str, ...]], ...]  # comparison only
    pick: tuple[int, int] | None
    clarifier: str | None
    cta_options: tuple[str, ...]
    clinic_specific: bool


@dataclass(frozen=True)
class FactBank:
    version: int
    groups: dict[str, str]  # group -> split
    blueprints: tuple[Blueprint, ...]

    def split_of(self, blueprint: Blueprint) -> str:
        return self.groups[blueprint.group]


@dataclass(frozen=True)
class PromptSpace:
    audiences: tuple[str, ...]
    cultural_notes: tuple[str, ...]
    notes_per_prompt: tuple[int, int]
    calls_to_action: tuple[str, ...]


def _check_label(text: Any, where: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: labels must be non-empty strings, got {text!r}")
    if text != text.strip() or "\n" in text:
        raise ValueError(f"{where}: label {text!r} has stray whitespace")
    if len(text.split()) > MAX_LABEL_WORDS:
        raise ValueError(f"{where}: label {text!r} is longer than {MAX_LABEL_WORDS} words")
    return text


def _parse_blueprint(raw: dict, groups: dict[str, str]) -> Blueprint:
    where = f"blueprint {raw.get('id')!r}"
    if not isinstance(raw.get("id"), str) or not SAFE_ID.fullmatch(raw["id"]):
        raise ValueError(f"{where}: id must use only letters, digits, _ and -")
    if raw.get("type") not in INFOGRAPHIC_TYPES:
        raise ValueError(f"{where}: unknown type {raw.get('type')!r}")
    if raw.get("group") not in groups:
        raise ValueError(f"{where}: group {raw.get('group')!r} is not listed under groups")
    if not raw.get("source"):
        raise ValueError(f"{where}: every blueprint must quote its worksheet source")
    kind = raw["type"]

    titles = tuple(_check_label(t, where) for t in raw.get("titles") or [])
    if not titles:
        raise ValueError(f"{where}: needs at least one title")

    items: tuple[Any, ...] = ()
    sides: tuple[tuple[str, tuple[str, ...]], ...] = ()
    if kind == "comparison":
        raw_sides = raw.get("sides") or []
        if len(raw_sides) != 2:
            raise ValueError(f"{where}: a comparison needs exactly two sides")
        sides = tuple(
            (_check_label(s.get("name"), where), tuple(_check_label(i, where) for i in s.get("items") or []))
            for s in raw_sides
        )
        if any(not side_items for _, side_items in sides):
            raise ValueError(f"{where}: each side needs items")
    elif kind in ("statistical", "timeline"):
        for pair in raw.get("items") or []:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"{where}: {kind} items are [label, value] pairs")
        items = tuple((_check_label(a, where), _check_label(b, where)) for a, b in raw["items"])
    else:
        items = tuple(_check_label(i, where) for i in raw.get("items") or [])
    if kind != "comparison" and not items:
        raise ValueError(f"{where}: needs items")

    pick = raw.get("pick")
    if pick is not None:
        if kind not in ("list", "comparison"):
            raise ValueError(f"{where}: pick is only for lists and comparisons")
        shortest = min(len(s[1]) for s in sides) if sides else len(items)
        if not (isinstance(pick, list) and len(pick) == 2 and 1 <= pick[0] <= pick[1] <= shortest):
            raise ValueError(f"{where}: pick must be [min, max] within the number of items")
        pick = (pick[0], pick[1])

    clarifier = raw.get("clarifier")
    if clarifier is not None:
        _check_label(clarifier, where)
    return Blueprint(
        id=raw["id"],
        group=raw["group"],
        type=kind,
        approved=bool(raw.get("approved", False)),
        titles=titles,
        items=items,
        sides=sides,
        pick=pick,
        clarifier=clarifier,
        cta_options=tuple(_check_label(c, where) for c in raw.get("cta_options") or []),
        clinic_specific=bool(raw.get("clinic_specific", False)),
    )


def load_fact_bank(path: str | Path) -> FactBank:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    groups = data.get("groups") or {}
    bad = {g: s for g, s in groups.items() if s not in SPLITS}
    if bad:
        raise ValueError(f"{path}: unknown splits {bad}")
    blueprints = tuple(_parse_blueprint(raw, groups) for raw in data.get("blueprints") or [])
    ids = [b.id for b in blueprints]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate blueprint ids {duplicates}")
    unused = set(groups) - {b.group for b in blueprints}
    if unused:
        raise ValueError(f"{path}: groups with no blueprint: {sorted(unused)}")
    return FactBank(version=int(data.get("version", 0)), groups=dict(groups), blueprints=blueprints)


def load_prompt_space(path: str | Path) -> PromptSpace:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    low, high = data.get("cultural_notes_per_prompt", [0, 0])
    notes = tuple(data.get("cultural_notes") or [])
    if not 0 <= low <= high <= len(notes):
        raise ValueError(f"{path}: cultural_notes_per_prompt out of range")
    space = PromptSpace(
        audiences=tuple(data.get("audiences") or []),
        cultural_notes=notes,
        notes_per_prompt=(low, high),
        calls_to_action=tuple(_check_label(c, str(path)) for c in data.get("calls_to_action") or []),
    )
    if not space.audiences or not space.calls_to_action:
        raise ValueError(f"{path}: needs audiences and calls_to_action")
    return space


def layout_line(kind: str, content: tuple[Any, ...]) -> str:
    """The "Layout:" line, in the seed prompts' words, from the blueprint type."""
    if kind == "statistical":
        return "key figures, each value shown with its label"
    if kind == "timeline":
        return "a timeline in this order, each time shown with its label"
    if kind == "process":
        return f"{len(content)} steps in order"
    if kind == "comparison":
        (a, _), (b, _) = content
        return f"two sides compared, {a} and {b}, each side with its own labels"
    return f"list of {len(content)} items, each with its own illustration"


def render_prompt(
    blueprint: Blueprint,
    title: str,
    content: tuple[Any, ...],
    audience: str,
    notes: tuple[str, ...],
    call_to_action: str,
) -> tuple[str, list[str]]:
    """Return the prompt text and its required text, in the order it appears.

    content is the chosen items, or for a comparison the chosen (name, items) sides.
    """
    lines = [f"Create an HIV infographic for {audience}.", "", f"Title: {title}"]
    lines.append(f"Layout: {layout_line(blueprint.type, content)}.")
    lines.append(LABELS_HEADER)
    required = [title]

    if blueprint.type == "comparison":
        for name, side_items in content:
            lines.append(f"- {name}")
            lines += [f"  - {item}" for item in side_items]
            required += [name, *side_items]
    else:
        for item in content:
            if blueprint.type in ("statistical", "timeline"):
                label, value = item
                lines.append(f"- {label}: {value}")
                required += [label, value]
            else:
                lines.append(f"- {item}")
                required.append(item)

    if blueprint.clarifier:  # e.g. "Preventing HIV from sex" under a key figure
        lines.append(f"- {blueprint.clarifier}")
        required.append(blueprint.clarifier)
    lines.append(f"Call to action (use as a label): {call_to_action}")
    required.append(call_to_action)
    if notes:
        lines.append(f"Design notes: {' '.join(notes)}")
    return "\n".join(lines), list(dict.fromkeys(required))


def _choose_content(blueprint: Blueprint, rng: random.Random) -> tuple[Any, ...]:
    if blueprint.type == "comparison":
        sides = blueprint.sides
        if blueprint.pick is None:
            return sides
        lengths = {len(items) for _, items in sides}
        count = rng.randint(*blueprint.pick)
        if len(lengths) == 1:  # parallel rows: keep the same rows on both sides
            keep = sorted(rng.sample(range(lengths.pop()), count))
            return tuple((name, tuple(items[i] for i in keep)) for name, items in sides)
        return tuple(
            (name, tuple(items[i] for i in sorted(rng.sample(range(len(items)), count))))
            for name, items in sides
        )
    if blueprint.pick is None:
        return blueprint.items
    count = rng.randint(*blueprint.pick)
    keep = sorted(rng.sample(range(len(blueprint.items)), count))
    return tuple(blueprint.items[i] for i in keep)


def generate_records(
    bank: FactBank,
    space: PromptSpace,
    per_blueprint: int,
    seed: int,
    allow_draft: bool = False,
) -> list[dict[str, Any]]:
    """per_blueprint distinct prompts for each blueprint (fewer if it has fewer combinations)."""
    drafts = [b.id for b in bank.blueprints if not b.approved]
    if drafts and not allow_draft:
        raise ValueError(
            f"{len(drafts)} blueprints are not approved yet ({', '.join(drafts[:5])}...). "
            "Approve them in the fact bank, or pass allow_draft for a pipeline test."
        )

    records = []
    for blueprint in bank.blueprints:
        # Seeded per blueprint, so editing one blueprint doesn't reshuffle the others' prompts.
        rng = random.Random(f"{seed}:{blueprint.id}")
        split = bank.split_of(blueprint)
        ctas = blueprint.cta_options or space.calls_to_action
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_blueprint and attempts < per_blueprint * MAX_ATTEMPTS_PER_PROMPT:
            attempts += 1
            title = rng.choice(blueprint.titles)
            content = _choose_content(blueprint, rng)
            audience = rng.choice(space.audiences)
            notes = tuple(rng.sample(space.cultural_notes, rng.randint(*space.notes_per_prompt)))
            cta = rng.choice(ctas)
            text, required = render_prompt(blueprint, title, content, audience, notes, cta)
            if text in seen:
                continue
            seen.add(text)
            records.append(
                {
                    "id": f"{split}_{blueprint.id}_{len(seen):03d}",
                    "type": blueprint.type,
                    "prompt": text,
                    "required_text": required,
                    "audience": audience,
                    "cultural_notes": list(notes),
                    "call_to_action": cta,
                    "allowed_icons": [],
                    "split": split,
                    "group": blueprint.group,
                    "meta": {
                        "blueprint": blueprint.id,
                        "fact_bank_version": bank.version,
                        "approved": blueprint.approved,
                        "clinic_specific": blueprint.clinic_specific,
                        "seed": seed,
                    },
                }
            )
    return records
