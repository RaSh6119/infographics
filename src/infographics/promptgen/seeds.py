"""Turn the project's hand-made infographics into prompts and SFT targets.

data/infographics_html/ holds the gold pages (NN_name.html) and seeds.jsonl, one record per page
describing what it shows:

    {"id": "02", "source_file": "02_....html", "split": "train" | "heldout" | "test",
     "prompt": {"title", "topic", "audience", "key_message", "items": [{"label", "depicts"}],
                "structure", "call_to_action", "cultural_notes", "allowed_icons", "page_code", ...},
     "review_notes": "..."}

seeds.jsonl is kept as written; this module adapts it:

- "heldout" becomes the "val" split. The worksheet prompt set is the test split; "test" seeds
  (approved pages on worksheet topics) are reference pages for it, never used in training.
- An item label is what the page means, not always text drawn on it. seed_labels() turns labels
  into the phrases the page must show: "(start)" is a picture and is dropped; "Mild: Dizziness"
  is two labels; "Monday … Sunday" is the seven days; "AM / PM" and "0, 200, ..., 1,000" are
  several labels; a trailing "(...)" is a note, not text.
- call_to_action is guidance in the prompt, not a required label (04's is a sentence).
- target_topic (17-22) is the exact prompt that produced the page; it is the seed's own prompt.
- variant_of / sft_only: a Claude-generated layout variant of another seed's page (variants/), with
  its own layout line. Used for SFT only, so GRPO prompts don't count the topic several times.
  Variants are still built from the fields above.
- allowed_icons name SVG symbols inside the gold pages, not setup 3 icon ids, so they go in meta;
  Prompt.allowed_icons would make the reward try to inline them.

normalize_gold_html() makes a gold page follow the system prompt's output contract, so it can be
an SFT target and be scored by the reward: no web fonts, Arial, 1080 px wide, no page code.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SEED_DIR = Path(__file__).resolve().parents[3] / "data" / "infographics_html"
SEEDS_PATH = SEED_DIR / "seeds.jsonl"
SPLIT_NAMES = {"train": "train", "heldout": "val", "val": "val", "test": "test"}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PAGE_WIDTH_PX = 1080

_NUMBER_LIST = re.compile(r"^[>\d][\d,.>]*(, [>\d][\d,.>]*)+$")
_TRAILING_NOTE = re.compile(r"\s*\([^)]*\)$")
_ARROWS = re.compile(r"[↑↓→←]")


def load_seeds(path: str | Path = SEEDS_PATH) -> list[dict]:
    seeds = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split") not in SPLIT_NAMES:
            raise ValueError(f"{Path(path).name}:{number}: unknown split {record.get('split')!r}")
        if record["prompt"].get("language", "en") != "en":
            raise ValueError(f"{Path(path).name}:{number}: only English seeds are supported")
        seeds.append(record)
    return seeds


def split_label(label: str) -> list[str]:
    """The phrases a page shows for one seed item label (see the module docstring)."""
    label = label.strip()
    if label.startswith("(") and label.endswith(")"):
        return []
    if "…" in label:
        first, _, last = label.partition("…")
        first, last = first.strip(), last.strip()
        if first in DAYS and last in DAYS:
            return list(DAYS[DAYS.index(first) : DAYS.index(last) + 1])
    label = _TRAILING_NOTE.sub("", label)
    if _NUMBER_LIST.match(label):
        return [part.strip() for part in re.split(r", (?=[>\d])", label)]
    if _ARROWS.search(label):
        return [p.strip() for p in re.split(r"\s{2,}", _ARROWS.sub("", label)) if p.strip()]
    if " / " in label:
        return [p.strip() for p in label.split(" / ")]
    if ": " in label:
        head, _, tail = label.partition(": ")
        return [head.strip(), *split_label(tail)]
    return [label] if label else []


def seed_labels(seed: dict) -> list[str]:
    labels = []
    for item in seed["prompt"]["items"]:
        labels += split_label(item["label"])
    return list(dict.fromkeys(labels))


def seed_type(seed: dict) -> str:
    """The repo's infographic type, from the seed's structure description."""
    structure = seed["prompt"]["structure"].lower()
    if "timeline" in structure:
        return "timeline"
    if "scale" in structure:
        return "statistical"
    if "comparison" in structure or "two rows" in structure or "side-by-side" in structure:
        return "comparison"
    if "path" in structure or "segments" in structure or "step" in structure:
        return "process"
    return "list"


def _sentence(note: str) -> str:
    note = note.strip()
    note = note[0].upper() + note[1:]
    return note if note.endswith((".", "!", "?")) else note + "."


OPTIONAL_SECTIONS = ("message", "layout", "pictures")


def seed_prompt_text(seed: dict, labels: list[str], hide: tuple[str, ...] = ()) -> str:
    """hide leaves out optional sections (OPTIONAL_SECTIONS). The worksheet test prompts have no
    main message or pictures, so training variants sometimes leave them out too."""
    p = seed["prompt"]
    lines = [f"Create an HIV infographic for {p['audience']}.", "", f"Title: {p['title']}"]
    if "message" not in hide:
        lines.append(f"Main message (show it with the layout and pictures, not as a sentence): {p['key_message']}")
    if "layout" not in hide:
        lines.append(f"Layout: {p['structure']}.")
    if "pictures" not in hide:
        lines.append("Pictures:")
        for item in p["items"]:
            name = item["label"].strip()
            if name.startswith("(") and name.endswith(")"):  # a picture with no label, e.g. "(start)"
                name = name[1:-1]
            lines.append(f"- {name} — {item['depicts']}")
    lines.append("Labels (use as labels only, spelled exactly):")
    lines += [f"- {label}" for label in labels]
    if p.get("call_to_action"):
        lines.append(f"Call to action (show it through the labels above): {p['call_to_action']}")
    if p.get("cultural_notes"):
        lines.append(f"Design notes: {' '.join(_sentence(n) for n in p['cultural_notes'])}")
    return "\n".join(lines)


def seed_to_record(seed: dict, record_id: str | None = None, hide: tuple[str, ...] = (),
                   variant: dict | None = None) -> dict:
    """A prompt record in the format harness.prompts.load_prompts reads. A variant (see
    seed_variant) passes its own id, the sections it leaves out and what it changed."""
    p = seed["prompt"]
    labels = seed_labels(seed)
    required = list(dict.fromkeys([p["title"], *labels]))
    meta = {
        "source": "seed",
        "seed": seed["id"],
        "source_file": seed["source_file"],
        "page_code": p.get("page_code"),
        "symbols": list(p.get("allowed_icons", [])),
        "call_to_action": p.get("call_to_action") or None,
    }
    if variant is not None:
        meta["variant"] = variant
    # What the clinician-approved page may show: its full description, and its exact prompt. The
    # reward accepts these words even when this prompt leaves the pictures out.
    meta["approved_text"] = "\n".join(filter(None, [seed_prompt_text(seed, labels), p.get("target_topic")]))
    return {
        "id": record_id or f"seed_{seed['id']}",
        "type": seed_type(seed),
        "prompt": p["target_topic"] if p.get("target_topic") and variant is None and not hide
                  else seed_prompt_text(seed, labels, hide),
        "required_text": required,
        "audience": p["audience"],
        "cultural_notes": list(p.get("cultural_notes", [])),
        "split": SPLIT_NAMES[seed["split"]],
        "group": f"seed_{seed['id']}",
        "meta": meta,
    }


# --- variants for GRPO --------------------------------------------------------------------------


def seed_variant(seed: dict, space: dict, rng) -> tuple[dict, tuple[str, ...], dict]:
    """A copy of the seed with a different audience and extra design notes; each optional section
    is left out with its share in space["drop_share"].

    Returns (variant seed, sections left out, what changed). Titles, items, labels and key messages
    are never changed, so a variant states nothing the clinician-approved page doesn't."""
    p = seed["prompt"]
    changes: dict = {}
    kind_of_audience = p.get("audience_group") or ("public" if "general public" in p["audience"] else "treatment")
    audience = rng.choice([p["audience"], *space["audiences"][kind_of_audience]])
    if audience != p["audience"]:
        changes["audience"] = audience
    low, high = space["notes_per_prompt"]
    notes = rng.sample(space["cultural_notes"], rng.randint(low, high))
    if notes:
        changes["notes"] = notes
    hide = tuple(s for s in OPTIONAL_SECTIONS if rng.random() < space["drop_share"][s])
    if hide:
        changes["left_out"] = list(hide)
    variant = {**seed, "prompt": {**p, "audience": audience,
                                  "cultural_notes": [*p.get("cultural_notes", []), *notes]}}
    return variant, hide, changes


def expand_seed(seed: dict, space: dict, count: int, rng) -> list[dict]:
    """The seed's own prompt plus up to count - 1 distinct variants."""
    records = [seed_to_record(seed)]
    seen = {records[0]["prompt"]}
    attempts = 0
    while len(records) < count and attempts < count * 50:
        attempts += 1
        variant, hide, changes = seed_variant(seed, space, rng)
        record = seed_to_record(variant, f"seed_{seed['id']}_v{len(records):03d}", hide, changes)
        if record["prompt"] not in seen:
            seen.add(record["prompt"])
            records.append(record)
    return records


def load_seed_space(path: str | Path) -> dict:
    import yaml

    space = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("audiences", "cultural_notes", "notes_per_prompt", "drop_share", "per_seed"):
        if key not in space:
            raise ValueError(f"{path}: missing {key!r}")
    if set(space["drop_share"]) != set(OPTIONAL_SECTIONS):
        raise ValueError(f"{path}: drop_share needs exactly {list(OPTIONAL_SECTIONS)}")
    return space


# --- gold pages ---------------------------------------------------------------------------------

_FONT_LINK = re.compile(r"<link[^>]+(?:fonts\.googleapis\.com|fonts\.gstatic\.com)[^>]*>\s*", re.I)
# A CSS font-family value, quoted family names included, up to ; or } (or the end of a style="").
_FONT_FAMILY = re.compile(r"""font-family\s*:\s*(?:"[^"]*"|'[^']*'|[^;}"'])+""")
_FONT_ATTR = re.compile(r'font-family="[^"]*"')
_PAGE_CODE = re.compile(r'\s*<text class="code"[^>]*>[^<]*</text>')
_SHEET = re.compile(r"\.sheet\s*\{[^}]*\}")


def normalize_gold_html(html: str, page_code: str | None = None) -> str:
    """Make a gold page meet the output contract (see the module docstring). page_code is the
    seed's code ("2E"); its <text> is removed whatever its markup (01 has no class="code")."""
    html = _FONT_LINK.sub("", html)
    if page_code:
        html = re.sub(r"\s*<text\b[^>]*>\s*" + re.escape(page_code) + r"\s*</text>", "", html)
    html = _FONT_FAMILY.sub("font-family: Arial, sans-serif", html)
    html = _FONT_ATTR.sub('font-family="Arial, sans-serif"', html)
    html = _PAGE_CODE.sub("", html)
    html = _SHEET.sub(f".sheet {{ width: {PAGE_WIDTH_PX}px; margin: 0; }}", html)
    if "fonts.googleapis" in html or "fonts.gstatic" in html:
        raise ValueError("a web font reference is left after normalizing")
    return html


def gold_html(seed: dict, directory: str | Path = SEED_DIR, normalize: bool = True) -> str:
    html = (Path(directory) / seed["source_file"]).read_text(encoding="utf-8")
    return normalize_gold_html(html, seed["prompt"].get("page_code")) if normalize else html
