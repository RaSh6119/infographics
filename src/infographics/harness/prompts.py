"""Load and validate a prompt set stored as JSON Lines.

Each line holds: id, type, prompt, required_text. A bad file stops the run here, with the line
number, rather than producing results that have to be thrown away later.

Prompt sets made for fine-tuning (scripts/make_prompt_set.py) add optional structured fields:

    audience        who the page is for, e.g. "patients considering PrEP shots"
    cultural_notes  design notes for the judge and the human review (not checked by rules)
    call_to_action  the closing label; must also be in required_text
    allowed_icons   icon ids the page may place (setup 3 placeholders); empty means any
    split           "train", "val" or "test"
    group           the fact group the prompt came from; splits never share a group
    meta            anything else the generator records, such as the blueprint id

A record whose split is "test" loads only with allow_test=True, so training code, which never
passes it, cannot read the held-out set by accident.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

INFOGRAPHIC_TYPES = {"statistical", "timeline", "process", "comparison", "list"}
REQUIRED_FIELDS = {"id", "type", "prompt", "required_text"}
SPLITS = {"train", "val", "test"}
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")  # ids become folder names


@dataclass(frozen=True)
class Prompt:
    id: str
    type: str
    prompt: str
    required_text: tuple[str, ...]
    audience: str | None = None
    cultural_notes: tuple[str, ...] = ()
    call_to_action: str | None = None
    allowed_icons: tuple[str, ...] = ()
    split: str | None = None
    group: str | None = None
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


def _string_list(record: dict, key: str, where: str) -> tuple[str, ...]:
    value = record.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{where}: {key} must be a list of non-empty strings")
    return tuple(value)


def _optional_string(record: dict, key: str, where: str) -> str | None:
    value = record.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _parse_line(line: str, where: str) -> Prompt:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: not valid JSON ({error})") from error
    if not isinstance(record, dict):
        raise ValueError(f"{where}: expected an object")

    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        raise ValueError(f"{where}: missing {sorted(missing)}")
    if not isinstance(record["id"], str) or not SAFE_ID.fullmatch(record["id"]):
        raise ValueError(f"{where}: id must use only letters, digits, _ and -")
    if record["type"] not in INFOGRAPHIC_TYPES:
        raise ValueError(f"{where}: unknown type {record['type']!r}")
    if not isinstance(record["prompt"], str) or not record["prompt"].strip():
        raise ValueError(f"{where}: prompt is empty")

    required = record["required_text"]
    if not isinstance(required, list) or not required:
        raise ValueError(f"{where}: required_text must be a non-empty list")
    for text in required:
        # Text a model was never given can't fairly be required of it.
        if not isinstance(text, str) or not text or text not in record["prompt"]:
            raise ValueError(f"{where}: required_text {text!r} is not in the prompt")

    call_to_action = _optional_string(record, "call_to_action", where)
    if call_to_action is not None and call_to_action not in required:
        raise ValueError(f"{where}: call_to_action must also be in required_text")
    split = _optional_string(record, "split", where)
    if split is not None and split not in SPLITS:
        raise ValueError(f"{where}: unknown split {split!r}")
    meta = record.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError(f"{where}: meta must be an object")

    return Prompt(
        record["id"],
        record["type"],
        record["prompt"],
        tuple(required),
        audience=_optional_string(record, "audience", where),
        cultural_notes=_string_list(record, "cultural_notes", where),
        call_to_action=call_to_action,
        allowed_icons=_string_list(record, "allowed_icons", where),
        split=split,
        group=_optional_string(record, "group", where),
        meta=meta,
    )


def load_prompts(path: str | Path, *, allow_test: bool = True) -> list[Prompt]:
    """allow_test=False refuses any record in the test split. Training code passes False."""
    path = Path(path)
    prompts: list[Prompt] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path.name}:{number}"
        prompt = _parse_line(line, where)
        if prompt.split == "test" and not allow_test:
            raise ValueError(f"{where}: {prompt.id!r} is in the held-out test split")
        if prompt.id in seen:
            raise ValueError(f"{where}: duplicate id {prompt.id!r}")
        seen.add(prompt.id)
        prompts.append(prompt)
    if not prompts:
        raise ValueError(f"{path.name}: no prompts found")
    return prompts
