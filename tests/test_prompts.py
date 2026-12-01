import json
from pathlib import Path

import pytest

from infographics.harness.prompts import INFOGRAPHIC_TYPES, load_prompts

DATA = Path(__file__).parent.parent / "data" / "prompts"
GOOD = {"id": "a_1", "type": "list", "prompt": "Title: Use condoms", "required_text": ["Use condoms"]}


def write(tmp_path, *records):
    path = tmp_path / "set.jsonl"
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_dev_set_loads_with_every_type_plus_the_pilot_prompt():
    prompts = load_prompts(DATA / "dev_set.jsonl")
    assert len(prompts) == 6
    assert {prompt.type for prompt in prompts} == INFOGRAPHIC_TYPES
    assert prompts[-1].id == "pilot_list_001"


@pytest.mark.skipif(not (DATA / "prompts.jsonl").exists(),
                    reason="prompts.jsonl is gitignored; only on machines that have it")
def test_students_prompts_are_not_accepted_as_a_test_set():
    with pytest.raises(ValueError, match="missing"):
        load_prompts(DATA / "prompts.jsonl")


def test_blank_lines_are_skipped(tmp_path):
    assert len(load_prompts(write(tmp_path, GOOD, "", "  "))) == 1


@pytest.mark.parametrize(
    "change, message",
    [
        ({"type": "poster"}, "unknown type"),
        ({"id": "../escape"}, "id must use"),
        ({"prompt": "  "}, "prompt is empty"),
        ({"required_text": []}, "non-empty list"),
        ({"required_text": ["Not in prompt"]}, "not in the prompt"),
    ],
    ids=["type", "unsafe-id", "empty-prompt", "no-required-text", "required-text-absent"],
)
def test_invalid_records_are_rejected_with_their_line_number(tmp_path, change, message):
    other = {**GOOD, "id": "b_2", **change}
    with pytest.raises(ValueError, match=rf"set\.jsonl:2: .*{message}"):
        load_prompts(write(tmp_path, GOOD, other))


def test_missing_field_is_rejected(tmp_path):
    record = {key: value for key, value in GOOD.items() if key != "required_text"}
    with pytest.raises(ValueError, match="missing"):
        load_prompts(write(tmp_path, record))


def test_duplicate_id_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate id"):
        load_prompts(write(tmp_path, GOOD, GOOD))


def test_invalid_json_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not valid JSON"):
        load_prompts(write(tmp_path, "{oops"))


def test_empty_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no prompts"):
        load_prompts(write(tmp_path, ""))


STRUCTURED = {
    **GOOD,
    "required_text": ["Use condoms", "Talk with your provider"],
    "prompt": "Title: Use condoms\nCall to action (use as a label): Talk with your provider",
    "audience": "patients",
    "cultural_notes": ["Use gender-neutral figures."],
    "call_to_action": "Talk with your provider",
    "allowed_icons": [],
    "split": "train",
    "group": "g1",
    "meta": {"blueprint": "b1"},
}


def test_structured_fields_load(tmp_path):
    (prompt,) = load_prompts(write(tmp_path, STRUCTURED))
    assert prompt.audience == "patients"
    assert prompt.cultural_notes == ("Use gender-neutral figures.",)
    assert prompt.call_to_action == "Talk with your provider"
    assert prompt.split == "train" and prompt.group == "g1" and prompt.meta == {"blueprint": "b1"}


def test_old_records_get_empty_structured_fields(tmp_path):
    (prompt,) = load_prompts(write(tmp_path, GOOD))
    assert prompt.audience is None and prompt.cultural_notes == () and prompt.split is None


@pytest.mark.parametrize(
    "change, message",
    [
        ({"call_to_action": "Call us"}, "call_to_action must also be in required_text"),
        ({"split": "holdout"}, "unknown split"),
        ({"cultural_notes": "one note"}, "cultural_notes must be a list"),
        ({"meta": []}, "meta must be an object"),
    ],
    ids=["cta-not-required", "bad-split", "notes-not-list", "meta-not-object"],
)
def test_invalid_structured_fields_are_rejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_prompts(write(tmp_path, {**STRUCTURED, **change}))


def test_test_split_is_refused_unless_allowed(tmp_path):
    path = write(tmp_path, {**STRUCTURED, "split": "test"})
    assert len(load_prompts(path)) == 1
    with pytest.raises(ValueError, match="held-out test split"):
        load_prompts(path, allow_test=False)
