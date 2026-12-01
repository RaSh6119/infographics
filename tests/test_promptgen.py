import hashlib
import json
from pathlib import Path

import pytest
import yaml

from infographics.harness.prompts import INFOGRAPHIC_TYPES, _parse_line
from infographics.promptgen import generate_records, load_fact_bank, load_prompt_space

ROOT = Path(__file__).parent.parent
REAL_BANK = ROOT / "data" / "facts" / "prep_worksheet.yaml"
SPACE = ROOT / "configs" / "prompt_space.yaml"
PROMPTS = ROOT / "data" / "prompts"

BANK = {
    "version": 1,
    "groups": {"g_train": "train", "g_test": "test"},
    "blueprints": [
        {"id": "steps", "group": "g_train", "type": "process", "approved": True,
         "titles": ["Starting PrEP"], "items": ["Get tested", "Take your pill"], "source": ["x"]},
        {"id": "stats", "group": "g_test", "type": "statistical", "approved": True,
         "titles": ["How Well It Works"], "items": [["Sex", "90-99% effective"]],
         "clarifier": "From sex", "source": ["x"]},
        {"id": "sides", "group": "g_train", "type": "comparison", "approved": True, "pick": [1, 2],
         "titles": ["Pills or Shots"], "source": ["x"],
         "sides": [{"name": "Pills", "items": ["Daily", "Generic"]},
                   {"name": "Shots", "items": ["Every 8 weeks", "Brand only"]}]},
    ],
}


def bank_file(tmp_path, bank=BANK):
    path = tmp_path / "bank.yaml"
    path.write_text(yaml.safe_dump(bank), encoding="utf-8")
    return path


def records(tmp_path, bank=BANK, per_blueprint=5, seed=0, allow_draft=False):
    return generate_records(load_fact_bank(bank_file(tmp_path, bank)), load_prompt_space(SPACE),
                            per_blueprint, seed, allow_draft)


def test_every_record_passes_the_harness_loader(tmp_path):
    for n, record in enumerate(records(tmp_path)):
        prompt = _parse_line(json.dumps(record), f"line {n}")
        assert prompt.call_to_action in prompt.required_text


def test_generation_is_deterministic_and_prompts_are_distinct(tmp_path):
    first, second = records(tmp_path), records(tmp_path)
    assert first == second
    assert len({r["prompt"] for r in first}) == len(first)
    assert first != records(tmp_path, seed=1)


def test_split_follows_the_group(tmp_path):
    for record in records(tmp_path):
        assert record["split"] == BANK["groups"][record["group"]]
        assert record["id"].startswith(record["split"] + "_")


def test_prompt_text_matches_the_seed_prompt_format(tmp_path):
    stats = next(r for r in records(tmp_path) if r["meta"]["blueprint"] == "stats")
    assert stats["prompt"].startswith(f"Create an HIV infographic for {stats['audience']}.\n\n")
    assert ("Title: How Well It Works\nLayout: key figures, each value shown with its label.\n"
            "Labels (use as labels only, spelled exactly):\n- Sex: 90-99% effective\n") in stats["prompt"]
    assert stats["required_text"][:4] == ["How Well It Works", "Sex", "90-99% effective", "From sex"]


def test_comparison_pick_keeps_the_same_rows_on_both_sides(tmp_path):
    for record in records(tmp_path, per_blueprint=10):
        if record["type"] != "comparison":
            continue
        has = lambda text: text in record["required_text"]  # noqa: E731
        assert has("Daily") == has("Every 8 weeks") and has("Generic") == has("Brand only")


def test_unapproved_blueprints_are_refused_without_allow_draft(tmp_path):
    draft = {**BANK, "blueprints": [{**BANK["blueprints"][0], "approved": False}, *BANK["blueprints"][1:]]}
    with pytest.raises(ValueError, match="not approved"):
        records(tmp_path, draft)
    assert records(tmp_path, draft, allow_draft=True)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"group": "nowhere"}, "not listed under groups"),
        ({"source": []}, "quote its worksheet source"),
        ({"items": ["one two three four five six seven eight nine"]}, "longer than 8 words"),
        ({"type": "poster"}, "unknown type"),
        ({"pick": [1, 5]}, "pick is only for"),
    ],
)
def test_bad_blueprints_are_rejected(tmp_path, change, message):
    bad = {**BANK, "blueprints": [{**BANK["blueprints"][0], **change}, *BANK["blueprints"][1:]]}
    with pytest.raises(ValueError, match=message):
        load_fact_bank(bank_file(tmp_path, bad))


@pytest.mark.skipif(not REAL_BANK.exists(), reason="the fact bank is gitignored; only on machines that have it")
def test_real_fact_bank_is_all_test_and_covers_every_type():
    bank = load_fact_bank(REAL_BANK)
    assert set(bank.groups.values()) == {"test"}  # training uses the gold pages' seeds
    assert {b.type for b in bank.blueprints} == INFOGRAPHIC_TYPES
    rows = generate_records(bank, load_prompt_space(SPACE), 5, 0, allow_draft=True)
    for n, record in enumerate(rows):
        _parse_line(json.dumps(record), f"row {n}")


@pytest.mark.parametrize("hash_file", sorted(PROMPTS.glob("*_test.sha256")), ids=lambda p: p.name)
def test_locked_test_splits_are_unchanged(hash_file):
    digest, name = hash_file.read_text(encoding="utf-8").split()
    test_file = hash_file.parent / name
    if not test_file.exists():
        pytest.skip(f"{name} is gitignored and not on this machine")
    assert hashlib.sha256(test_file.read_bytes()).hexdigest() == digest, f"{name} changed after it was locked"
