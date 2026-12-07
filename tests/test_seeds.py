import json
import random
from pathlib import Path

import pytest

from infographics.harness.prompts import _parse_line
from infographics.promptgen.seeds import (
    SEEDS_PATH,
    expand_seed,
    load_seed_space,
    load_seeds,
    normalize_gold_html,
    seed_labels,
    seed_to_record,
    split_label,
)
from infographics.rewards.page_text import normalize_word


@pytest.mark.parametrize(
    "label, phrases",
    [
        ("(start)", []),
        ("Mild: Dizziness", ["Mild", "Dizziness"]),
        ("Results: HIV+", ["Results", "HIV+"]),
        ("Monday … Sunday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
        ("AM / PM", ["AM", "PM"]),
        ("0, 200, 400, 600, 800, 1,000", ["0", "200", "400", "600", "800", "1,000"]),
        ("Viral Load ↓  CD4 ↑", ["Viral Load", "CD4"]),
        ("Call your doctor (if mild effects continue)", ["Call your doctor"]),
        ("Healthy (Undetectable)", ["Healthy"]),
        ("Cough, sweat, tears, or saliva", ["Cough, sweat, tears, or saliva"]),
        ("Rash/Allergy", ["Rash/Allergy"]),
        ("You cannot pass HIV through...", ["You cannot pass HIV through..."]),
    ],
)
def test_seed_labels_become_the_phrases_the_page_shows(label, phrases):
    assert split_label(label) == phrases


def seed(**prompt):
    base = {"title": "T", "topic": "x", "audience": "people", "key_message": "m", "structure": "a list",
            "items": [{"label": "Mild: Fever", "depicts": "a hot person"}], "call_to_action": "Act now please.",
            "cultural_notes": [], "allowed_icons": ["pill"], "page_code": "9E"}
    return {"id": "99", "source_file": "99.html", "split": "heldout", "prompt": {**base, **prompt}}


def test_record_loads_maps_heldout_to_val_and_keeps_symbols_out_of_allowed_icons():
    record = seed_to_record(seed())
    prompt = _parse_line(json.dumps(record), "x")
    assert prompt.split == "val" and prompt.required_text == ("T", "Mild", "Fever")
    assert prompt.allowed_icons == () and record["meta"]["symbols"] == ["pill"]
    assert prompt.call_to_action is None and "Act now please." in prompt.prompt


def test_repo_seeds_all_convert():
    if not SEEDS_PATH.exists():
        pytest.skip("no seeds file")
    records = [seed_to_record(s) for s in load_seeds()]
    for record in records:
        _parse_line(json.dumps(record), record["id"])
    assert {r["split"] for r in records} == {"train", "val", "test"}


def test_normalize_removes_web_fonts_page_code_and_sets_width():
    html = """<html><head><link href="https://fonts.googleapis.com/css2?family=X" rel="stylesheet">
<style>.sheet { width: 100%; max-width: 2488px; } .font { font-family: "Myriad Pro", "Source Sans 3", Arial; }
.title { font-size: 112px; }</style></head><body><div class="sheet"><svg>
<text x="1" font-family="'Gochi Hand', cursive">LOL</text><text x="2" fill="blue">9E</text></svg></div></body></html>"""
    out = normalize_gold_html(html, "9E")
    assert "googleapis" not in out and "Myriad" not in out and "Gochi" not in out and ">9E<" not in out
    assert ".font { font-family: Arial, sans-serif; }" in out
    assert ".sheet { width: 1080px; margin: 0; }" in out
    assert ".title { font-size: 112px; }" in out


def test_curly_apostrophe_matches_straight():
    assert normalize_word("doesn’t") == normalize_word("doesn't")


# --- variants and SFT examples ------------------------------------------------------------------

SPACE = load_seed_space(Path(__file__).resolve().parents[1] / "configs" / "seed_prompt_space.yaml")


def list_seed(n=8, notes=()):
    items = [{"label": f"Tip {chr(65 + i)}", "depicts": f"picture {i}"} for i in range(n)]
    return seed(items=items, structure=f"list of {n} separate tips", call_to_action="",
                cultural_notes=list(notes))


def test_variants_change_only_audience_notes_and_sections():
    base = list_seed()
    records = expand_seed(base, SPACE, 30, random.Random(0))
    assert records[0]["id"] == "seed_99" and len({r["prompt"] for r in records}) == len(records)
    for record in records:
        assert record["required_text"] == records[0]["required_text"]  # same title and labels
        if "Layout:" in record["prompt"]:
            assert "Layout: list of 8 separate tips." in record["prompt"]
        assert set(record["meta"].get("variant", {})) <= {"audience", "notes", "left_out"}


def test_expansion_is_deterministic():
    a = expand_seed(list_seed(), SPACE, 10, random.Random(5))
    b = expand_seed(list_seed(), SPACE, 10, random.Random(5))
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]


@pytest.mark.skipif(not SEEDS_PATH.exists(), reason="no seeds file")
def test_sft_example_uses_the_ft_prompt_and_a_stripped_answer():
    from infographics.harness.symbols import LIBRARY_SVG
    from infographics.promptgen.sft import ft_system_prompt, sft_example

    if not LIBRARY_SVG.exists():
        pytest.skip("run scripts/build_symbol_library.py")
    system = ft_system_prompt()
    assert "{symbol_catalog}" not in system and "- hero:" in system and "sickclip" not in system
    example = sft_example(load_seeds()[1], system)
    answer = example["messages"][2]["content"]
    assert answer.startswith("<!DOCTYPE html>") and 'id="hero"' not in answer and "googleapis" not in answer


def test_records_carry_the_approved_text_even_when_pictures_are_left_out():
    if not SEEDS_PATH.exists():
        pytest.skip("no seeds file")
    seeds = {s["id"]: s for s in load_seeds()}
    variant = seed_to_record(seeds["01"], "v", hide=("pictures",), variant={"left_out": ["pictures"]})
    assert "Pictures:" not in variant["prompt"] and "07:30" in variant["meta"]["approved_text"]
    own = seed_to_record(seeds["17"])
    assert own["prompt"] == seeds["17"]["prompt"]["target_topic"] and "U=U" in own["meta"]["approved_text"]
