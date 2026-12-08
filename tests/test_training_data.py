import json
from pathlib import Path

import pytest

from infographics.harness.prompts import load_prompts
from infographics.setups.builders import POSTPROCESSORS, SETUPS
from infographics.training.data import grpo_rows, sft_rows

ROOT = Path(__file__).parent.parent
SEED_TRAIN = ROOT / "data" / "prompts" / "seed_train.jsonl"
SFT_TRAIN = ROOT / "data" / "training" / "sft_train.jsonl"


def test_grpo_rows_carry_the_ft_system_prompt_and_unique_prompt_ids():
    rows, prompts = grpo_rows(SEED_TRAIN)
    assert len(rows) == len(prompts) == 300
    assert len({r["prompt_id"] for r in rows}) == len(rows)
    system, user = rows[0]["prompt"]
    assert "{symbol_catalog}" not in system["content"] and "- hero:" in system["content"]
    assert user["content"] == prompts[0].prompt


def test_test_records_are_refused(tmp_path):
    record = json.loads(SEED_TRAIN.read_text(encoding="utf-8").splitlines()[0])
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps({**record, "split": "test"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        grpo_rows(path)
    sft = tmp_path / "sft.jsonl"
    sft.write_text(json.dumps({"id": "x", "split": "test", "messages": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test record"):
        sft_rows(sft)


@pytest.mark.skipif(not SFT_TRAIN.exists(), reason="built by scripts/make_sft_set.py (gitignored)")
def test_sft_rows_are_system_user_assistant():
    rows = sft_rows(SFT_TRAIN)
    assert len(rows) == 15
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]


def test_finetuned_setup_uses_ft_prompt_and_injects_the_library():
    prompt = load_prompts(SEED_TRAIN)[0]
    system, user = SETUPS["s6_finetuned"](prompt)
    assert "- hero:" in system["content"] and user["content"] == prompt.prompt
    html = '<!doctype html><html><head></head><body><svg><use href="#hero"/></svg></body></html>'
    injected, extra, failures = POSTPROCESSORS["s6_finetuned"](prompt, html)
    assert 'id="hero"' in injected and not failures


def test_saved_checkpoints_get_a_model_config_run_setup_can_load(tmp_path):
    from infographics.backends.factory import load_model_config
    from infographics.training.serving import write_model_configs

    base = load_model_config(ROOT / "configs" / "models" / "qwen3_5_9b.yaml")
    for step in (3, 12):
        (tmp_path / f"checkpoint-{step}").mkdir()
    command = write_model_configs(tmp_path, "run", base, "base", 16)
    assert load_model_config(tmp_path / "checkpoint-12" / "model.yaml")["model"] == "run-checkpoint-12"
    assert command.index("checkpoint-3=") < command.index("checkpoint-12=")


def test_short_sft_copy_leaves_out_message_and_pictures_with_the_same_answer():
    from infographics.promptgen.seeds import load_seeds
    from infographics.promptgen.sft import sft_example

    seed = next(s for s in load_seeds() if s["id"] == "01")
    full, short = sft_example(seed, "system"), sft_example(seed, "system", short=True)
    assert "Pictures:" in full["messages"][1]["content"]
    assert "Pictures:" not in short["messages"][1]["content"] and "Main message" not in short["messages"][1]["content"]
    assert "- Set an alarm" in short["messages"][1]["content"]
    assert short["messages"][2] == full["messages"][2] and short["id"] == "seed_01_short"


def test_a_plan_goes_in_the_answers_reasoning_content():
    from infographics.promptgen.seeds import load_seeds
    from infographics.promptgen.sft import sft_example

    seed = next(s for s in load_seeds() if s["id"] == "01")
    plain, planned = sft_example(seed, "system"), sft_example(seed, "system", plan="Canvas 2488 x 1738.")
    assert "reasoning_content" not in plain["messages"][2]
    assert planned["messages"][2]["reasoning_content"] == "Canvas 2488 x 1738."
    assert planned["messages"][2]["content"] == plain["messages"][2]["content"]
