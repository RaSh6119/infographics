import pytest

from infographics.harness.prompts import Prompt
from infographics.rewards.reward import InfographicReward, RewardScorer, load_reward_config, reply_text

PROMPT = Prompt("p_1", "list", "Title: Take PrEP\n- Get tested", ("Take PrEP", "Get tested"))
GOOD = """<!doctype html><html><head><style>body{margin:0;width:1080px;height:760px;
font-family:Arial,sans-serif;color:#08344c}</style></head><body>
<h1 style="margin:40px;font-size:56px">Take PrEP</h1><p style="margin:40px;font-size:24px">Get tested</p>
</body></html>"""
MISSING = GOOD.replace("Get tested", "Something else")
EXTERNAL_FONT = GOOD.replace("<head>", '<head><link rel="stylesheet" href="https://fonts.googleapis.com/css?family=Inter">')


def config():
    return load_reward_config()


def test_gate_zeroes_pages_that_fail_to_render_and_checklist_scores_the_rest(tmp_path):
    with RewardScorer(config(), tmp_path, workers=0) as scorer:
        good, missing, external, empty = scorer.score(
            [PROMPT] * 4, [GOOD, MISSING, EXTERNAL_FONT, "no html here"], tmp_path / "b"
        )
    assert good.gate == 1 and good.checklist > 0.8
    assert good.reward == pytest.approx(good.checklist)
    assert missing.gate == 1 and missing.checklist_components["required_text"] == 0.5
    assert missing.reward < good.reward
    assert external.gate == 0 and external.reward == 0.0 and "broken_asset" in external.failures
    assert empty.gate == 0 and empty.failures == ["no_html"]


@pytest.mark.parametrize(
    "extra, failure",
    [("<script>1</script>", "script"), ('<svg onload="f()"></svg>', "script"),
     ("<canvas></canvas>", "canvas"),
     ('<iframe srcdoc="x"></iframe>', "embedded"), ('<object data="x"></object>', "embedded"),
     ('<input value="x">', "embedded"), ("<style>li{list-style-type:'Truvada '}</style>", "list_marker"), ('<img src="data:image/svg+xml,x">', "data_image"),
     ("<style>p::after{content:'Truvada'}</style>", "css_text"),
     ("<style>p::after{content:attr(title)}</style>", "css_text"),
     ("<style>p::after{content:'\u2260'}</style>", "css_text")],
)
def test_text_the_checklist_cannot_read_fails_the_gate(tmp_path, extra, failure):
    with RewardScorer(config(), tmp_path, workers=0) as scorer:
        result = scorer.score([PROMPT], [GOOD.replace("</body>", extra + "</body>")], tmp_path / "b")[0]
    assert result.gate == 0 and result.failures == [failure]


def test_css_content_shapes_and_flex_alignment_are_allowed(tmp_path):
    extra = """<style>p::after{content:""} div{display:flex;justify-content:center}</style>
    <!-- Main Content: Side-by-Side --><div style="align-content:center" class="box"></div>
    <ul style="list-style:none" class="plain"><li>Get tested</li></ul>"""
    with RewardScorer(config(), tmp_path, workers=0) as scorer:
        assert scorer.score([PROMPT], [GOOD.replace("</body>", extra + "</body>")], tmp_path / "b")[0].gate == 1


def test_an_added_claim_lowers_the_whole_reward(tmp_path):
    claim = GOOD.replace("</body>", "<p style='font-size:24px'>Truvada works 99%</p></body>")
    with RewardScorer(config(), tmp_path, workers=0) as scorer:
        result = scorer.score([PROMPT], [claim], tmp_path / "b")[0]
    assert result.gate == 1 and result.checklist > 0.8 and result.reward == 0.0


def test_training_reward_refuses_test_prompts(tmp_path):
    held_out = Prompt("x", "list", "Title: A", ("A",), split="test")
    with pytest.raises(ValueError, match="test prompts"):
        InfographicReward({"x": held_out}, config(), tmp_path, workers=0)


def test_trl_call_returns_one_reward_per_completion_and_logs(tmp_path):
    reward = InfographicReward({PROMPT.id: PROMPT}, config(), tmp_path, workers=0, keep_every=1)
    completions = [[{"role": "assistant", "content": GOOD}], [{"role": "assistant", "content": "nothing"}]]
    scores = reward(prompts=[None, None], completions=completions, prompt_id=[PROMPT.id] * 2)
    reward.close()
    assert len(scores) == 2 and scores[0] > 0.8 and scores[1] == 0.0
    assert len((tmp_path / "rewards.jsonl").read_text().splitlines()) == 2
    assert (tmp_path / "call_00000" / f"0000_{PROMPT.id}.reply.txt").exists()


def test_reply_text_handles_strings_and_chat_messages():
    assert reply_text("x") == "x"
    assert reply_text([{"role": "assistant", "content": "y"}]) == "y"
