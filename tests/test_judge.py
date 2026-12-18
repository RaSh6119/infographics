from infographics.backends.base import Backend, Generation
from infographics.harness.prompts import Prompt
from infographics.judge import VisualJudge, parse_better, parse_score

PROMPT = Prompt("p_1", "list", "Title: Take PrEP\n- Get tested", ("Take PrEP", "Get tested"))


class FakeJudge(Backend):
    """Picks the image whose path sorts later, or always 'A' with position_bias."""

    def __init__(self, position_bias=False, reply=None):
        self.position_bias = position_bias
        self.reply = reply

    def generate(self, messages, temperature, seed=None):
        if self.reply is not None:
            return Generation(text=self.reply, latency_s=0.0)
        images = [p["path"] for p in messages[1]["content"] if p["type"] == "image"]
        better = "A" if self.position_bias or images[0] > images[1] else "B"
        return Generation(text=f'{{"reason": "x", "better": "{better}"}}', latency_s=0.0)


def test_position_bias_cancels_out_to_ties():
    judge = VisualJudge(FakeJudge(position_bias=True))
    assert judge.score_group(PROMPT, ["a.png", "b.png", "c.png"]) == [0.5, 0.5, 0.5]
    assert judge.stats.consistent_pairs == 0 and judge.stats.pairs == 3


def test_unparseable_replies_are_ties_and_counted():
    judge = VisualJudge(FakeJudge(reply="I like both"))
    assert judge.score_group(PROMPT, ["a.png", None, "b.png"]) == [0.5, None, 0.5]
    assert judge.stats.unparsed == 2


def test_a_lone_rendered_page_gets_the_neutral_score():
    judge = VisualJudge(FakeJudge())
    assert judge.score_group(PROMPT, [None, "a.png"]) == [None, 0.5]
    assert judge.stats.calls == 0


def test_absolute_mode_maps_1_to_10_onto_0_to_1():
    judge = VisualJudge(FakeJudge(reply='{"reason": "ok", "score": 10}'), mode="absolute")
    assert judge.score_group(PROMPT, ["a.png", None]) == [1.0, None]
    assert parse_score('{"score": 1}') == 0.0 and parse_score('{"score": 11}') is None


def test_parse_better_accepts_case_and_tie():
    assert parse_better('{"better": "b"}') == "B"
    assert parse_better('{"better": "Tie"}') == "tie"
    assert parse_better("A is better") is None
