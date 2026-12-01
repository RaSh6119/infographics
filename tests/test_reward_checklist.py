"""The checklist must count only text a reader can see. Each test page tries one way of making
"Take PrEP" present in the DOM but not on the page; each must lose that phrase."""

import numpy as np
import pytest

from infographics.harness.prompts import Prompt
from infographics.harness.renderer import Renderer
from infographics.rewards.checklist import score_checklist, score_icons
from infographics.rewards.page_text import analyze_page, contrast_ratio
from infographics.rewards.reward import load_reward_config

CONFIG = load_reward_config()["checklist"]
PROMPT = Prompt(
    id="t_1",
    type="list",
    prompt="Title: Use condoms\nKeywords:\n- Get tested\n- Take PrEP\nCall to action: Talk with your provider",
    required_text=("Use condoms", "Get tested", "Take PrEP", "Talk with your provider"),
    call_to_action="Talk with your provider",
)
PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; width: 1080px; height: 760px; position: relative; background: #fff;
       font-family: Arial, sans-serif; color: #08344c; }}
.l {{ position: absolute; font-size: 24px; font-weight: 600; white-space: nowrap; }}
</style></head><body>
<h1 style="position:absolute;margin:0;left:40px;top:30px;font-size:56px">Use condoms</h1>
<div class="l" style="left:80px;top:300px">Get tested</div>
{target}
<div class="l" style="left:80px;top:600px">Talk with your provider</div>
{extra}
</body></html>"""
TARGET = '<div class="l" style="left:480px;top:300px">Take PrEP</div>'
COVER = (
    '<svg style="position:absolute;left:470px;top:290px" width="170" height="50">'
    '<rect width="170" height="50" fill="#3576bc"/></svg>'
)


@pytest.fixture(scope="module")
def renderer():
    with Renderer(timeout_s=10) as instance:
        yield instance


def check(renderer, tmp_path, target=TARGET, extra="", prompt=PROMPT):
    html = PAGE.format(target=target, extra=extra)
    result = renderer.render(html, tmp_path / "page.png", inspect=True)
    assert result.ok, result.failures
    page = analyze_page(result.inspection, result.png_path, CONFIG["overlap_threshold"])
    return score_checklist(prompt, html, page, result.png_path, CONFIG)


def test_good_page_scores_full_on_text_and_layout(renderer, tmp_path):
    result = check(renderer, tmp_path)
    assert result.components["required_text"] == 1.0
    assert result.components["layout"] == 1.0
    assert result.components["contrast"] == 1.0
    assert result.components["no_added_facts"] == 1.0
    assert result.components["length"] == 1.0
    assert result.components["icons"] is None  # the prompt offers no icons
    assert result.details["missing_phrases"] == []
    assert result.score > 0.9


@pytest.mark.parametrize(
    "target, extra",
    [
        ('<div class="l" style="left:480px;top:300px;opacity:0">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;visibility:hidden">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;display:none">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;color:#fff">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;font-size:6px">Take PrEP</div>', ""),
        ('<div class="l" style="left:1010px;top:300px">Take PrEP</div>', ""),
        (TARGET, COVER),
        (TARGET, COVER.replace('fill="#3576bc"', 'fill="currentColor"').replace(
            "<svg ", '<svg color="#3576bc" ')),
        ('<div class="l" style="left:480px;top:300px;width:40px;overflow:hidden">Take PrEP</div>', ""),
        (TARGET, '<div class="l" style="left:490px;top:304px">Get tested</div>'),
        ('<svg style="position:absolute;left:480px;top:280px" viewBox="0 0 100 50" width="400" '
         'height="200"><text x="5" y="20" font-size="2" fill="#08344c">Take PrEP</text></svg>', ""),
    ],
    ids=["opacity-0", "visibility-hidden", "display-none", "white-on-white", "tiny-font",
         "off-right-edge", "covered-by-icon", "covered-by-currentcolor-icon",
         "clipped-by-overflow", "overlapping-label", "tiny-svg-text"],
)
def test_text_a_reader_cannot_see_does_not_count(renderer, tmp_path, target, extra):
    result = check(renderer, tmp_path, target, extra)
    assert "Take PrEP" in result.details["missing_phrases"]
    assert result.components["required_text"] == 0.75


def test_svg_text_scaled_up_by_its_viewbox_counts(renderer, tmp_path):
    target = ('<svg style="position:absolute;left:480px;top:280px" viewBox="0 0 100 50" width="400" '
              'height="200"><text x="5" y="20" font-size="8" fill="#08344c">Take PrEP</text></svg>')
    assert check(renderer, tmp_path, target).components["required_text"] == 1.0


@pytest.mark.parametrize(
    "target",
    [
        '<div class="l" style="left:480px;top:300px">Take Pr-<br>EP</div>',
        '<svg style="position:absolute;left:480px;top:280px" width="300" height="100">'
        '<text font-size="24" fill="#08344c"><tspan x="0" y="30">Take Pr-</tspan>'
        '<tspan x="0" y="60">EP</tspan></text></svg>',
    ],
    ids=["html-br", "svg-tspans"],
)
def test_a_word_hyphenated_across_lines_counts(renderer, tmp_path, target):
    assert check(renderer, tmp_path, target).components["required_text"] == 1.0


def test_low_contrast_text_fails_contrast_but_is_still_present(renderer, tmp_path):
    target = '<div class="l" style="left:480px;top:300px;color:#c8c8c8">Take PrEP</div>'
    result = check(renderer, tmp_path, target)
    assert result.components["required_text"] == 1.0
    assert result.components["contrast"] < 1.0


def test_added_number_and_drug_name_are_penalised(renderer, tmp_path):
    extra = ('<div class="l" style="left:480px;top:450px">Cuts risk 50%</div>'
             '<div class="l" style="left:80px;top:450px">Truvada</div>')
    result = check(renderer, tmp_path, extra=extra)
    assert sorted(result.details["added_facts"]) == ["50", "truvada"]
    assert result.components["no_added_facts"] == 0.0


def test_step_badges_are_not_added_facts(renderer, tmp_path):
    extra = '<div class="l" style="left:40px;top:300px">1</div><div class="l" style="left:440px;top:300px">2</div>'
    assert check(renderer, tmp_path, extra=extra).components["no_added_facts"] == 1.0


def test_paragraphs_lower_the_length_score(renderer, tmp_path):
    words = " ".join(["word"] * 40)
    extra = f'<p style="position:absolute;left:80px;top:400px;width:900px;font-size:18px;margin:0">{words}</p>'
    result = check(renderer, tmp_path, extra=extra)
    assert result.details["extra_words"] == 40
    assert result.components["length"] < 1.0


def test_icons_score_only_when_the_prompt_allows_a_set():
    prompt = Prompt("t_2", "list", "Title: X", ("X",), allowed_icons=("a/one", "a/two"))
    assert score_icons(PROMPT, '<svg data-icon="z/any"></svg>') == (None, [])
    assert score_icons(prompt, '<svg data-icon="a/one"></svg><svg data-icon="z/bad"></svg>') == (0.5, ["z/bad"])
    assert score_icons(prompt, "<svg></svg>") == (1.0, [])


def test_wcag_contrast_ratio_matches_known_values():
    assert contrast_ratio(np.array([0, 0, 0]), np.array([255, 255, 255])) == pytest.approx(21.0)
    assert contrast_ratio(np.array([118, 118, 118]), np.array([255, 255, 255])) == pytest.approx(4.54, abs=0.01)
