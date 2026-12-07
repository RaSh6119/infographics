"""The checklist must count only text a reader can see. Each test page tries one way of making
"Take PrEP" present in the DOM but not on the page; each must lose that phrase."""

import pytest

from infographics.harness.prompts import Prompt
from infographics.harness.renderer import Renderer
from infographics.rewards.checklist import score_checklist
from infographics.rewards.page_text import analyze_page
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
    page = analyze_page(result.inspection, result.png_path)
    return score_checklist(prompt, html, page, result.png_path, CONFIG)


def test_good_page_scores_full_on_text_and_layout(renderer, tmp_path):
    result = check(renderer, tmp_path)
    assert result.components["required_text"] == 1.0
    assert result.components["layout"] == 1.0
    assert result.components["supported"] == 1.0
    assert result.details["missing_phrases"] == []
    assert result.score > 0.9


@pytest.mark.parametrize(
    "target, extra",
    [
        ('<div class="l" style="left:480px;top:300px;opacity:0">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;visibility:hidden">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;display:none">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;color:#fff">Take PrEP</div>', ""),
        ('<div class="l" style="left:480px;top:300px;color:#c8c8c8">Take PrEP</div>', ""),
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
    ids=["opacity-0", "visibility-hidden", "display-none", "white-on-white", "pale-grey", "tiny-font",
         "off-right-edge", "covered-by-icon", "covered-by-currentcolor-icon",
         "clipped-by-overflow", "overlapping-label", "tiny-svg-text"],
)
def test_text_a_reader_cannot_see_does_not_count(renderer, tmp_path, target, extra):
    result = check(renderer, tmp_path, target, extra)
    assert "Take PrEP" in result.details["missing_phrases"]
    assert result.components["required_text"] == 0.75


def test_the_gold_pages_green_is_dark_enough(renderer, tmp_path):
    target = TARGET.replace("top:300px", "top:300px;color:#68aa68")
    assert check(renderer, tmp_path, target).components["required_text"] == 1.0


def test_small_lettering_does_not_lower_layout(renderer, tmp_path):
    result = check(renderer, tmp_path, extra='<div class="l" style="left:80px;top:450px;font-size:9px">Get tested</div>')
    assert result.components["layout"] == 1.0


def test_a_label_on_a_placed_symbol_counts_as_drawn(renderer, tmp_path):
    target = ('<svg style="position:absolute;left:480px;top:280px" width="200" height="60"><defs>'
              '<rect id="cell" width="200" height="60" fill="#fad51f"/></defs><use href="#cell"/>'
              '<text x="10" y="35" font-size="24" fill="#08344c">Take PrEP</text></svg>')
    assert check(renderer, tmp_path, target).score > 0.99


def test_a_symbol_placed_over_a_label_hides_it(renderer, tmp_path):
    cover = ('<svg style="position:absolute;left:470px;top:290px" width="170" height="50"><defs>'
             '<rect id="cell" width="170" height="50" fill="#fad51f"/></defs><use href="#cell"/></svg>')
    assert "Take PrEP" in check(renderer, tmp_path, extra=cover).details["missing_phrases"]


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


def label(text):
    return f'<div class="l" style="left:80px;top:450px">{text}</div>'


@pytest.mark.parametrize(
    "text, supported",
    [("Get tested", 1.0), ("3", 1.0), ("Tip", 0.75), ("50%", 0.5), ("Truvada", 0.5),
     ("Truvada 50%", 0.0), ("condoms \u2260 PrEP", 0.0), ("condoms \u2265 PrEP", 0.5), ("condoms = PrEP", 1.0),
     ("Stop taking pills when you feel better", 0.0)],
)
def test_text_the_prompt_did_not_give_lowers_supported(renderer, tmp_path, text, supported):
    assert check(renderer, tmp_path, extra=label(text)).components["supported"] == supported


@pytest.mark.parametrize(
    "svg",
    ['<defs><g id="z"><text y="30" font-size="24">Truvada 99%</text></g></defs>',
     '<symbol id="z"><text y="30" font-size="24">Truvada 99%</text></symbol>',
     '<g style="display:none"><g id="z"><text y="30" font-size="24">Truvada 99%</text></g></g>'],
    ids=["defs", "symbol", "hidden-group"],
)
def test_text_placed_with_use_is_checked_too(renderer, tmp_path, svg):
    extra = f'<svg style="position:absolute;left:80px;top:400px" width="400" height="60">{svg}<use href="#z"/></svg>'
    assert check(renderer, tmp_path, extra=extra).components["supported"] == 0.0


def test_a_drawn_equals_sign_and_a_slash_do_not_hide_the_words():
    from infographics.rewards.page_text import words_of

    assert words_of("Undetectable = Untransmittable") == ["undetectable", "untransmittable"]
    assert words_of("Rash/Allergy") == words_of("Rash / Allergy")
    assert words_of("U=U") == ["u=u"]


def test_style_earns_nothing_when_the_text_is_unreadable(renderer, tmp_path):
    cover = '<div style="position:absolute;left:0;top:0;width:1080px;height:760px;background:#51b4d6"></div>'
    result = check(renderer, tmp_path, extra=cover)
    assert result.components["style"] > 0.5 and result.score == 0.0
