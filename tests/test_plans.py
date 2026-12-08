"""The layout plan (promptgen/plans.py) is measured from the rendered page."""

from infographics.promptgen.plans import page_plans

PAGE = """<!DOCTYPE html><html><body style="margin:0">
<svg style="display:none"><symbol id="i-pill" viewBox="0 0 10 10"><circle cx="5" cy="5" r="5"/></symbol></svg>
<svg viewBox="0 0 1080 760" width="1080" height="760" font-family="Arial">
  <text x="40" y="80" font-size="56" font-weight="700" fill="#08344c">Big Title</text>
  <rect x="600" y="200" width="300" height="200" rx="12" fill="#fff" stroke="#66aa67" stroke-width="4"/>
  <use href="#i-pill" x="700" y="220" width="80" height="80"/>
  <text x="620" y="350" font-size="30" font-weight="700" fill="#08344c">Right tile</text>
  <rect x="100" y="200" width="300" height="200" rx="12" fill="#fff" stroke="#3576bc" stroke-width="4"/>
  <text x="120" y="340" font-size="30" font-weight="700" fill="#08344c">Left</text>
  <text x="120" y="372" font-size="22" fill="#08344c"><tspan x="120">two</tspan><tspan x="180" dy="0">words</tspan></text>
</svg></body></html>"""


def test_plan_reads_title_order_symbols_and_tiles():
    plan = page_plans([("p", PAGE)])["p"]
    lines = plan.splitlines()
    assert lines[0].startswith("Canvas 1080 x 760")  # the page's svg, not the hidden library
    assert lines[1].startswith('Title "Big Title"') and "56 bold" in lines[1]
    assert "2 rounded tiles about 300 x 200" in plan
    left = next(i for i, line in enumerate(lines) if '"Left two words"' in line)  # joined, tspans spaced
    right = next(i for i, line in enumerate(lines) if '"Right tile"' in line)
    assert left < right  # same row, left to right
    assert "symbol i-pill at (700,220)-(780,300)" in lines[right]
    assert "in rounded tile" in lines[right] and "#66aa67" in lines[right]
    assert "30 bold / 22" in lines[left] and "#3576bc" in lines[left]
