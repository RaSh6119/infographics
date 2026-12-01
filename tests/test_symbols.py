import numpy as np
import pytest
from PIL import Image

from infographics.harness.renderer import Renderer
from infographics.harness.symbols import LIBRARY_SVG, inject_library, library_ids, needs_library, strip_library
from infographics.promptgen.seeds import SEED_DIR, gold_html, load_seeds

pytestmark = pytest.mark.skipif(not LIBRARY_SVG.exists(), reason="run scripts/build_symbol_library.py")

PAGE = """<!doctype html><html><head><style>body{{margin:0}}</style></head><body>
<svg viewBox="0 0 400 300" width="400" height="300">{defs}<use href="#{ref}" transform="translate(200,150)"/></svg>
</body></html>"""


def test_library_has_the_shared_symbols():
    assert {"hero", "sick", "cap", "heartpill", "cd4up"} <= library_ids()


def test_inject_only_when_a_library_symbol_is_used_and_not_defined():
    uses_hero = PAGE.format(defs="", ref="hero")
    assert needs_library(uses_hero)
    injected = inject_library(uses_hero)
    assert 'data-symbol-library="1"' in injected and injected.index("<style data-symbol") < injected.index("<style>")
    own = PAGE.format(defs='<defs><circle id="dot" r="5"/></defs>', ref="dot")
    assert inject_library(own) == own
    defines_hero = PAGE.format(defs='<defs><circle id="hero" r="5"/></defs>', ref="hero")
    assert not needs_library(defines_hero)


def test_strip_renames_a_local_definition_that_differs_from_the_library():
    page = PAGE.format(defs='<defs><path id="heart" d="M0,0 L5,5 Z"/></defs>', ref="heart")
    stripped = strip_library(page)
    assert 'id="heart-local"' in stripped and 'href="#heart-local"' in stripped
    assert 'href="#heart"' not in stripped


@pytest.fixture(scope="module")
def renderer():
    with Renderer(timeout_s=20) as instance:
        yield instance


@pytest.mark.skipif(not (SEED_DIR / "seeds.jsonl").exists(), reason="no gold pages")
@pytest.mark.parametrize("seed_id", ["01", "06", "14"])  # partial block, shared block, many symbols
def test_stripped_gold_page_with_library_injected_renders_identically(renderer, tmp_path, seed_id):
    seed = next(s for s in load_seeds() if s["id"] == seed_id)
    full = gold_html(seed)
    small = strip_library(full)
    assert len(small) < len(full)
    a = renderer.render(full, tmp_path / "a.png")
    b = renderer.render(inject_library(small), tmp_path / "b.png")
    assert a.ok and b.ok, b.failures
    pixels = [np.asarray(Image.open(p).convert("RGB"), dtype=int) for p in (a.png_path, b.png_path)]
    assert pixels[0].shape == pixels[1].shape
    assert not np.abs(pixels[0] - pixels[1]).any()
