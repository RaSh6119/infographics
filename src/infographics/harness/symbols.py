"""The shared SVG symbol library from the project's hand-made infographics.

Pages 02-16 in data/infographics_html/ carry the same <defs> block (bottle, pill, cap, hero, CD4
boxers, people figures, ...), about 16 KB, and colour it through CSS variables (--navy, --sky, ...).
Fine-tuned models don't write that block: the system prompt lists the symbols
(configs/symbol_catalog.yaml) and a page places them with <use href="#hero" .../>. Before a page is
rendered, inject_library() adds the definitions and the colour variables.

Files, written by scripts/build_symbol_library.py:

    data/infographics_html/symbols.svg   a hidden <svg> holding the <defs>
    data/infographics_html/symbols.css   the :root colour variables the symbols use
    data/infographics_html/symbols.json  each symbol's id and bounding box, for the catalog

strip_library() is the reverse, for SFT targets: it removes the library definitions from a gold
page. A page definition with a library id but different drawing (page 01's smaller heart and star)
is renamed (heart -> heart-local) with its references, so the page still draws what it drew.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

LIBRARY_DIR = Path(__file__).resolve().parents[3] / "data" / "infographics_html"
LIBRARY_SVG = LIBRARY_DIR / "symbols.svg"
LIBRARY_CSS = LIBRARY_DIR / "symbols.css"
LIBRARY_JSON = LIBRARY_DIR / "symbols.json"
LOCAL_SUFFIX = "-local"

_DEFS = re.compile(r"<defs>(.*?)</defs>", re.S)
_ROOT_VARS = re.compile(r":root\s*\{[^}]*\}")
_ID = re.compile(r'\bid="([^"]+)"')


def parse_defs(inner: str) -> list[ET.Element]:
    """The top-level elements of a <defs> block's inner markup."""
    return list(ET.fromstring(f'<defs xmlns="{SVG_NS}">{inner}</defs>'))


def canonical(element: ET.Element) -> str:
    """Markup with whitespace between tags dropped, for comparing two definitions."""
    return re.sub(r">\s+<", "><", ET.tostring(element, encoding="unicode")).strip()


def extract_library(html: str) -> tuple[str, str]:
    """(defs inner markup, :root CSS) from a page carrying the shared block."""
    defs, root = _DEFS.search(html), _ROOT_VARS.search(html)
    if defs is None or root is None:
        raise ValueError("page has no <defs> block or no :root colour variables")
    return defs.group(1).strip("\n"), root.group(0)


@lru_cache(maxsize=4)
def _load(svg_path: str, css_path: str) -> tuple[str, str, dict[str, str]]:
    svg = Path(svg_path).read_text(encoding="utf-8")
    css = Path(css_path).read_text(encoding="utf-8")
    inner = _DEFS.search(svg).group(1)
    return svg, css, {el.get("id"): canonical(el) for el in parse_defs(inner)}


def load_library(svg_path: Path = LIBRARY_SVG, css_path: Path = LIBRARY_CSS) -> tuple[str, str, dict[str, str]]:
    """(hidden svg, :root css, {id: canonical markup}). Raises if the library hasn't been built."""
    if not Path(svg_path).exists():
        raise FileNotFoundError(f"{svg_path} is missing. Run: python scripts/build_symbol_library.py")
    return _load(str(svg_path), str(css_path))


def library_ids() -> set[str]:
    return set(load_library()[2])


def referenced_ids(html: str) -> set[str]:
    return set(re.findall(r'href="#([^"]+)"', html))


def needs_library(html: str) -> bool:
    """True if the page uses a library symbol it doesn't define itself."""
    if 'href="#' not in html:
        return False
    ids = library_ids()
    return bool((referenced_ids(html) & ids) - set(_ID.findall(html)))


def inject_library(html: str) -> str:
    """Add the symbol definitions (start of <body>) and colour variables (start of <head>, so the
    page's own :root, if any, wins). A page that uses no library symbol is returned unchanged."""
    if not needs_library(html):
        return html
    svg, css, _ = load_library()
    style = f'<style data-symbol-library="1">{css}</style>'
    head = re.search(r"<head[^>]*>", html, re.I)
    html = html[: head.end()] + style + html[head.end():] if head else style + html
    body = re.search(r"<body[^>]*>", html, re.I)
    if body is None:
        raise ValueError("page has no <body> to hold the symbol library")
    return html[: body.end()] + svg + html[body.end():]


def strip_library(html: str) -> str:
    """Remove the library's definitions from the page's first <defs> block (see the module docs)."""
    _, _, library = load_library()
    match = _DEFS.search(html)
    if match is None:
        return html
    kept, renames = [], {}
    for element in parse_defs(match.group(1)):
        ident = element.get("id")
        if ident in library and canonical(element) == library[ident]:
            continue
        if ident in library:  # same name, different drawing
            renames[ident] = ident + LOCAL_SUFFIX
            element.set("id", renames[ident])
        kept.append(element)
    if kept:
        body = "\n" + "\n".join("    " + re.sub(r' xmlns="[^"]+"', "", ET.tostring(e, encoding="unicode"))
                                for e in kept) + "\n  "
        replacement = f"<defs>{body}</defs>"
    else:
        replacement = ""
    html = html[: match.start()] + replacement + html[match.end():]
    for old, new in renames.items():
        html = html.replace(f'href="#{old}"', f'href="#{new}"')
    return html


def load_catalog(path: Path = LIBRARY_JSON) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["symbols"]
