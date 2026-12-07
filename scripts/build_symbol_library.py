"""Build the shared symbol library from the gold pages (see src/infographics/harness/symbols.py).

    python scripts/build_symbol_library.py

Checks that every gold page with the full block (02-16) defines the same symbols identically, then
adds the catalog's <symbol> icons from the other training pages (17-19 define their own icons, with
a viewBox). Test pages are skipped, so their icons stay out of the library. Writes
data/infographics_html/symbols.{svg,css,json}. symbols.json holds each symbol's bounding box
(measured in Chromium) or, for a <symbol> icon, its viewBox, and its description from
configs/symbol_catalog.yaml.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import xml.etree.ElementTree as ET  # noqa: E402

import yaml  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from infographics.harness import symbols  # noqa: E402
from infographics.promptgen.seeds import load_seeds  # noqa: E402

CATALOG = ROOT / "configs" / "symbol_catalog.yaml"


def main() -> None:
    test_files = {s["source_file"] for s in load_seeds() if s["split"] == "test"}
    pages = [p for p in sorted(symbols.LIBRARY_DIR.glob("[0-9][0-9]_*.html")) if p.name not in test_files]
    blocks, others = {}, []
    for page in pages:
        try:
            inner, root = symbols.extract_library(page.read_text(encoding="utf-8"))
        except ValueError:  # no :root colour variables: a page with its own icons (17-19)
            others.append(page)
            continue
        elements = symbols.parse_defs(inner)
        blocks[page.name] = (inner, root, {e.get("id"): symbols.canonical(e) for e in elements})
    full = max(len(b[2]) for b in blocks.values())
    sources = {name: b for name, b in blocks.items() if len(b[2]) == full}
    first_name, (inner, root, library) = next(iter(sources.items()))
    for name, (_, other_root, other) in sources.items():
        if other != library or other_root != root:
            sys.exit(f"{name} defines the shared block differently from {first_name}")
    partial = sorted(set(blocks) - set(sources))
    print(f"library: {len(library)} symbols, identical in {len(sources)} pages; partial block in {partial}")

    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["symbols"]
    icons: dict[str, tuple[str, str]] = {}  # the other pages' catalog icons: id -> (markup, canonical)
    for page in others:
        for element in symbols.parse_defs(re.search(r"<defs>(.*?)</defs>", page.read_text(encoding="utf-8"), re.S).group(1)):
            ident = element.get("id")
            if ident in catalog and ident not in library:
                if ident in icons and symbols.canonical(element) != icons[ident][1]:
                    sys.exit(f"{page.name} draws {ident} differently from an earlier page")
                markup = re.sub(r' xmlns="[^"]+"', "", ET.tostring(element, encoding="unicode"))
                icons[ident] = (markup, symbols.canonical(element))
    for ident, (markup, canon) in icons.items():
        library[ident] = canon
        inner += "\n    " + markup
    print(f"added {len(icons)} icons from {[p.name for p in others]}")
    if set(catalog) != set(library):
        sys.exit(f"{CATALOG.name} and the library differ: "
                 f"missing {sorted(set(library) - set(catalog))}, extra {sorted(set(catalog) - set(library))}")

    svg = (f'<svg xmlns="{symbols.SVG_NS}" width="0" height="0" aria-hidden="true" '
           f'style="position:absolute;width:0;height:0;overflow:hidden" data-symbol-library="1">'
           f"<defs>\n{inner}\n</defs></svg>")
    symbols.LIBRARY_SVG.write_text(svg, encoding="utf-8")
    symbols.LIBRARY_CSS.write_text(root + "\n", encoding="utf-8")

    measurable = [i for i in library if i not in icons and (not isinstance(catalog[i], dict)
                  or not catalog[i].get("internal"))]
    uses = "".join(f'<use id="u-{i}" href="#{i}"/>' for i in measurable)
    page = (f"<!doctype html><html><head><style>{root}</style></head><body>{svg}"
            f'<svg xmlns="{symbols.SVG_NS}" width="2488" height="1738" viewBox="0 0 2488 1738">{uses}</svg>'
            "</body></html>")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page()
        tab.set_content(page)
        boxes = tab.evaluate(
            "ids => Object.fromEntries(ids.map(i => { const b = document.getElementById('u-' + i).getBBox();"
            " return [i, [b.x, b.y, b.width, b.height].map(v => Math.round(v))]; }))",
            measurable,
        )
        browser.close()

    entries = []
    for ident in library:
        spec = catalog[ident]
        internal = isinstance(spec, dict) and spec.get("internal", False)
        description = spec["description"] if isinstance(spec, dict) else spec
        entry = {"id": ident, "description": description, "internal": internal}
        if ident in boxes:
            x, y, w, h = boxes[ident]
            entry["bbox"] = {"x": x, "y": y, "width": w, "height": h}
        if ident in icons:
            entry["viewBox"] = re.search(r'viewBox="([^"]+)"', icons[ident][0]).group(1)
        entries.append(entry)
    symbols.LIBRARY_JSON.write_text(json.dumps({"source": first_name, "symbols": entries}, indent=1) + "\n",
                                    encoding="utf-8")
    for e in entries:
        print(f"  {e['id']:10} {str(e.get('bbox', e.get('viewBox', '-'))):48} {e['description']}")
    print(f"wrote {symbols.LIBRARY_SVG.name}, {symbols.LIBRARY_CSS.name}, {symbols.LIBRARY_JSON.name}")


if __name__ == "__main__":
    main()
