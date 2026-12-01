"""Build the shared symbol library from the gold pages (see src/infographics/harness/symbols.py).

    python scripts/build_symbol_library.py

Checks that every gold page with the full block (02-16) defines the same symbols identically, then
writes data/infographics_html/symbols.{svg,css,json}. symbols.json holds each symbol's bounding box
(measured in Chromium) and its description from configs/symbol_catalog.yaml.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from infographics.harness import symbols  # noqa: E402

CATALOG = ROOT / "configs" / "symbol_catalog.yaml"


def main() -> None:
    pages = sorted(symbols.LIBRARY_DIR.glob("[0-9][0-9]_*.html"))
    blocks = {}
    for page in pages:
        inner, root = symbols.extract_library(page.read_text(encoding="utf-8"))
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
    if set(catalog) != set(library):
        sys.exit(f"{CATALOG.name} and the library differ: "
                 f"missing {sorted(set(library) - set(catalog))}, extra {sorted(set(catalog) - set(library))}")

    svg = (f'<svg xmlns="{symbols.SVG_NS}" width="0" height="0" aria-hidden="true" '
           f'style="position:absolute;width:0;height:0;overflow:hidden" data-symbol-library="1">'
           f"<defs>\n{inner}\n</defs></svg>")
    symbols.LIBRARY_SVG.write_text(svg, encoding="utf-8")
    symbols.LIBRARY_CSS.write_text(root + "\n", encoding="utf-8")

    measurable = [i for i in library if catalog[i] is not None and not isinstance(catalog[i], dict)
                  or isinstance(catalog[i], dict) and not catalog[i].get("internal")]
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
        entries.append(entry)
    symbols.LIBRARY_JSON.write_text(json.dumps({"source": first_name, "symbols": entries}, indent=1) + "\n",
                                    encoding="utf-8")
    for e in entries:
        print(f"  {e['id']:10} {str(e.get('bbox', '-')):48} {e['description']}")
    print(f"wrote {symbols.LIBRARY_SVG.name}, {symbols.LIBRARY_CSS.name}, {symbols.LIBRARY_JSON.name}")


if __name__ == "__main__":
    main()
