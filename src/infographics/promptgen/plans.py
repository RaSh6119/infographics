"""A short layout plan for an approved page, measured from the page itself in the browser.

Used as the "thinking" of SFT examples (make_sft_set.py --plans): the model learns to write the plan
first, then the HTML. The plan says, in the page's own SVG units (its viewBox):

    Canvas    the viewBox
    Title     the largest text near the top: box, font size, weight, colour
    Layout    the repeated containers (tiles, circles) that hold the labels
    1., 2.    each text block in reading order: its box and font size, the shared symbols placed
              next to it (nearest <use>), and the tile or circle around it
    Other     symbols not next to any text
    Check     what to make sure of before writing

A text block is one or more <text> lines that sit together (a heading and its detail line). Every
number is read from the rendered page, so the plan always matches the answer.

    plans = page_plans([(seed_id, html_with_library), ...])   # {seed_id: plan text}
"""

from __future__ import annotations

import math
import re

from playwright.sync_api import sync_playwright

MEASURE_JS = r"""
() => {
  // The page's own drawing: the largest <svg> (the injected symbol library is a hidden one).
  const area = (e) => { const r = e.getBoundingClientRect(); return r.width * r.height; };
  const root = [...document.querySelectorAll("svg")].filter((e) => !e.parentElement.closest("svg"))
    .sort((a, b) => area(b) - area(a))[0];
  const ctm = root.getScreenCTM();
  const inv = ctm.inverse();
  const unit = 1 / Math.hypot(ctm.a, ctm.b);            // screen px -> root SVG units
  const vb = root.viewBox.baseVal;
  const hidden = (el) => el.closest("defs, symbol, clipPath, mask, pattern, marker");
  const box = (el) => {
    const r = el.getBoundingClientRect();
    const a = new DOMPoint(r.left, r.top).matrixTransform(inv);
    const b = new DOMPoint(r.right, r.bottom).matrixTransform(inv);
    return [a.x, a.y, b.x, b.y];
  };
  const texts = [...root.querySelectorAll("text")]
    .filter((t) => !hidden(t) && t.textContent.trim())
    .map((t) => {
      const s = getComputedStyle(t);
      const m = t.getScreenCTM();
      // A <tspan> with its own x, y or dy starts a new line: keep a space there.
      const parts = [...t.childNodes].map((n, i) =>
        (i && n.nodeType === 1 && ["x", "y", "dy"].some((a) => n.hasAttribute(a)) ? " " : "") + n.textContent);
      return {text: parts.join("").replace(/\s+/g, " ").trim(), box: box(t),
              size: parseFloat(s.fontSize) * Math.hypot(m.a, m.b) * unit,
              weight: parseInt(s.fontWeight, 10) || 400, fill: s.fill};
    })
    .filter((t) => t.box[2] > t.box[0]);
  const uses = [...root.querySelectorAll("use")]
    .filter((u) => !hidden(u))
    .map((u) => ({id: (u.getAttribute("href") || u.getAttribute("xlink:href") || "").replace("#", ""),
                  box: box(u)}))
    .filter((u) => u.box[2] > u.box[0]);
  const shapes = [...root.querySelectorAll("rect, circle, ellipse")]
    .filter((e) => !hidden(e))
    .map((e) => {
      const s = getComputedStyle(e);
      return {kind: e.tagName === "rect" ? (parseFloat(e.getAttribute("rx") || "0") > 0 ? "rounded tile" : "box")
                                         : "circle",
              box: box(e), fill: s.fill, stroke: s.stroke, stroke_width: parseFloat(s.strokeWidth) || 0};
    });
  return {viewbox: [vb.x, vb.y, vb.width, vb.height], texts, uses, shapes};
}
"""

WHITE = {"#ffffff", "#fff", "none", "transparent", ""}


def _hex(colour: str) -> str:
    m = re.match(r"rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)", colour or "")
    if not m:
        return "none" if colour in ("none", "", None) else colour
    if m.group(4) is not None and float(m.group(4)) == 0:
        return "none"
    return "#{:02x}{:02x}{:02x}".format(*(int(m.group(i)) for i in (1, 2, 3)))


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _union(a, b) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _gap(a, b) -> float:
    """Distance between two boxes (0 if they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _contains(outer, inner, slack: float = 2.0) -> bool:
    return (outer[0] - slack <= inner[0] and outer[1] - slack <= inner[1]
            and outer[2] + slack >= inner[2] and outer[3] + slack >= inner[3])


def _r(b) -> str:
    return f"({round(b[0])},{round(b[1])})-({round(b[2])},{round(b[3])})"


def _blocks(texts: list[dict]) -> list[dict]:
    """Join <text> lines that belong together: the next line just below and overlapping
    horizontally, or a piece on the same line right after."""
    blocks: list[dict] = []
    for t in texts:
        b = blocks[-1] if blocks else None
        if b:
            last = b["lines"][-1]
            size = max(t["size"], last["size"])
            below = (-0.3 * size <= t["box"][1] - last["box"][3] <= 0.9 * size
                     and min(t["box"][2], b["box"][2]) > max(t["box"][0], b["box"][0]))
            same_line = (abs((t["box"][1] + t["box"][3]) / 2 - (last["box"][1] + last["box"][3]) / 2) < 0.3 * size
                         and 0 <= t["box"][0] - last["box"][2] <= 1.0 * size)
            if below or same_line:
                b["lines"].append(t)
                b["box"] = _union(b["box"], t["box"])
                continue
        blocks.append({"lines": [t], "box": list(t["box"])})
    return blocks


def _sizes(block: dict) -> str:
    seen = []
    for line in block["lines"]:
        label = f"{round(line['size'])}{' bold' if line['weight'] >= 600 else ''}"
        if label not in seen:
            seen.append(label)
    return " / ".join(seen)


def plan_from_measurements(m: dict) -> str:
    vx, vy, vw, vh = m["viewbox"]
    canvas_area = vw * vh
    blocks = _blocks(m["texts"])
    if not blocks:
        return f"Canvas {round(vw)} x {round(vh)}."

    # Title: the largest text in the top quarter.
    top = [b for b in blocks if b["box"][1] < vy + vh * 0.25] or blocks
    title = max(top, key=lambda b: max(line["size"] for line in b["lines"]))
    rest = [b for b in blocks if b is not title]

    # Each symbol goes with the nearest text block, if it is close enough.
    near = 0.15 * vw
    other_uses = []
    for b in rest:
        b["uses"] = []
    for u in m["uses"]:
        if not rest:
            other_uses.append(u)
            continue
        best = min(rest, key=lambda b: _gap(b["box"], u["box"]))
        (best["uses"] if _gap(best["box"], u["box"]) <= near else other_uses).append(u)

    # Container: the smallest visible shape around the block (not the page background).
    def visible(s):
        return (_hex(s["stroke"]) not in WHITE and s["stroke_width"] > 0) or _hex(s["fill"]) not in WHITE

    shapes = [s for s in m["shapes"] if visible(s) and _area(s["box"]) < 0.5 * canvas_area]
    for b in rest:
        around = [s for s in shapes if _contains(s["box"], b["box"])]
        b["container"] = min(around, key=lambda s: _area(s["box"])) if around else None

    # Reading order: rows from the top, left to right within a row.
    def top(b):  # a block in a tile starts where its tile starts
        return (b["container"] or b)["box"][1]

    rest.sort(key=top)
    rows: list[list[dict]] = []
    for b in rest:
        if rows and top(b) - top(rows[-1][0]) < 0.05 * vh:
            rows[-1].append(b)
        else:
            rows.append([b])
    ordered = [b for row in rows for b in sorted(row, key=lambda b: b["box"][0])]

    lines = [f"Canvas {round(vw)} x {round(vh)} (viewBox {round(vx)} {round(vy)} {round(vw)} {round(vh)})."]
    t0 = title["lines"][0]
    lines.append(f'Title "{" ".join(line["text"] for line in title["lines"])}" at {_r(title["box"])}, '
                 f'{_sizes(title)}, {_hex(t0["fill"])}.')

    groups: dict[tuple, list[dict]] = {}
    for b in ordered:
        c = b["container"]
        if c:
            w, h = c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]
            groups.setdefault((c["kind"], round(w / 10) * 10, round(h / 10) * 10), []).append(c)
    layout = []
    for (kind, w, h), cs in groups.items():
        unique = {tuple(round(v) for v in c["box"]) for c in cs}
        if len(unique) > 1:
            colours = sorted({_hex(c["stroke"]) if c["stroke_width"] > 0 and _hex(c["stroke"]) not in WHITE
                              else _hex(c["fill"]) for c in cs})
            layout.append(f"{len(unique)} {kind}s about {w} x {h} ({', '.join(colours)})")
    if layout:
        lines.append("Layout: " + "; ".join(layout) + ".")

    lines.append("In reading order:")
    for i, b in enumerate(ordered, 1):
        text = " ".join(line["text"] for line in b["lines"])
        parts = [f'{i}. "{text}" at {_r(b["box"])}, {_sizes(b)}, {_hex(b["lines"][0]["fill"])}']
        if b["uses"]:
            ids: dict[str, list] = {}
            for u in b["uses"]:
                ids.setdefault(u["id"], []).append(u["box"])
            for sid, boxes in ids.items():
                area = boxes[0]
                for bx in boxes[1:]:
                    area = _union(area, bx)
                parts.append(f"symbol {sid}{f' x{len(boxes)}' if len(boxes) > 1 else ''} at {_r(area)}")
        c = b["container"]
        if c:
            colour = _hex(c["stroke"]) if c["stroke_width"] > 0 and _hex(c["stroke"]) not in WHITE \
                else _hex(c["fill"])
            parts.append(f"in {c['kind']} {_r(c['box'])} {colour}")
        lines.append("; ".join(parts) + ".")
    if other_uses:
        ids: dict[str, list] = {}
        for u in other_uses:
            ids.setdefault(u["id"], []).append(u["box"])
        lines.append("Other symbols: " + "; ".join(
            f"{sid}{f' x{len(bs)}' if len(bs) > 1 else ''} at {_r(bs[0])}" for sid, bs in ids.items()) + ".")
    lines.append(f"Check: all text inside 0-{round(vw)} x 0-{round(vh)} and inside its container; "
                 "no symbol over text; only the given labels; palette colours.")
    return "\n".join(lines)


def page_plans(pages: list[tuple[str, str]]) -> dict[str, str]:
    """{id: plan} for (id, html) pairs; the html must already have the symbol library injected."""
    plans = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(viewport={"width": 1080, "height": 800}, device_scale_factor=1,
                                      offline=True)
        page = context.new_page()
        for pid, html in pages:
            page.set_content(html, wait_until="load")
            plans[pid] = plan_from_measurements(page.evaluate(MEASURE_JS))
        browser.close()
    return plans
