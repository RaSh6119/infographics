"""Decide, for each piece of text on a rendered page, whether a reader can actually see it.

Input is the renderer's inspection (Renderer.render(..., inspect=True)): the DOM's text items and
three screenshots of the same layout:

    A  the page as rendered
    B  the same page with text glyphs transparent        -> what is behind the text
    C  only the text, black on white, all else hidden     -> where the glyphs are

A glyph pixel (dark in C) counts as drawn when A differs from B there. Text covered by an icon,
hidden with opacity or visibility, or drawn in its background colour leaves A equal to B, so its
ink ratio is near 0. Text cut off by the page edge or by an overflow-hidden box is caught from its
boxes. Text that overlaps other text is caught by comparing boxes, since both are drawn.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image

from infographics.harness.renderer import PAGE_WIDTH

# A pixel in C is glyph ink when its darkest channel is below this (black text on white): the
# glyph cores, not their anti-aliased edges, so light but readable text still counts as drawn.
GLYPH_THRESHOLD = 96
# A and B differ at a pixel when some channel differs by more than this (0-255). Text closer than
# this to its background (e.g. #f0f0f0 on white) counts as not drawn.
DRAWN_THRESHOLD = 24
# Two text boxes overlap when they share more than this share of the smaller box.
OVERLAP_THRESHOLD = 0.3

_EDGE_PUNCTUATION = re.compile(r"^[^\w%=]+|[^\w%=]+$")
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"'})


def normalize_word(word: str) -> str:
    """Case- and edge-punctuation-insensitive, like metric 4, but keeps '=' so 'U=U' survives.
    Curly quotes count as straight ones: "doesn’t" on the page matches "doesn't" in the prompt."""
    word = unicodedata.normalize("NFKC", word).casefold().translate(_QUOTES)
    return _EDGE_PUNCTUATION.sub("", word)


def words_of(text: str) -> list[str]:
    """"/" separates words, hyphens are ignored ("get-ting" is "getting"), and standalone symbols
    are dropped: a page may draw the "=" in "Undetectable = Untransmittable"."""
    words = (normalize_word(w).replace("-", "") for w in text.replace("/", " ").split())
    return [w for w in words if any(c.isalnum() for c in w)]


@dataclass
class TextItem:
    text: str
    words: list[str]
    font_px: float
    font_family: str
    area: float
    in_page: float  # share of the text's box area inside the page and unclipped, 0-1
    ink_ratio: float | None  # share of glyph pixels actually drawn; None if no glyph pixels
    contrast: float  # WCAG contrast of the drawn text with what is behind it
    overlaps: bool = False  # overlaps another piece of text


@dataclass
class PageText:
    items: list[TextItem] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class _SymbolTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.open: list[tuple[str, str | None]] = []  # (tag, id) of the open elements
        self.placed: set[str] = set()                 # ids placed by a <use>
        self.texts: list[tuple[list, str]] = []       # (open elements, text)

    def handle_starttag(self, tag, attrs):
        self.handle_startendtag(tag, attrs)
        self.open.append((tag, dict(attrs).get("id")))

    def handle_startendtag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "use":
            self.placed.add((attrs.get("href") or attrs.get("xlink:href") or "").lstrip("#"))

    def handle_endtag(self, tag):
        for i in range(len(self.open) - 1, -1, -1):
            if self.open[i][0] == tag:
                del self.open[i:]
                return

    def handle_data(self, data):
        if data.strip() and any(tag in ("text", "foreignobject") for tag, _ in self.open):
            self.texts.append((list(self.open), data.strip()))


def symbol_texts(html: str) -> list[str]:
    """Text inside the page's own definitions (<defs>, <symbol>) and any element a <use> places. It
    can be drawn on the page without being a text item. Pass the HTML before the symbol library is
    injected, so the library's own lettering isn't included."""
    parser = _SymbolTextParser()
    parser.feed(html)
    return [text for elements, text in parser.texts
            if any(tag in ("defs", "symbol") or i in parser.placed for tag, i in elements)]


def _load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersect(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _visible_fraction(rects, clips, page_box) -> float:
    total = sum(_area(r) for r in rects)
    if total == 0:
        return 0.0
    kept = 0.0
    for rect in rects:
        box = _intersect(rect, page_box)
        for clip in clips:
            box = _intersect(box, clip)
        kept += _area(box)
    return kept / total


def _pixel_box(rect, shape) -> tuple[int, int, int, int] | None:
    height, width = shape[:2]
    x0, y0 = max(0, int(np.floor(rect[0]))), max(0, int(np.floor(rect[1])))
    x1, y1 = min(width, int(np.ceil(rect[2]))), min(height, int(np.ceil(rect[3])))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _luminance(rgb: np.ndarray) -> float:
    c = rgb / 255.0
    return float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722])


def _ink_and_contrast(rects, a, b, glyphs, drawn) -> tuple[float | None, float]:
    """The share of glyph pixels drawn, and the WCAG contrast of the drawn text: the strongest
    quarter of its pixels (the cores, not smoothed edges) against what is behind it."""
    boxes = [box for rect in rects if (box := _pixel_box(rect, glyphs.shape))]
    glyph = [glyphs[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
    ink = [g & drawn[y0:y1, x0:x1] for g, (x0, y0, x1, y1) in zip(glyph, boxes)]
    total, inked = sum(int(g.sum()) for g in glyph), sum(int(i.sum()) for i in ink)
    if not inked:
        return (0.0 if total else None), 1.0
    text = np.concatenate([a[y0:y1, x0:x1][i] for i, (x0, y0, x1, y1) in zip(ink, boxes)])
    behind = np.median(np.concatenate([b[y0:y1, x0:x1][i] for i, (x0, y0, x1, y1) in zip(ink, boxes)]), axis=0)
    distance = np.abs(text - behind).sum(axis=1)
    colour = np.median(text[distance >= np.quantile(distance, 0.75)], axis=0)
    dark, light = sorted((_luminance(colour), _luminance(behind)))
    return inked / total, (light + 0.05) / (dark + 0.05)


def _mark_overlaps(raw_items: list[dict], items: list[TextItem]) -> None:
    boxes = [(i, r) for i, raw in enumerate(raw_items) for r in raw["rects"] if _area(r) > 0]
    for n, (i, a) in enumerate(boxes):
        for j, b in boxes[n + 1 :]:
            if i == j:
                continue
            shared = _area(_intersect(a, b))
            if shared and shared / min(_area(a), _area(b)) > OVERLAP_THRESHOLD:
                items[i].overlaps = items[j].overlaps = True


def analyze_page(inspection: dict, page_png: str | Path) -> PageText:
    a = _load_rgb(page_png)
    b = _load_rgb(inspection["notext_png"])
    c = _load_rgb(inspection["textonly_png"])
    if not (a.shape == b.shape == c.shape):
        raise ValueError(f"inspection screenshots differ in size: {a.shape}, {b.shape}, {c.shape}")
    glyphs = c.min(axis=2) < GLYPH_THRESHOLD
    drawn = np.abs(a - b).max(axis=2) > DRAWN_THRESHOLD
    page_box = (0.0, 0.0, float(PAGE_WIDTH), float(a.shape[0]))

    raw_items = inspection["text_items"]
    items = []
    for raw in raw_items:
        ink_ratio, contrast = _ink_and_contrast(raw["rects"], a, b, glyphs, drawn)
        items.append(
            TextItem(
                text=raw["text"],
                words=words_of(raw["text"]),
                font_px=float(raw["font_px"]),
                font_family=raw["font_family"],
                area=sum(_area(r) for r in raw["rects"]),
                in_page=_visible_fraction(raw["rects"], raw["clips"], page_box),
                ink_ratio=ink_ratio,
                contrast=contrast,
            )
        )
    _mark_overlaps(raw_items, items)
    return PageText(items=items, width=int(a.shape[1]), height=int(a.shape[0]))
