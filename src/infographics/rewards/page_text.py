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

Contrast is measured from pixels too (WCAG 2 ratio): text colour from A's most saturated glyph
pixels, background from B under the glyphs. That covers opacity, gradients and colour on images,
which the computed CSS colour does not.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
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
# For contrast, the text colour is the median of the glyph pixels farthest from the background.
TEXT_COLOUR_QUANTILE = 0.75

_EDGE_PUNCTUATION = re.compile(r"^[^\w%=]+|[^\w%=]+$")
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"'})


def normalize_word(word: str) -> str:
    """Case- and edge-punctuation-insensitive, like metric 4, but keeps '=' so 'U=U' survives.
    Curly quotes count as straight ones: "doesn’t" on the page matches "doesn't" in the prompt."""
    word = unicodedata.normalize("NFKC", word).casefold().translate(_QUOTES)
    return _EDGE_PUNCTUATION.sub("", word)


def words_of(text: str) -> list[str]:
    return [w for w in map(normalize_word, text.split()) if w]


@dataclass
class TextItem:
    text: str
    words: list[str]
    font_px: float
    bold: bool
    font_family: str
    area: float
    in_page: float  # share of the text's box area inside the page and unclipped, 0-1
    ink_ratio: float | None  # share of glyph pixels actually drawn; None if no glyph pixels
    contrast: float | None  # WCAG ratio; None if not measurable
    overlaps: bool = False  # overlaps another piece of text

    @property
    def large(self) -> bool:
        """WCAG 'large text': at least 24 px, or 18.66 px (14 pt) and bold."""
        return self.font_px >= 24 or (self.bold and self.font_px >= 18.66)

    @property
    def required_contrast(self) -> float:
        return 3.0 if self.large else 4.5


@dataclass
class PageText:
    items: list[TextItem] = field(default_factory=list)
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersect(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def relative_luminance(rgb: np.ndarray) -> float:
    channels = np.asarray(rgb, dtype=float) / 255.0
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2])


def contrast_ratio(a: np.ndarray, b: np.ndarray) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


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


def _ink_and_contrast(rects, a, b, glyphs, drawn) -> tuple[float | None, float | None]:
    glyph_total = drawn_total = 0
    text_pixels, background_pixels = [], []
    for rect in rects:
        box = _pixel_box(rect, a.shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        g = glyphs[y0:y1, x0:x1]
        d = drawn[y0:y1, x0:x1] & g
        glyph_total += int(g.sum())
        drawn_total += int(d.sum())
        if d.any():
            text_pixels.append(a[y0:y1, x0:x1][d])
            background_pixels.append(b[y0:y1, x0:x1][g])
    if glyph_total == 0:
        return None, None
    ink_ratio = drawn_total / glyph_total
    if not text_pixels:
        return ink_ratio, None
    text = np.concatenate(text_pixels)
    background = np.median(np.concatenate(background_pixels), axis=0)
    distance = np.abs(text - background).sum(axis=1)
    strongest = text[distance >= np.quantile(distance, TEXT_COLOUR_QUANTILE)]
    return ink_ratio, contrast_ratio(np.median(strongest, axis=0), background)


def _mark_overlaps(raw_items: list[dict], items: list[TextItem], threshold: float) -> None:
    boxes = [(i, r) for i, raw in enumerate(raw_items) for r in raw["rects"] if _area(r) > 0]
    for n, (i, a) in enumerate(boxes):
        for j, b in boxes[n + 1 :]:
            if i == j:
                continue
            shared = _area(_intersect(a, b))
            if shared and shared / min(_area(a), _area(b)) > threshold:
                items[i].overlaps = items[j].overlaps = True


def analyze_page(
    inspection: dict, page_png: str | Path, overlap_threshold: float = 0.2
) -> PageText:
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
                bold=int(raw["font_weight"]) >= 700,
                font_family=raw["font_family"],
                area=sum(_area(r) for r in raw["rects"]),
                in_page=_visible_fraction(raw["rects"], raw["clips"], page_box),
                ink_ratio=ink_ratio,
                contrast=contrast,
            )
        )
    _mark_overlaps(raw_items, items, overlap_threshold)
    return PageText(items=items, width=int(a.shape[1]), height=int(a.shape[0]))
