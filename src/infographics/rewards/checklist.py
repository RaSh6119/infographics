"""Requirement checklist: rule-based scores for one rendered page (plan Phase 1, reward step 2).

Every check reads only what a reader can see (rewards/page_text.py), so text that is hidden,
covered, clipped or overlapping doesn't count.

    required_text   share of required phrases whose words all appear in readable text: 14 px or
                    more, not too faint
    layout          share of text (by area) that is drawn, inside the page, not overlapping
    style           mean of: Arial share, palette share of coloured pixels, page height in range
    supported       1 minus a penalty per word, number, drug name or symbol the prompt (or the
                    approved page it comes from) didn't give

    checklist = 0.5 * required_text + 0.5 * layout * style

Style only counts as far as the text is readable. supported is not part of the checklist: it
multiplies the whole reward (rewards/reward.py), so good design can't make up for an added claim.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from infographics.harness.prompts import Prompt

from .page_text import PageText, TextItem, symbol_texts, words_of

# Legibility
MIN_FONT_PX = 14       # required text smaller than this doesn't count
MIN_INK_RATIO = 0.6    # share of a text's glyph pixels that must actually be drawn
MIN_IN_PAGE = 0.95     # share of a text's box that must be inside the page and unclipped
MIN_CONTRAST = 2.5     # required text only; below the WCAG 3:1 for large text, so the gold pages' green AM/PM (2.8:1) passes
# Unsupported content
WORD_PENALTY = 0.25   # per word that isn't in the prompt
FACT_PENALTY = 0.5    # per number, drug name or symbol (such as "\u2265") that isn't in the prompt
MAX_ORDINAL = 10      # a standalone number up to this is a step badge, not a fact
SAFE_SYMBOLS = "=+|~\u2190\u2192\u2194"
FACT_TERMS = {"truvada", "descovy", "apretude", "yeztugo", "cabotegravir", "lenacapavir", "tenofovir",
              "emtricitabine", "pep", "doxypep", "u=u", "condom", "condoms"}
# Style
FONT = "arial"
PALETTE_FULL = 0.95     # this on-palette share gets full marks: smoothed edges are never exact
PALETTE_TOLERANCE = 60  # RGB distance to the nearest palette colour (anti-aliasing slack)
SATURATION_MIN = 40     # pixels with (max - min channel) below this are grey/white: ignored
HEIGHT_RANGE = (600, 1000)  # px; the contract asks for about 760

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class ChecklistResult:
    score: float
    components: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _drawn(item: TextItem) -> bool:
    return item.ink_ratio is not None and item.ink_ratio >= MIN_INK_RATIO


def _readable(item: TextItem) -> bool:
    return _drawn(item) and item.in_page >= MIN_IN_PAGE and not item.overlaps


def _legible_label(item: TextItem) -> bool:
    """Stricter, for required text only: lettering inside pictures may be small or faint."""
    return _readable(item) and item.font_px >= MIN_FONT_PX and item.contrast >= MIN_CONTRAST


def _page_words(items: list[TextItem], vocab: set[str]) -> list[str]:
    """The words of the text items, joining a word split over two items ("deo-" + "dorant") when
    the joined word is in vocab."""
    words: list[str] = []
    joinable = False
    for item in items:
        new = list(item.words)
        if joinable and words and new and words[-1] + new[0] in vocab:
            words[-1] += new.pop(0)
        words += new
        joinable = re.search(r"\w-$", item.text.rstrip()) is not None
    return words


def _source(prompt: Prompt) -> str:
    """The prompt, plus the full description of the approved page it was made from (seed prompts
    carry it in meta), so a prompt that leaves the pictures out doesn't penalise what the page shows."""
    return prompt.prompt + "\n" + prompt.meta.get("approved_text", "")


def _vocab(prompt: Prompt) -> set[str]:
    return set(words_of(_source(prompt))) | {w for phrase in prompt.required_text for w in words_of(phrase)}


def score_required_text(prompt: Prompt, page: PageText) -> tuple[float, list[str]]:
    available = Counter(_page_words([i for i in page.items if _legible_label(i)], _vocab(prompt)))
    missing = [phrase for phrase in prompt.required_text if Counter(words_of(phrase)) - available]
    return 1 - len(missing) / len(prompt.required_text), missing


def score_supported(prompt: Prompt, page: PageText, html: str) -> tuple[float, dict[str, list[str]]]:
    drawn = [item for item in page.items if _drawn(item)]
    vocab = _vocab(prompt)
    source = _source(prompt)
    given_numbers = set(_NUMBER.findall(source))
    texts = symbol_texts(html)  # drawn through <use>, so not among the page's text items
    all_words = _page_words(drawn, vocab) + [w for text in texts for w in words_of(text)]
    words = [w for w in all_words if w not in vocab]
    facts = [w for w in words if w in FACT_TERMS]
    words = [w for w in words if w not in FACT_TERMS and not _NUMBER.search(w)]  # numbers: below
    for text in [item.text for item in drawn] + texts:
        for number in _NUMBER.findall(text):
            badge = text.strip(" .)#") == number and number.isdigit() and 1 <= int(number) <= MAX_ORDINAL
            if number not in given_numbers and not badge:
                facts.append(number)
        facts += [c for c in unicodedata.normalize("NFKC", text)
                  if unicodedata.category(c) == "Sm" and c not in SAFE_SYMBOLS and c not in source]
    score = max(0.0, 1 - WORD_PENALTY * len(words) - FACT_PENALTY * len(facts))
    if "\u2260" in facts:  # reverses the meaning of the claim it's in
        score = 0.0
    return score, {"words": words, "facts": facts}


def score_layout(page: PageText) -> float:
    total = sum(item.area for item in page.items)
    return sum(item.area for item in page.items if _readable(item)) / total if total else 0.0


def score_style(page: PageText, page_png: str | Path, palette: list[str]) -> tuple[float, dict]:
    words = [(item.font_family.split(",")[0].strip().strip("'\"").casefold(), len(item.words))
             for item in page.items if _drawn(item)]
    total_words = sum(n for _, n in words)
    font = sum(n for family, n in words if family == FONT) / total_words if total_words else 0.0

    with Image.open(page_png) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.int32).reshape(-1, 3)
    coloured = pixels[(pixels.max(axis=1) - pixels.min(axis=1)) >= SATURATION_MIN]
    if len(coloured):
        colours = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in palette], dtype=np.int32)
        nearest = np.sqrt(((coloured[:, None, :] - colours[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        on_palette = float((nearest <= PALETTE_TOLERANCE).mean())
    else:
        on_palette = 1.0  # an all-grey page uses no off-palette colour

    low, high = HEIGHT_RANGE
    height = 1.0 if low <= page.height <= high else max(0.0, min(page.height / low, 2 - page.height / high))
    parts = {"font": font, "palette": min(1.0, on_palette / PALETTE_FULL), "height": height}
    return sum(parts.values()) / len(parts), parts


def score_checklist(prompt: Prompt, html: str, page: PageText, page_png: str | Path, config: dict) -> ChecklistResult:
    """config is the reward config's "checklist" section (the palette); html is the page as the
    model wrote it, before the symbol library is injected."""
    required, missing = score_required_text(prompt, page)
    supported, unsupported = score_supported(prompt, page, html)
    layout = score_layout(page)
    style, style_parts = score_style(page, page_png, config["palette"])
    return ChecklistResult(
        score=round(0.5 * required + 0.5 * layout * style, 6),
        components={"required_text": required, "layout": layout, "style": style, "supported": supported},
        details={
            "missing_phrases": missing,
            "unsupported": unsupported,
            "style": style_parts,
            "unreadable_text": [i.text for i in page.items if not _readable(i) and i.words][:20],
        },
    )
