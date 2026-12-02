"""Requirement checklist: rule-based scores for one rendered page (plan Phase 1, reward step 2).

Every check reads only what a reader can see (rewards/page_text.py), so text that is hidden,
covered, clipped or overlapping doesn't count. Components, each 0-1, weighted by the reward config:

    required_text   share of required phrases whose words all appear in legible text
    no_added_facts  1 minus a penalty per number or drug name the prompt didn't give
    layout          share of text (by area) that is legible: drawn, inside the page, not overlapping
    length          visible words beyond the required text, against a budget
    style           mean of: Arial share, palette share of coloured pixels, page height in range
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from infographics.harness.prompts import Prompt

from .page_text import PageText, TextItem, words_of

# Legibility
MIN_FONT_PX = 14       # smaller text doesn't count as legible
MIN_INK_RATIO = 0.6    # share of a text's glyph pixels that must actually be drawn
MIN_IN_PAGE = 0.95     # share of a text's box that must be inside the page and unclipped
# Added facts
ADDED_FACT_PENALTY = 0.5  # lost per number or drug name the prompt didn't give
MAX_ORDINAL = 10          # a standalone number up to this is a step badge, not a fact
FACT_TERMS = {"truvada", "descovy", "apretude", "yeztugo", "cabotegravir", "lenacapavir", "tenofovir",
              "emtricitabine", "pep", "doxypep", "u=u", "condom", "condoms"}
# Length: extra words allowed = max(8, half the required words); the score reaches 0 at 3x that
LENGTH_MIN_BUDGET = 8
LENGTH_BUDGET_SHARE = 0.5
LENGTH_ZERO_AT = 3.0
# Style
FONT = "arial"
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


def _legible(item: TextItem) -> bool:
    return _drawn(item) and item.in_page >= MIN_IN_PAGE and item.font_px >= MIN_FONT_PX and not item.overlaps


def score_required_text(prompt: Prompt, page: PageText) -> tuple[float, list[str]]:
    legible = [item for item in page.items if _legible(item)]
    available = Counter(w for item in legible for w in item.words)
    # A word broken across lines reads as one word. Within one text item: "get-ting" -> "getting".
    for word, count in list(available.items()):
        if "-" in word:
            available[word.replace("-", "")] += count
    # Across lines, each line its own text item: "deo-" + "dorant", "Rash/" + "Allergy".
    for item, following in zip(legible, legible[1:]):
        tail = item.text.rstrip()
        if tail.endswith(("-", "/")) and item.words and following.words:
            joiner = "/" if tail.endswith("/") else ""
            available[item.words[-1] + joiner + following.words[0]] += 1
    missing = [phrase for phrase in prompt.required_text
               if any(available[w] < n for w, n in Counter(words_of(phrase)).items())]
    return 1 - len(missing) / len(prompt.required_text), missing


def score_added_facts(prompt: Prompt, page: PageText) -> tuple[float, list[str]]:
    given_numbers = set(_NUMBER.findall(prompt.prompt))
    given_words = set(words_of(prompt.prompt))
    added = []
    for item in filter(_drawn, page.items):
        for number in _NUMBER.findall(item.text):
            badge = item.text.strip(" .)#") == number and number.isdigit() and 1 <= int(number) <= MAX_ORDINAL
            if number not in given_numbers and not badge:
                added.append(number)
        added += [w for w in item.words if w in FACT_TERMS and w not in given_words]
    return max(0.0, 1 - ADDED_FACT_PENALTY * len(added)), added


def score_layout(page: PageText) -> float:
    total = sum(item.area for item in page.items)
    return sum(item.area for item in page.items if _legible(item)) / total if total else 0.0


def score_length(prompt: Prompt, page: PageText) -> tuple[float, int]:
    visible = Counter(w for item in page.items if _drawn(item) for w in item.words)
    required = Counter(w for phrase in prompt.required_text for w in words_of(phrase))
    extra = sum((visible - required).values())
    budget = max(LENGTH_MIN_BUDGET, LENGTH_BUDGET_SHARE * sum(required.values()))
    if extra <= budget:
        return 1.0, extra
    return max(0.0, 1 - (extra - budget) / ((LENGTH_ZERO_AT - 1) * budget)), extra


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
    parts = {"font": font, "palette": on_palette, "height": height}
    return sum(parts.values()) / len(parts), parts


def score_checklist(prompt: Prompt, page: PageText, page_png: str | Path, config: dict) -> ChecklistResult:
    """config is the reward config's "checklist" section: weights and palette."""
    required, missing = score_required_text(prompt, page)
    added_score, added = score_added_facts(prompt, page)
    length, extra_words = score_length(prompt, page)
    style, style_parts = score_style(page, page_png, config["palette"])
    components = {
        "required_text": required,
        "no_added_facts": added_score,
        "layout": score_layout(page),
        "length": length,
        "style": style,
    }
    weights = config["weights"]
    score = sum(weights[k] * v for k, v in components.items()) / sum(weights[k] for k in components)
    return ChecklistResult(
        score=round(score, 6),
        components=components,
        details={
            "missing_phrases": missing,
            "added_facts": added,
            "extra_words": extra_words,
            "style": style_parts,
            "illegible_text": [i.text for i in page.items if not _legible(i) and i.words][:20],
        },
    )
