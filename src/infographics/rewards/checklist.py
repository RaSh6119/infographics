"""Requirement checklist: rule-based scores for one rendered page (plan Phase 1, reward step 2).

Every check reads only what a reader can see (src/infographics/rewards/page_text.py), so text that
is hidden, covered, clipped or unreadable doesn't count. Components, each 0-1:

    required_text   share of required phrases whose words all appear in legible text
    no_added_facts  1 minus a penalty per number or drug name the prompt didn't give
    layout          share of text (by area) inside the page, unclipped, uncovered, not overlapping
    contrast        share of drawn text (by area) meeting WCAG 2 contrast
    length          visible words beyond the required text, against a budget
    icons           share of placed icons that the prompt allowed (only if it lists any)
    style           mean of: Arial share, palette share of coloured pixels, page height in range

Reading level is not scored: the required text is fixed by the prompt, so it's checked when the
fact bank is reviewed instead.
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

from .page_text import PageText, TextItem, normalize_word, words_of

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_ICON_ID = re.compile(r"\bdata-icon\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)


@dataclass
class ChecklistResult:
    score: float
    components: dict[str, float | None]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _legible(item: TextItem, config: dict) -> bool:
    return (
        item.ink_ratio is not None
        and item.ink_ratio >= config["min_ink_ratio"]
        and item.in_page >= config["min_in_page"]
        and item.font_px >= config["min_font_px"]
        and not item.overlaps
    )


def _drawn(item: TextItem, config: dict) -> bool:
    return item.ink_ratio is not None and item.ink_ratio >= config["min_ink_ratio"]


def score_required_text(prompt: Prompt, page: PageText, config: dict) -> tuple[float, list[str]]:
    legible = [item for item in page.items if _legible(item, config)]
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
    missing = []
    for phrase in prompt.required_text:
        needed = Counter(words_of(phrase))
        if any(available[w] < n for w, n in needed.items()):
            missing.append(phrase)
    return 1 - len(missing) / len(prompt.required_text), missing


def score_added_facts(prompt: Prompt, page: PageText, config: dict) -> tuple[float, list[str]]:
    given_numbers = set(_NUMBER.findall(prompt.prompt))
    given_words = set(words_of(prompt.prompt))
    added = []
    for item in page.items:
        if not _drawn(item, config):
            continue
        for number in _NUMBER.findall(item.text):
            standalone = item.text.strip(" .)#") == number
            if number in given_numbers:
                continue
            if standalone and number.isdigit() and 1 <= int(number) <= config["max_ordinal"]:
                continue  # a step badge
            added.append(number)
        added += [w for w in item.words if w in config["fact_terms"] and w not in given_words]
    score = max(0.0, 1 - config["added_fact_penalty"] * len(added))
    return score, added


def score_layout(page: PageText, config: dict) -> float:
    total = sum(item.area for item in page.items)
    if total == 0:
        return 0.0
    return sum(item.area for item in page.items if _legible(item, config)) / total


def score_contrast(page: PageText, config: dict) -> float | None:
    measured = [i for i in page.items if _drawn(i, config) and i.contrast is not None]
    total = sum(i.area for i in measured)
    if total == 0:
        return None
    return sum(i.area for i in measured if i.contrast >= i.required_contrast) / total


def score_length(prompt: Prompt, page: PageText, config: dict) -> tuple[float, int]:
    visible = Counter(w for item in page.items if _drawn(item, config) for w in item.words)
    required = Counter(w for phrase in prompt.required_text for w in words_of(phrase))
    extra = sum((visible - required).values())
    budget = max(config["length_min_budget"], config["length_budget_share"] * sum(required.values()))
    if extra <= budget:
        return 1.0, extra
    zero_at = config["length_zero_at"] * budget
    return max(0.0, 1 - (extra - budget) / (zero_at - budget)), extra


def score_icons(prompt: Prompt, html: str) -> tuple[float | None, list[str]]:
    if not prompt.allowed_icons:
        return None, []
    placed = [i.strip() for i in _ICON_ID.findall(html)]
    not_allowed = [i for i in placed if i not in prompt.allowed_icons]
    return (1 - len(not_allowed) / len(placed) if placed else 1.0), not_allowed


def _hex(colour: str) -> tuple[int, int, int]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i : i + 2], 16) for i in (0, 2, 4))


def score_style(page: PageText, page_png: str | Path, config: dict) -> tuple[float, dict]:
    words = [(item.font_family, len(item.words)) for item in page.items if _drawn(item, config)]
    total_words = sum(n for _, n in words)
    first_family = lambda family: family.split(",")[0].strip().strip("'\"").casefold()  # noqa: E731
    font = (
        sum(n for family, n in words if first_family(family) == config["font"]) / total_words
        if total_words else 0.0
    )

    with Image.open(page_png) as image:
        # int32: squared channel differences overflow int16
        pixels = np.asarray(image.convert("RGB"), dtype=np.int32).reshape(-1, 3)
    coloured = pixels[(pixels.max(axis=1) - pixels.min(axis=1)) >= config["saturation_min"]]
    if len(coloured):
        palette = np.array([_hex(c) for c in config["palette"]], dtype=np.int32)
        nearest = np.sqrt(((coloured[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        on_palette = float((nearest <= config["palette_tolerance"]).mean())
    else:
        on_palette = 1.0  # an all-grey page uses no off-palette colour

    low, high = config["height_range"]
    if low <= page.height <= high:
        height = 1.0
    elif page.height > high:
        height = max(0.0, 1 - (page.height - high) / high)
    else:
        height = max(0.0, page.height / low)

    parts = {"font": font, "palette": on_palette, "height": height}
    return sum(parts.values()) / len(parts), parts


def score_checklist(
    prompt: Prompt, html: str, page: PageText, page_png: str | Path, config: dict
) -> ChecklistResult:
    required, missing = score_required_text(prompt, page, config)
    added_score, added = score_added_facts(prompt, page, config)
    length, extra_words = score_length(prompt, page, config)
    icons, not_allowed = score_icons(prompt, html)
    style, style_parts = score_style(page, page_png, config)
    components: dict[str, float | None] = {
        "required_text": required,
        "no_added_facts": added_score,
        "layout": score_layout(page, config),
        "contrast": score_contrast(page, config),
        "length": length,
        "icons": icons,
        "style": style,
    }
    weights = config["weights"]
    applicable = {k: v for k, v in components.items() if v is not None and weights.get(k, 0) > 0}
    total_weight = sum(weights[k] for k in applicable)
    score = sum(weights[k] * v for k, v in applicable.items()) / total_weight if total_weight else 0.0
    return ChecklistResult(
        score=round(score, 6),
        components=components,
        details={
            "missing_phrases": missing,
            "added_facts": added,
            "extra_words": extra_words,
            "icons_not_allowed": not_allowed,
            "style": style_parts,
            "illegible_text": [
                i.text for i in page.items if not _legible(i, config) and i.words
            ][:20],
        },
    )


__all__ = ["ChecklistResult", "score_checklist", "normalize_word"]
