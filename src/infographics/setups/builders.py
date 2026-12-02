"""Build the messages each setup sends to a model. Only these inputs differ between setups;
the system prompt, the prompts and everything after generation are shared.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from infographics.backends.base import Message
from infographics.harness.prompts import Prompt
from infographics.harness.renderer import Failure

ROOT = Path(__file__).resolve().parents[3]
SYSTEM_PROMPT_PATH = ROOT / "configs" / "system_prompt.md"
FEW_SHOT_DIR = ROOT / "data" / "few_shot"

# One reference page per type, as the plan asks: statistical, process and comparison.
FEW_SHOT_IMAGES = ["statistical_14E.png", "process_5E.png", "comparison_10E.png"]

FEW_SHOT_INTRO = (
    "These three reference infographics show the visual style to follow: how people, objects and "
    "symbols are drawn, and which colours are used for what. They are about HIV treatment, not "
    "prevention, so do not copy their text, topics or layouts."
)

Builder = Callable[[Prompt], list[Message]]


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def zero_shot(prompt: Prompt) -> list[Message]:
    return [
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": prompt.prompt},
    ]


def _few_shot_messages(prompt: Prompt, intro: str, images: list[str]) -> list[Message]:
    paths = [FEW_SHOT_DIR / name for name in images]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"few-shot reference images missing from {FEW_SHOT_DIR}: {missing}. They are not in git; "
            "copy them over from the laptop."
        )
    content = [{"type": "text", "text": intro}]
    content += [{"type": "image", "path": str(path)} for path in paths]
    content += [{"type": "text", "text": prompt.prompt}]
    return [
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": content},
    ]


def few_shot(prompt: Prompt) -> list[Message]:
    return _few_shot_messages(prompt, FEW_SHOT_INTRO, FEW_SHOT_IMAGES)


# Setup 2b (2026-11-19): the comparison treatment page is swapped for a prevention page, a six-card
# list of prevention strategies, which is shown last. The user chose that its look wins where it
# differs from the written style rules. Its topic matches clinic_list_001, so that prompt must not
# be run with this setup (run_setup.py --prompt-ids).
FEW_SHOT_B_IMAGES = ["statistical_14E.png", "process_5E.png", "list_prevention_strategies.png"]
FEW_SHOT_B_EXCLUDED_PROMPTS = {"clinic_list_001"}

FEW_SHOT_B_INTRO = (
    "These three reference infographics show the visual style to follow. The first two are about HIV "
    "treatment and show how people, objects and symbols are drawn and which colours are used for "
    "what. The third, about HIV prevention, shows the overall look to aim for: where it differs from "
    "the first two pages or from the style rules in the system prompt, follow the third page. Do not "
    "copy their text, topics or layouts."
)


def few_shot_b(prompt: Prompt) -> list[Message]:
    if prompt.id in FEW_SHOT_B_EXCLUDED_PROMPTS:
        raise ValueError(f"{prompt.id} matches a setup 2b reference page; leave it out of this setup")
    return _few_shot_messages(prompt, FEW_SHOT_B_INTRO, FEW_SHOT_B_IMAGES)


RAG_ICONS_INTRO = (
    "Icons you can use. These come from the Health Icons library. For each label below, choose the "
    "icon that fits it best; if none fits, draw your own symbol instead.\n"
    'To place an icon, write an empty element such as <svg data-icon="ICON_ID" width="96" height="96" '
    'style="color:#6283bb"></svg>: set its size and position as for any SVG, and its colour with the '
    "CSS color property. The icon's shapes are filled in automatically. Use only the icon IDs listed "
    "here."
)


@lru_cache(maxsize=1)
def _icons():
    from infographics.rag.icons import load_icons

    return load_icons()


@lru_cache(maxsize=1)
def _retrieved():
    from infographics.rag.retrieve import load_retrieved

    return load_retrieved()


def _candidates(prompt: Prompt) -> list[dict]:
    entries = _retrieved().get(prompt.id)
    if entries is None:
        raise FileNotFoundError(
            f"no icon retrieval for {prompt.id!r} in data/icons/retrieved_*.json. Run: "
            "python scripts/retrieve_icons.py --prompts <its prompt file>"
        )
    return entries


def rag_icons(prompt: Prompt) -> list[Message]:
    icons = _icons()
    lines = [RAG_ICONS_INTRO, ""]
    for entry in _candidates(prompt):
        label = prompt.required_text[entry["label_index"]]
        options = ", ".join(f"{c['id']} ({icons[c['id']].title})" for c in entry["icons"])
        lines.append(f"- {label}: {options}")
    return [
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": f"{prompt.prompt}\n\n" + "\n".join(lines)},
    ]


def offered_icons(prompt: Prompt) -> list[str]:
    return list(dict.fromkeys(c["id"] for e in _candidates(prompt) for c in e["icons"]))


def rag_icons_postprocess(prompt: Prompt, html: str) -> tuple[str, dict[str, Any], list[Failure]]:
    """Swap icon placeholders for the real SVGs before rendering; log which icons were used."""
    from infographics.rag.inline import inline_icons

    result = inline_icons(html, _icons())
    return result.html, result.log(offered_icons(prompt)), result.failures


RAG_ELEMENTS_INTRO = (
    "Icons you can use. IDs starting with elements/ are this project's own illustrations, drawn in "
    "the house style; they keep their own colours, so the CSS color property does not change them. "
    "The other IDs come from the Health Icons library and take their colour from the CSS color "
    "property. For each label below, choose the icon that fits it best; if none fits, draw your own "
    "symbol instead.\n"
    'To place an icon, write an empty element such as <svg data-icon="ICON_ID" width="96" height="96" '
    'style="color:#6283bb"></svg>: set its size and position as for any SVG. The icon itself is '
    "filled in automatically. Use only the icon IDs listed here."
)


@lru_cache(maxsize=1)
def _elements_and_icons():
    """Elements and Health Icons in one lookup, for the setup 3b prompt and inlining."""
    from infographics.rag.elements import load_elements

    return {**_icons(), **load_elements()}


@lru_cache(maxsize=1)
def _elements_retrieved():
    from infographics.rag.retrieve import load_elements_retrieved

    return load_elements_retrieved()


def _element_candidates(prompt: Prompt) -> list[dict]:
    entries = _elements_retrieved().get(prompt.id)
    if entries is None:
        raise FileNotFoundError(
            f"no elements retrieval for {prompt.id!r} in data/icons/elements_retrieved_*.json. Run: "
            "python scripts/retrieve_icons.py --elements-first --prompts <its prompt file>"
        )
    return entries


def rag_elements(prompt: Prompt) -> list[Message]:
    icons = _elements_and_icons()
    lines = [RAG_ELEMENTS_INTRO, ""]
    for entry in _element_candidates(prompt):
        label = prompt.required_text[entry["label_index"]]
        options = ", ".join(f"{c['id']} ({icons[c['id']].title})" for c in entry["icons"])
        lines.append(f"- {label}: {options}")
    return [
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": f"{prompt.prompt}\n\n" + "\n".join(lines)},
    ]


def offered_elements(prompt: Prompt) -> list[str]:
    return list(dict.fromkeys(c["id"] for e in _element_candidates(prompt) for c in e["icons"]))


def rag_elements_postprocess(prompt: Prompt, html: str) -> tuple[str, dict[str, Any], list[Failure]]:
    """As setup 3: swap placeholders for the real icons, and log which were used."""
    from infographics.rag.inline import inline_icons

    result = inline_icons(html, _elements_and_icons())
    log = result.log(offered_elements(prompt))
    log["elements_used"] = [i for i in log["icons_used"] if i.startswith("elements/")]
    return result.html, log, result.failures


@lru_cache(maxsize=1)
def _ft_system_prompt() -> str:
    from infographics.promptgen.sft import ft_system_prompt

    return ft_system_prompt()


def finetuned(prompt: Prompt) -> list[Message]:
    """Setup 6: the fine-tuning system prompt (with the symbol catalog), for the base model's
    baseline and every fine-tuned model alike."""
    return [
        {"role": "system", "content": _ft_system_prompt()},
        {"role": "user", "content": prompt.prompt},
    ]


def finetuned_postprocess(prompt: Prompt, html: str) -> tuple[str, dict[str, Any], list[Failure]]:
    from infographics.harness.symbols import inject_library

    return inject_library(html), {}, []


SETUPS: dict[str, Builder] = {
    "s1_zero_shot": zero_shot,
    "s2_few_shot": few_shot,
    "s2b_few_shot_prevention": few_shot_b,
    "s3_rag_icons": rag_icons,
    "s3b_rag_elements": rag_elements,
    "s6_finetuned": finetuned,
}

# Steps applied to the extracted HTML before rendering, for setups that need one.
Postprocessor = Callable[[Prompt, str], tuple[str, dict[str, Any], list[Failure]]]
POSTPROCESSORS: dict[str, Postprocessor] = {
    "s3_rag_icons": rag_icons_postprocess,
    "s3b_rag_elements": rag_elements_postprocess,
    "s6_finetuned": finetuned_postprocess,
}
