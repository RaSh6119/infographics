"""SFT warm-up data (plan Phase 2): each seed prompt paired with its gold page.

The system prompt is configs/system_prompt_ft.md with the symbol catalog filled in. The answer is
the gold page normalized to the output contract (seeds.normalize_gold_html) with the shared symbol
library taken out (harness.symbols.strip_library): the model learns to place symbols by id, and
the library is injected before rendering.

With a plan (promptgen/plans.py), the assistant message also carries it as reasoning_content, which
Qwen's chat template puts in the think block before the HTML: the model learns to plan, then draw.
"""

from __future__ import annotations

from pathlib import Path

from infographics.harness.symbols import load_catalog, strip_library

from .seeds import gold_html, seed_to_record

FT_SYSTEM_PROMPT = Path(__file__).resolve().parents[3] / "configs" / "system_prompt_ft.md"


def symbol_catalog_text(catalog: list[dict] | None = None) -> str:
    lines = []
    for entry in catalog if catalog is not None else load_catalog():
        if entry["internal"]:
            continue
        if "viewBox" in entry:  # a <symbol> icon: placed with x, y, width, height
            lines.append(f"- {entry['id']}: {entry['description']} (icon, viewBox {entry['viewBox']})")
            continue
        b = entry["bbox"]
        lines.append(f"- {entry['id']}: {entry['description']} "
                     f"(box {b['x']}, {b['y']}, {b['width']}, {b['height']})")
    return "\n".join(lines)


def ft_system_prompt(path: Path = FT_SYSTEM_PROMPT) -> str:
    template = path.read_text(encoding="utf-8").strip()
    if "{symbol_catalog}" not in template:
        raise ValueError(f"{path.name} has no {{symbol_catalog}} placeholder")
    return template.replace("{symbol_catalog}", symbol_catalog_text())


def sft_example(seed: dict, system_prompt: str, directory: Path | None = None, short: bool = False,
                plan: str | None = None) -> dict:
    """short: the prompt leaves out the main message and the pictures, like the worksheet test
    prompts; the answer is the same gold page. plan: the page's layout plan, for the think block."""
    record = seed_to_record(seed, f"seed_{seed['id']}_short", hide=("message", "pictures")) if short \
        else seed_to_record(seed)
    html = gold_html(seed, directory) if directory else gold_html(seed)
    answer = {"role": "assistant", "content": strip_library(html)}
    if plan:
        answer["reasoning_content"] = plan
    return {
        "id": record["id"],
        "split": record["split"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": record["prompt"]},
            answer,
        ],
    }
