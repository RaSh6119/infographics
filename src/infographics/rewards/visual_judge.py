"""Visual quality and appropriateness from a VLM judge (plan Phase 1, reward step 3).

Pairwise (default): within one GRPO group, every pair of rendered pages is compared, in both
orders to cancel position bias, and each page scores its share of points (win 1, tie 0.5). This is
"rank, don't score" (UI2Code^N): relative judgements from a small judge are more reliable than
absolute ones. A group of G pages costs G(G-1) judge calls with both orders.

Absolute (Ablation 3): each page gets a 1-10 score, mapped to 0-1.

The judge is any Backend (src/infographics/backends/), so the local training judge (a vLLM server
on GPU 1) and the frontier evaluation judge share this code with different model configs. A reply
that can't be parsed counts as a tie, or as no score in absolute mode, and is counted in stats.
"""

from __future__ import annotations

import itertools
import re
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from infographics.backends.base import Backend, Message
from infographics.harness.prompts import Prompt

RUBRIC = """You judge patient-facing HIV prevention infographics for a clinic. Judge only what you
see in the images. A separate check already verifies the exact wording, so do not judge spelling.

Prefer the infographic that better meets these criteria, in this order:
1. Clarity: one idea, easy to read at a glance, nothing cut off, covered or overlapping, generous
   empty space, a clear reading order that fits the request (steps, timeline, comparison, list).
2. Meaningful symbols: pictograms clearly depict what their labels say; no generic shapes that
   depict nothing, no decoration that competes with the content.
3. House style: plain white background; bold navy title at top left with a sky-blue underline;
   flat pictograms with solid fills (no gradients, 3D or photos); faceless grey people with round
   heads; red for warnings and "no" signs, blue for arrows and timelines, slate blue for pills,
   green for positive outcomes; everything else grey or navy.
4. Appropriateness: respectful and non-stigmatizing; no imagery or wording that targets or
   stereotypes any race, ethnicity, nationality, religion, gender or sexual orientation; follows
   the design notes in the request."""

PAIRWISE_INSTRUCTIONS = """Compare infographic A and infographic B for the request above.
Reply with JSON only: {"reason": "<one sentence>", "better": "A" | "B" | "tie"}"""

ABSOLUTE_INSTRUCTIONS = """Rate this infographic for the request above, from 1 (unusable) to 10
(ready to hand to patients). Reply with JSON only: {"reason": "<one sentence>", "score": <1-10>}"""

_BETTER = re.compile(r'"better"\s*:\s*"(A|B|tie)"', re.IGNORECASE)
_SCORE = re.compile(r'"score"\s*:\s*"?(\d+(?:\.\d+)?)')


def describe_request(prompt: Prompt) -> str:
    lines = ["The request the infographic was made for:", prompt.prompt]
    if prompt.audience and prompt.audience not in prompt.prompt:
        lines.append(f"Audience: {prompt.audience}")
    if prompt.cultural_notes and not all(n in prompt.prompt for n in prompt.cultural_notes):
        lines.append("Design notes: " + " ".join(prompt.cultural_notes))
    return "\n".join(lines)


def pairwise_messages(prompt: Prompt, png_a: str, png_b: str) -> list[Message]:
    return [
        {"role": "system", "content": RUBRIC},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": describe_request(prompt)},
                {"type": "text", "text": "Infographic A:"},
                {"type": "image", "path": png_a},
                {"type": "text", "text": "Infographic B:"},
                {"type": "image", "path": png_b},
                {"type": "text", "text": PAIRWISE_INSTRUCTIONS},
            ],
        },
    ]


def absolute_messages(prompt: Prompt, png: str) -> list[Message]:
    return [
        {"role": "system", "content": RUBRIC},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": describe_request(prompt)},
                {"type": "image", "path": png},
                {"type": "text", "text": ABSOLUTE_INSTRUCTIONS},
            ],
        },
    ]


def parse_better(reply: str) -> str | None:
    match = _BETTER.search(reply)
    if not match:
        return None
    value = match.group(1)
    return "tie" if value.lower() == "tie" else value.upper()


def parse_score(reply: str) -> float | None:
    match = _SCORE.search(reply)
    if not match:
        return None
    value = float(match.group(1))
    return (value - 1) / 9 if 1 <= value <= 10 else None


@dataclass
class JudgeStats:
    calls: int = 0
    unparsed: int = 0
    errors: int = 0
    pairs: int = 0
    consistent_pairs: int = 0  # both orders named the same page (or both tie)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class VisualJudge:
    backend: Backend
    mode: str = "pairwise"
    both_orders: bool = True
    temperature: float | None = 0.0
    max_workers: int = 32
    lone_page_score: float = 0.5
    stats: JudgeStats = field(default_factory=JudgeStats)

    def __post_init__(self) -> None:
        if self.mode not in ("pairwise", "absolute"):
            raise ValueError(f"unknown judge mode {self.mode!r}")
        self._lock = threading.Lock()  # _ask runs on many threads at once

    def _ask(self, messages: list[Message]) -> str | None:
        try:
            reply = self.backend.generate(messages, self.temperature, seed=0).text
        except Exception:  # noqa: BLE001 - a failed call scores as a tie, and is counted
            reply = None
        with self._lock:
            self.stats.calls += 1
            self.stats.errors += reply is None
        return reply

    def score_group(self, prompt: Prompt, pngs: Sequence[str | None]) -> list[float | None]:
        """Visual scores for one group of pages made from the same prompt. A page whose path is
        None (it failed to render) gets None; the render gate already scores it 0."""
        if self.mode == "absolute":
            return self._absolute(prompt, pngs)
        return self._pairwise(prompt, pngs)

    def _absolute(self, prompt: Prompt, pngs: Sequence[str | None]) -> list[float | None]:
        rendered = [i for i, png in enumerate(pngs) if png]
        with ThreadPoolExecutor(self.max_workers) as pool:
            replies = list(pool.map(lambda i: self._ask(absolute_messages(prompt, pngs[i])), rendered))
        scores: list[float | None] = [None] * len(pngs)
        for i, reply in zip(rendered, replies):
            score = parse_score(reply) if reply is not None else None
            if reply is not None and score is None:
                self.stats.unparsed += 1
            scores[i] = score
        return scores

    def _pairwise(self, prompt: Prompt, pngs: Sequence[str | None]) -> list[float | None]:
        rendered = [i for i, png in enumerate(pngs) if png]
        scores: list[float | None] = [None] * len(pngs)
        if len(rendered) == 1:
            scores[rendered[0]] = self.lone_page_score
            return scores
        if not rendered:
            return scores

        pairs = list(itertools.combinations(rendered, 2))
        orders = [(i, j) for i, j in pairs] + ([(j, i) for i, j in pairs] if self.both_orders else [])
        with ThreadPoolExecutor(self.max_workers) as pool:
            replies = list(
                pool.map(lambda o: self._ask(pairwise_messages(prompt, pngs[o[0]], pngs[o[1]])), orders)
            )

        verdicts: dict[tuple[int, int], str] = {}  # (first, second) -> winner index as "i", "j" or "tie"
        points = {i: 0.0 for i in rendered}
        games = {i: 0 for i in rendered}
        for (first, second), reply in zip(orders, replies):
            better = parse_better(reply) if reply is not None else None
            if reply is not None and better is None:
                self.stats.unparsed += 1
            winner = {"A": first, "B": second}.get(better or "tie")
            verdicts[(first, second)] = "tie" if winner is None else str(winner)
            for page in (first, second):
                games[page] += 1
                points[page] += 0.5 if winner is None else float(winner == page)

        if self.both_orders:
            for i, j in pairs:
                self.stats.pairs += 1
                self.stats.consistent_pairs += verdicts[(i, j)] == verdicts[(j, i)]
        for i in rendered:
            scores[i] = points[i] / games[i]
        return scores


def judge_from_config(judge_config: dict) -> VisualJudge:
    from infographics.backends.factory import load_model_config, make_backend

    backend = make_backend(load_model_config(judge_config["model"]))
    return VisualJudge(
        backend=backend,
        mode=judge_config.get("mode", "pairwise"),
        both_orders=judge_config.get("both_orders", True),
        temperature=judge_config.get("temperature", 0.0),
        max_workers=judge_config.get("max_workers", 32),
        lone_page_score=judge_config.get("lone_page_score", 0.5),
    )


__all__ = ["VisualJudge", "JudgeStats", "judge_from_config", "parse_better", "parse_score"]
