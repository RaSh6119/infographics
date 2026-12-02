"""The full Phase 1 reward: render gate -> checklist score -> visual rank.

    reward = gate * supported * (w_checklist * checklist + w_visual * visual) / (w_checklist + w_visual)

supported (0-1) drops for text the prompt didn't give (rewards/checklist.py).
gate is 1 when the reply holds HTML that renders without failures (src/infographics/harness/
renderer.py) and draws no text the checklist can't read (FORBIDDEN), else 0. Rendering and the checklist run in worker processes, each with its own
browser, because one GRPO step renders batch x group pages (16 x 5 = 80 in WebCatalyst's setup).
The judge then ranks the rendered pages within each prompt's group.

Two ways in:
    RewardScorer.score(prompts, replies)   for Method A's filtering and for evaluation
    InfographicReward(...)                 a TRL GRPOTrainer reward function

TRL passes dataset columns to reward functions as keyword lists, so the training dataset needs a
"prompt_id" column naming each row's prompt.
"""

from __future__ import annotations

import atexit
import json
import multiprocessing
import re
import shutil
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from infographics.harness.extract import extract_html
from infographics.harness.prompts import Prompt
from infographics.harness.renderer import Renderer
from infographics.harness.symbols import inject_library

from .checklist import score_checklist
from .page_text import analyze_page
from .visual_judge import LONE_PAGE_SCORE, VisualJudge, judge_from_config

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "rewards" / "default.yaml"


def load_reward_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("w_checklist", "w_visual", "checklist"):
        if key not in config:
            raise ValueError(f"{path}: missing {key!r}")
    if config["w_checklist"] < 0 or config["w_visual"] < 0 or config["w_checklist"] + config["w_visual"] == 0:
        raise ValueError(f"{path}: weights must be non-negative and not both 0")
    return config


@dataclass
class PageScore:
    prompt_id: str
    gate: int
    failures: list[str] = field(default_factory=list)
    png: str | None = None
    checklist: float | None = None
    checklist_components: dict[str, float | None] = field(default_factory=dict)
    checklist_details: dict[str, Any] = field(default_factory=dict)
    visual: float | None = None
    reward: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


MAX_JUDGE_FAILURES = 0.1  # share of a step's judge calls; above it, training stops

# Ways to draw text that the checklist can't read. The system prompt forbids them.
FORBIDDEN = {
    "script": re.compile(r"<script\b|<[^>]*\son\w+\s*=", re.I),
    "canvas": re.compile(r"<canvas\b", re.I),
    "embedded": re.compile(r"<(iframe|object|embed|input)\b", re.I),
    "list_marker": re.compile(r"""list-style(-type)?\s*:[^;}"'<>]*(?<=[\s:])["'][^"']*\w""", re.I),
    "data_image": re.compile(r"data:image/", re.I),
    # Not content: "" (used to draw shapes) or a lone symbol, but "\u2260" reverses a claim.
    "css_text": re.compile(r"""(?<![-\w])content\s*:[^;}"'<>]*(["'][^"']*[\w\u2260][^"']*["']|attr\(|var\()""", re.I),
}


# ---------- worker side: one browser per process ----------

_renderer: Renderer | None = None


def _start_worker(timeout_s: float) -> None:
    global _renderer
    _renderer = Renderer(timeout_s=timeout_s).__enter__()
    atexit.register(_renderer.__exit__, None, None, None)


def score_one(prompt: Prompt, reply: str, png: str, checklist_config: dict) -> PageScore:
    """Render one reply and score it with the gate and the checklist. Runs in a worker."""
    renderer = _renderer if _renderer is not None else _local_renderer()
    html = extract_html(reply)
    if html is None:
        return PageScore(prompt.id, gate=0, failures=["no_html"])
    forbidden = [name for name, pattern in FORBIDDEN.items() if pattern.search(html)]
    if forbidden:
        return PageScore(prompt.id, gate=0, failures=forbidden)

    # Fine-tuned pages place the gold pages' shared symbols by id (<use href="#hero">); add their
    # definitions. Pages that use none are unchanged.
    render = renderer.render(inject_library(html), png, inspect=True)
    if render.failures:
        return PageScore(prompt.id, gate=0, failures=[f.kind for f in render.failures], png=render.png_path)

    page = analyze_page(render.inspection, render.png_path)
    result = score_checklist(prompt, html, page, render.png_path, checklist_config)
    for extra in (render.inspection["notext_png"], render.inspection["textonly_png"]):
        Path(extra).unlink(missing_ok=True)
    return PageScore(
        prompt.id,
        gate=1,
        png=render.png_path,
        checklist=result.score,
        checklist_components=result.components,
        checklist_details=result.details,
    )


_local: Renderer | None = None


def _local_renderer() -> Renderer:
    """For workers=0 (tests, debugging): one browser in this process."""
    global _local
    if _local is None:
        _local = Renderer().__enter__()
        atexit.register(_local.__exit__, None, None, None)
    return _local


def _score_task(args: tuple) -> PageScore:
    # A bug in scoring must not stop training silently or loudly: the page scores 0 and the
    # error is logged with it in rewards.jsonl, where it shows up in review.
    try:
        return score_one(*args)
    except Exception:  # noqa: BLE001
        return PageScore(args[0].id, gate=0, failures=["scoring_error: " + traceback.format_exc(limit=3)])


# ---------- coordinator side ----------


class RewardScorer:
    def __init__(
        self,
        config: dict[str, Any],
        out_dir: str | Path,
        judge: VisualJudge | None = None,
        workers: int = 8,
        render_timeout_s: float = 30.0,
    ):
        self.config = config
        self.out_dir = Path(out_dir)
        self.judge = judge if config["w_visual"] > 0 else None
        if config["w_visual"] > 0 and judge is None:
            raise ValueError("w_visual > 0 needs a judge (or set w_visual: 0 for checklist only)")
        self.workers = workers
        self._pool = (
            # spawn, not fork: the trainer process holds CUDA state that must not be forked
            ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_worker,
                initargs=(render_timeout_s,),
            )
            if workers > 0 else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()

    def __enter__(self) -> "RewardScorer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def score(self, prompts: list[Prompt], replies: list[str], batch_dir: str | Path) -> list[PageScore]:
        """Score replies[i], made from prompts[i]. Pages from the same prompt id form one group."""
        if len(prompts) != len(replies):
            raise ValueError("prompts and replies differ in length")
        batch_dir = Path(batch_dir)
        tasks = [
            (prompt, reply, str(batch_dir / f"{n:04d}_{prompt.id}.png"), self.config["checklist"])
            for n, (prompt, reply) in enumerate(zip(prompts, replies))
        ]
        if self._pool is None:
            results = [_score_task(task) for task in tasks]
        else:
            results = list(self._pool.map(_score_task, tasks))

        if self.judge is not None:
            groups: dict[str, list[int]] = defaultdict(list)
            for n, prompt in enumerate(prompts):
                groups[prompt.id].append(n)
            for prompt_id, members in groups.items():
                pngs = [results[n].png if results[n].gate else None for n in members]
                visual = self.judge.score_group(prompts[members[0]], pngs)
                for n, score in zip(members, visual):
                    results[n].visual = score

        w_c, w_v = self.config["w_checklist"], self.config["w_visual"]
        for result in results:
            if not result.gate:
                result.reward = 0.0
                continue
            visual = result.visual if result.visual is not None else LONE_PAGE_SCORE
            visual_part = w_v * visual if self.judge is not None else 0.0
            weight = w_c + (w_v if self.judge is not None else 0.0)
            supported = result.checklist_components["supported"]
            result.reward = round(supported * (w_c * result.checklist + visual_part) / weight, 6)
        return results


def reply_text(completion: Any) -> str:
    """TRL completions are strings, or lists of chat messages for conversational datasets."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return completion[-1].get("content") or ""
    raise TypeError(f"unexpected completion type {type(completion).__name__}")


class InfographicReward:
    """A TRL reward function. Pass an instance in GRPOTrainer(reward_funcs=[...]).

    Each call is one training step's batch. Page images are kept for every `keep_every`-th call, so
    samples can be read during training (the plan's check for reward hacking); the others are
    deleted once scored. Every page's scores go to <out_dir>/rewards.jsonl.
    """

    __name__ = "infographic_reward"  # TRL logs reward functions by __name__

    def __init__(
        self,
        prompts_by_id: dict[str, Prompt],
        config: dict[str, Any],
        out_dir: str | Path,
        judge: VisualJudge | None = None,
        workers: int = 8,
        keep_every: int = 10,
    ):
        if any(p.split == "test" for p in prompts_by_id.values()):
            raise ValueError("training rewards must not be given held-out test prompts")
        self.prompts_by_id = prompts_by_id
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.scorer = RewardScorer(config, self.out_dir, judge=judge, workers=workers)
        self.keep_every = keep_every
        self.calls = 0

    def _judge_failures(self) -> tuple[int, int]:
        stats = self.scorer.judge.stats if self.scorer.judge else None
        return (stats.errors + stats.unparsed, stats.calls) if stats else (0, 0)

    def __call__(self, prompts, completions, prompt_id: list[str], **kwargs) -> list[float]:
        batch_prompts = [self.prompts_by_id[i] for i in prompt_id]
        replies = [reply_text(c) for c in completions]
        batch_dir = self.out_dir / f"call_{self.calls:05d}"
        failed_before, calls_before = self._judge_failures()
        results = self.scorer.score(batch_prompts, replies, batch_dir)
        failed, calls = (after - before for after, before in
                         zip(self._judge_failures(), (failed_before, calls_before)))
        if failed > MAX_JUDGE_FAILURES * calls:  # failed calls score as ties: don't train on them
            raise RuntimeError(f"{failed} of {calls} judge calls failed or couldn't be parsed")

        with open(self.out_dir / "rewards.jsonl", "a", encoding="utf-8") as log:
            for n, result in enumerate(results):
                log.write(json.dumps({"call": self.calls, "index": n, **result.to_dict()}) + "\n")
        keep = self.keep_every > 0 and self.calls % self.keep_every == 0
        if keep:
            for n, (result, reply) in enumerate(zip(results, replies)):
                (batch_dir / f"{n:04d}_{result.prompt_id}.reply.txt").write_text(reply, encoding="utf-8")
        else:
            shutil.rmtree(batch_dir, ignore_errors=True)
        self.calls += 1
        return [result.reward for result in results]

    def close(self) -> None:
        self.scorer.close()


def build_reward(
    prompts: list[Prompt],
    out_dir: str | Path,
    config_path: str | Path = DEFAULT_CONFIG,
    workers: int = 8,
    keep_every: int = 10,
) -> InfographicReward:
    config = load_reward_config(config_path)
    judge = judge_from_config(config["judge"]) if config["w_visual"] > 0 else None
    return InfographicReward(
        {p.id: p for p in prompts}, config, out_dir, judge=judge, workers=workers, keep_every=keep_every
    )
