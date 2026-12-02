"""Training rows for TRL, as plain lists of dicts (turn them into a dataset with
datasets.Dataset.from_list).

    sft_rows("data/training/sft_train.jsonl")   -> [{"messages": [system, user, assistant]}, ...]
    grpo_rows("data/prompts/seed_train.jsonl")  -> ([{"prompt": [system, user], "prompt_id": id}, ...],
                                                    prompts)

GRPO rows carry "prompt_id" because the reward (rewards/reward.py) looks each page's prompt up by
it. Both refuse test-split records.
"""

from __future__ import annotations

import json
from pathlib import Path

from infographics.harness.prompts import Prompt, load_prompts
from infographics.promptgen.sft import ft_system_prompt


def sft_rows(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split") == "test":
            raise ValueError(f"{path}: {record['id']} is a test record")
        rows.append({"messages": record["messages"]})
    return rows


def grpo_rows(path: str | Path) -> tuple[list[dict], list[Prompt]]:
    prompts = load_prompts(path, allow_test=False)
    system = ft_system_prompt()
    rows = [
        {"prompt": [{"role": "system", "content": system}, {"role": "user", "content": p.prompt}],
         "prompt_id": p.id}
        for p in prompts
    ]
    return rows, prompts
