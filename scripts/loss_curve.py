"""Training loss and token accuracy per epoch, from a run's last checkpoint.

    python scripts/loss_curve.py checkpoints/sft/overfit_10 [checkpoints/sft/overfit_48 ...]

Reads trainer_state.json of the highest checkpoint-* (its log_history holds every logged step).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for run in args.runs:
        last = max(run.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]), default=None)
        if last is None:
            print(f"{run}: no checkpoints")
            continue
        log = json.loads((last / "trainer_state.json").read_text())["log_history"]
        by_epoch = defaultdict(list)
        for entry in log:
            if "loss" in entry:
                by_epoch[math.ceil(entry["epoch"] - 1e-9)].append(entry)
        print(f"\n{run.name} ({last.name}, {sum(len(v) for v in by_epoch.values())} logged steps)")
        print(f"{'epoch':>6}{'mean loss':>11}{'min loss':>10}{'token acc':>11}")
        for epoch, entries in sorted(by_epoch.items()):
            losses = [e["loss"] for e in entries]
            accs = [e["mean_token_accuracy"] for e in entries if "mean_token_accuracy" in e]
            acc = f"{sum(accs) / len(accs):>10.1%}" if accs else f"{'-':>10}"
            print(f"{epoch:>6}{sum(losses) / len(losses):>11.3f}{min(losses):>10.3f} {acc}")


if __name__ == "__main__":
    main()
