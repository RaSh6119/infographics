"""Plot the six SFT pilots from saved trainer states. Run: python scripts/plot_scaling.py"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")  # The lab server has no display.
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
COLORS = {1: "#6B7280", 5: "#0072B2", 10: "#D55E00", 20: "#008362", 25: "#923B86", 32: "#A46B00"}


def read_run(root, size):
    folder = root / f"scaling_{size}"
    states = {int(p.parent.name.split("-")[-1]): p
              for p in folder.glob("checkpoint-*/trainer_state.json")
              if p.parent.name.split("-")[-1].isdigit()}
    for step in sorted(states, reverse=True):
        try:
            state = json.loads(states[step].read_text(encoding="utf-8"))
            break
        except (OSError, json.JSONDecodeError):
            print(f"Skipping unreadable {states[step]}")
            del states[step]
    else:
        print(f"{folder.name}: no readable checkpoint yet")
        return []

    epochs = defaultdict(dict)
    accuracy = defaultdict(list)
    for entry in state["log_history"]:
        if "epoch" not in entry:
            continue
        epoch = math.ceil(entry["epoch"] - 1e-9)
        if "loss" in entry and "mean_token_accuracy" in entry:
            accuracy[epoch].append(entry["mean_token_accuracy"])
        for key in ("eval_train_loss", "eval_val_loss"):
            if key in entry:
                epochs[epoch][key] = entry[key]
                epochs[epoch]["step"] = entry["step"]

    rows = []
    for epoch, values in sorted(epochs.items()):
        if not {"eval_train_loss", "eval_val_loss"} <= values.keys():
            continue
        train, val = values["eval_train_loss"], values["eval_val_loss"]
        rows.append(dict(size=size, epoch=epoch, step=values["step"], train_loss=train,
                         val_loss=val, gap=val - train, saved=values["step"] in states,
                         token_accuracy_pct=100 * mean(accuracy[epoch]) if accuracy[epoch] else None))
    if not rows:
        print(f"{folder.name}: no paired training and validation losses")
        return []
    complete = rows[-1]["step"] >= state["max_steps"]
    for row in rows:
        row["status"] = "complete" if complete else "partial"
    print(f"{folder.name}: {rows[-1]['status']} through epoch {rows[-1]['epoch']} (step {step})")
    return rows


def summarize(run):
    best = run.loc[run.val_loss.idxmin()]
    last = run.iloc[-1]
    saved = run[run.saved]
    available = saved.loc[saved.val_loss.idxmin()] if not saved.empty else None
    return dict(size=last["size"], status=last.status, epochs=last.epoch, steps=last.step,
                best_epoch=best.epoch, best_step=best.step, min_val_loss=best.val_loss,
                best_step_saved=best.saved,
                best_saved_step=available.step if available is not None else None,
                best_saved_val_loss=available.val_loss if available is not None else None,
                last_train_loss=last.train_loss, last_val_loss=last.val_loss,
                last_gap=last.gap, last_token_accuracy_pct=last.token_accuracy_pct)


def plot(data, summary, output):
    charts = [
        ("epoch", "train_loss", "Training loss", "Loss in evaluation mode"),
        ("epoch", "val_loss", "Validation loss", "Loss on four held-out pages"),
        ("epoch", "token_accuracy_pct", "Training token accuracy", "Mean step accuracy"),
        ("epoch", "gap", "Generalization gap", "Validation loss − training loss"),
        ("size", "min_val_loss", "Lowest observed validation loss", "Validation loss"),
        ("step", "val_loss", "Validation loss by optimizer step", "Validation loss"),
    ]
    for x, y, title, ylabel in charts:
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        ax.set_title(title, loc="left", weight="bold", pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8F0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel({"epoch": "Epoch", "step": "Optimizer step", "size": "Training examples"}[x])
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if x == "size":
            done = summary[summary.status == "complete"]
            ax.plot(done["size"], done[y], color="#9CA3AF", zorder=1)
            ax.set_xticks(list(COLORS))
            ax.margins(x=0.09, y=0.2)
        for size, run in (summary if x == "size" else data).groupby("size"):
            partial = run.status.iloc[0] == "partial"
            label = f"SFT-{size}" + (" (partial)" if partial else "")
            ax.plot(run[x], run[y], "--" if partial else "-", color=COLORS[size],
                    markerfacecolor="white" if partial else COLORS[size],
                    marker="o", markersize=6 if x == "size" else 3, label=label)
            if x == "size":
                value = run[y].iloc[0]
                ax.annotate(f"{value:.4f}", (size, value), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=9)
        if y == "token_accuracy_pct":
            ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(output / f"{y}_vs_{x}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "checkpoints/sft")
    parser.add_argument("--out", type=Path, default=ROOT / "results/scaling")
    args = parser.parse_args()
    data = pd.DataFrame(row for size in COLORS for row in read_run(args.root, size))
    if data.empty:
        raise SystemExit("No paired losses found. Check --root and trainer_state.json files.")
    summary = pd.DataFrame([summarize(run) for _, run in data.groupby("size")])
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "epochs.csv", index=False, float_format="%.8f")
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.8f")
    plot(data, summary, args.out)
    print(f"Saved six plots and two CSVs in {args.out}")


if __name__ == "__main__":
    main()
