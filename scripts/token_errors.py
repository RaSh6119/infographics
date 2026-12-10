"""Where the model's errors sit in a gold page, by kind of token (Part 3, hypothesis H1).

    CUDA_VISIBLE_DEVICES=0 python scripts/token_errors.py --run h1 \
        --models base v2e5=checkpoints/sft/sft_lora_v2/checkpoint-40 \
                 o48=checkpoints/sft/overfit_48/checkpoint-120:data/training/overfit_48.jsonl \
                 o10=checkpoints/sft/overfit_10/checkpoint-300:data/training/overfit_10.jsonl \
        --pages val=data/training/sft_val.jsonl train=data/training/overfit_48.jsonl --approved

H1: the model gets markup and label text right and its errors concentrate in the numbers that place
and size things. Each model reads each gold page as training does (teacher forcing: every token is
predicted from the correct page so far; no generation). For every answer token we keep its loss and
whether the model's top guess was right, and label the token by what it is in the HTML:

    coordinate    a number in x, y, width, height, cx, cy, r, rx, ry, x1..y2, dx, dy, d, points,
                  transform or viewBox
    other number  any other number in markup or CSS (font-size, textLength, stroke-width, opacity...)
    markup        tag and attribute names, quotes, brackets, whitespace, non-number attribute values
    label text    words between tags (they come from the prompt)
    css           the rest of <style> blocks
    end           tokens outside the HTML (think tags, end of turn)

Two extra splits for coordinates: the digit's place value (Qwen writes one digit per token, so a
wrong hundreds digit moves a shape 100 units, a wrong units digit 1; when the guess is a digit too,
the displacement is |guess - gold| x place value) and nesting depth (enclosing <g transform> groups
and inner <svg>s: a first look at H2). Numbers are also totalled per attribute, to see whether
values that follow from others (textLength from the words and font size) are the hard ones.

Models: "base" = the untrained model; "name=adapter" a LoRA checkpoint; "name=adapter:train.jsonl"
also names its training set, so its pages are reported as seen or unseen. Pages: "set=file.jsonl"
in the SFT format (system, user, assistant); --approved keeps the approved pages' full prompts (no
_short copies, no layout variants); --ids keeps the ones listed.

The model is built by train_sft.build_trainer, so the tokens are exactly the ones training uses.
Output: runs/token_errors/<run>/pages.jsonl (per token, per page and model), summary.txt (printed).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

COORD_ATTRS = {"x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2",
               "dx", "dy", "d", "points", "transform", "viewbox"}
CLASSES = ["coordinate", "other number", "markup", "label text", "css", "end"]
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
# Digits that are not numbers: colour codes (#1a2b3c) and names with two or more letters (grad1, h2o);
# single-letter path commands (M398, L40) stay numbers.
NOT_NUMBER = re.compile(r"#[0-9A-Fa-f]{3,8}\b|[A-Za-z_]{2,}[\w-]*")
TEXT_ATTRS = {"id", "class", "href", "xlink:href", "fill", "stroke", "stop-color", "color", "font-family",
              "lang", "name", "content", "charset", "http-equiv", "clip-path", "mask", "filter", "marker-end",
              "marker-start", "font-weight", "src", "alt", "title", "role", "aria-label", "xmlns", "xmlns:xlink",
              "version", "preserveaspectratio"}
TAG = re.compile(r"<!--.*?-->|<[^>]*>", re.S)
ATTR = re.compile(r"""([\w:-]+)\s*=\s*("([^"]*)"|'([^']*)')""")


# ---- labelling the characters of a page (no torch needed) ----

def char_labels(html: str) -> list[tuple]:
    """For every character of html: (class, attribute or None, nesting depth, digit place value or
    None)."""
    labels: list[tuple] = [("markup", None, 0, None)] * len(html)
    stack: list[bool] = []  # open <g>/<svg>: True if it sets a new frame
    svg_seen, in_style, pos = False, False, 0

    def mark_numbers(start: int, text: str, cls: str, attr: str | None, depth: int) -> None:
        masked = [(w.start(), w.end()) for w in NOT_NUMBER.finditer(text)]
        for m in NUMBER.finditer(text):
            if any(a <= m.start() < b for a, b in masked):
                continue
            whole, _, frac = m.group(0).partition(".")
            for i, _ in enumerate(whole):
                labels[start + m.start() + i] = (cls, attr, depth, 10.0 ** (len(whole) - 1 - i))
            for j, _ in enumerate(frac):
                labels[start + m.start() + len(whole) + 1 + j] = (cls, attr, depth, 10.0 ** -(j + 1))

    def mark_text(start: int, end: int, depth: int) -> None:
        text = html[start:end]
        if in_style:
            for k in range(start, end):
                labels[k] = ("css", None, depth, None)
            mark_numbers(start, text, "other number", "css", depth)
            return
        for k, ch in enumerate(text):
            if not ch.isspace():
                labels[start + k] = ("label text", None, depth, None)

    for m in TAG.finditer(html):
        depth = sum(stack)
        mark_text(pos, m.start(), depth)
        pos = m.end()
        tag = m.group(0)
        if tag.startswith("<!--"):
            continue
        name_match = re.match(r"<\s*(/?)\s*([\w:-]+)", tag)
        if not name_match:
            continue
        closing, name = name_match.group(1) == "/", name_match.group(2).lower()
        for a in ATTR.finditer(tag):
            attr = a.group(1).lower()
            if attr in TEXT_ATTRS:
                continue
            value_start = m.start() + a.start(2) + 1
            value = a.group(3) if a.group(3) is not None else a.group(4)
            cls = "coordinate" if attr in COORD_ATTRS else "other number"
            mark_numbers(value_start, value, cls, attr, depth)
        self_closing = tag.rstrip(">").rstrip().endswith("/")
        if name == "style":
            in_style = not closing and not self_closing
        if name in ("g", "svg"):
            if closing:
                if stack:
                    stack.pop()
            elif not self_closing:
                frame = (name == "g" and re.search(r"\btransform\s*=", tag) is not None) or (name == "svg" and svg_seen)
                stack.append(frame)
                svg_seen = svg_seen or name == "svg"
    mark_text(pos, len(html), sum(stack))
    return labels


def token_spans(tokenizer, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """The decoded text of ids and each token's (start, end) in it. A character split over several
    tokens (UTF-8 bytes) goes to the first of them; the others get an empty span."""
    spans, text, group = [], "", []
    for token_id in ids:
        group.append(token_id)
        piece = tokenizer.decode(group)
        if "�" in piece and len(group) < 4:
            continue  # an incomplete character: wait for its other bytes
        spans.append((len(text), len(text) + len(piece)))
        spans.extend((len(text) + len(piece),) * 2 for _ in group[1:])
        text += piece
        group = []
    if group:
        piece = tokenizer.decode(group)
        spans.append((len(text), len(text) + len(piece)))
        spans.extend((len(text) + len(piece),) * 2 for _ in group[1:])
        text += piece
    return text, spans


def token_labels(text: str, spans: list[tuple[int, int]], html: str) -> list[tuple]:
    """(class, attribute, depth, place value) for each token, from the characters it covers."""
    start = text.find(html)
    if start < 0:
        raise ValueError("the answer HTML is not in the trained tokens")
    chars = char_labels(html)
    out = []
    for a, b in spans:
        a, b = max(a, start) - start, min(b, start + len(html)) - start
        if b <= a:
            out.append(("end", None, 0, None))
            continue
        covered = chars[a:b]
        numbers = [c for c in covered if c[3] is not None]
        if numbers:
            best = next((c for c in numbers if c[0] == "coordinate"), numbers[0])
            out.append(best)
        else:
            classes = [c[0] for c in covered]
            cls = max(set(classes), key=classes.count)
            out.append((cls, next((c[1] for c in covered if c[0] == cls), None), covered[0][2], None))
    return out


# ---- reading the pages with each model (GPU) ----

def load_pages(specs: list[str], approved: bool, ids: set[str] | None) -> list[tuple[str, dict]]:
    pages = []
    for spec in specs:
        name, _, path = spec.partition("=")
        for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") == "test":
                sys.exit(f"{path}: {record['id']} is a test record")
            pid = record["id"]
            if approved and (pid.endswith("_short") or not pid[-1].isdigit()):
                continue
            if ids and pid not in ids:
                continue
            record["messages"][2].pop("reasoning_content", None)  # HTML-only answers
            pages.append((name, record))
    return pages


def score_page(model, collator, example: dict, device) -> tuple[list[int], list[float], list[bool], list[int]]:
    """Trained token ids, their losses, whether the top guess was right, and the guesses."""
    import torch

    batch = collator([example])
    ids = batch["input_ids"][0].to(device)
    labels = batch["labels"][0]
    positions = (labels != -100).nonzero().flatten().tolist()
    with torch.no_grad():
        logits = model(input_ids=ids[None], attention_mask=torch.ones_like(ids)[None], use_cache=False).logits[0]
    losses, guesses = [], []
    for k in range(0, len(positions), 1024):  # in chunks: the full float32 softmax does not fit
        chunk = torch.tensor(positions[k:k + 1024], device=device)
        logp = torch.log_softmax(logits[chunk - 1].float(), dim=-1)
        losses += (-logp.gather(1, ids[chunk][:, None])[:, 0]).tolist()
        guesses += logp.argmax(-1).tolist()
    trained = ids[positions].tolist()
    del logits
    return trained, losses, [g == t for g, t in zip(guesses, trained)], guesses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True, help="output folder name under runs/token_errors/")
    parser.add_argument("--models", nargs="+", required=True, help="base | name=adapter[:train.jsonl]")
    parser.add_argument("--pages", nargs="+", required=True, help="set=file.jsonl (SFT format)")
    parser.add_argument("--approved", action="store_true", help="approved pages' full prompts only")
    parser.add_argument("--ids", help="comma-separated page ids to keep")
    parser.add_argument("--model-config", default="configs/models/qwen3_5_9b.yaml")
    parser.add_argument("--max-length", type=int, default=13312)
    args = parser.parse_args()

    from datasets import Dataset
    from train_sft import build_trainer

    pages = load_pages(args.pages, args.approved, set(args.ids.split(",")) if args.ids else None)
    if not pages:
        sys.exit("no pages")
    out_dir = ROOT / "runs" / "token_errors" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    # The trainer gives the model, tokenizer and collator exactly as training uses them. Its own
    # (fresh, zero) LoRA adapter is never used: "base" runs with adapters disabled.
    pages_file = out_dir / "pages_input.jsonl"
    pages_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in pages), encoding="utf-8")
    config = {"model": args.model_config, "train": str(pages_file.relative_to(ROOT)),
              "lora": {"r": 16, "alpha": 32, "dropout": 0.0}, "learning_rate": 0.0, "epochs": 1,
              "batch_size": 1, "grad_accum": 1, "max_length": args.max_length}
    trainer, _ = build_trainer(config, out_dir / "trainer")
    model = trainer.model
    model.eval()
    device = next(model.parameters()).device
    if device.type != "cuda":
        import torch
        device = torch.device("cuda")
        model.to(device)
    tokenizer = getattr(trainer.processing_class, "tokenizer", trainer.processing_class)
    dataset: Dataset = trainer.train_dataset
    for example in dataset:
        if len(example["input_ids"]) >= args.max_length:
            sys.exit(f"an example has {len(example['input_ids'])} tokens; raise --max-length")

    results = []
    for spec in args.models:
        name, _, rest = spec.partition("=")
        adapter, _, train_file = rest.partition(":")
        seen = set()
        if train_file:
            seen = {json.loads(line)["id"] for line in (ROOT / train_file).read_text(encoding="utf-8").splitlines()
                    if line.strip()}
        if name == "base":
            context = model.disable_adapter()
        else:
            model.load_adapter(str(ROOT / adapter), adapter_name=name)
            model.set_adapter(name)
            context = None
        if context is not None:
            context.__enter__()
        try:
            for (page_set, record), example in zip(pages, dataset):
                ids, losses, correct, guesses = score_page(model, trainer.data_collator, example, device)
                text, spans = token_spans(tokenizer, ids)
                labels = token_labels(text, spans, record["messages"][2]["content"].strip())
                pieces = [tokenizer.decode([g]) for g in guesses]
                gold = [text[a:b] for a, b in spans]
                results.append({"model": name, "set": page_set, "page": record["id"], "seen": record["id"] in seen,
                                "cls": [lab[0] for lab in labels], "attr": [lab[1] for lab in labels],
                                "depth": [lab[2] for lab in labels], "place": [lab[3] for lab in labels],
                                "loss": [round(v, 4) for v in losses], "correct": correct, "gold": gold,
                                "guess": pieces})
                print(f"{name:8} {page_set:6} {record['id']:10} {len(ids):6} tokens  "
                      f"mean loss {statistics.mean(losses):.3f}  right {sum(correct) / len(correct):.1%}", flush=True)
        finally:
            if context is not None:
                context.__exit__(None, None, None)

    with (out_dir / "pages.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = summarize(results)
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)


# ---- the summary (also runs on a saved pages.jsonl: --summarize) ----

def displacement(gold: str, guess: str, place: float | None) -> float | None:
    if place is None or not (gold.isdigit() and guess.isdigit() and len(gold) == len(guess) == 1):
        return None
    return abs(int(guess) - int(gold)) * place


def summarize(results: list[dict]) -> str:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        groups[(r["model"], r["set"] + (" seen" if r["seen"] else ""))].append(r)
    lines = []
    for (model, page_set), rows in groups.items():
        tokens = [(c, a, d, p, loss, ok, g, q) for r in rows
                  for c, a, d, p, loss, ok, g, q in zip(r["cls"], r["attr"], r["depth"], r["place"], r["loss"],
                                                        r["correct"], r["gold"], r["guess"])]
        total_loss = sum(t[4] for t in tokens) or 1.0
        lines.append(f"\n=== {model} on {page_set}: {len(rows)} pages, {len(tokens)} tokens, "
                     f"mean loss {total_loss / len(tokens):.3f}, top guess right {sum(t[5] for t in tokens) / len(tokens):.1%}")
        lines.append(f"{'kind':14}{'tokens':>8}{'% tokens':>10}{'% loss':>9}{'% wrong':>9}{'mean loss':>11}")
        for cls in CLASSES:
            sel = [t for t in tokens if t[0] == cls]
            if sel:
                lines.append(f"{cls:14}{len(sel):>8}{100 * len(sel) / len(tokens):>9.1f}%"
                             f"{100 * sum(t[4] for t in sel) / total_loss:>8.1f}%"
                             f"{100 * sum(not t[5] for t in sel) / len(sel):>8.1f}%{sum(t[4] for t in sel) / len(sel):>11.3f}")

        coords = [t for t in tokens if t[0] == "coordinate"]
        if coords:
            lines.append("coordinate digits by place value: wrong, and how far the guess moves the shape")
            lines.append(f"{'place':14}{'digits':>8}{'% wrong':>9}{'median move':>13}{'mean move':>11}")
            for label, lo, hi in (("1000s+", 1000, 1e12), ("100s", 100, 1000), ("10s", 10, 100),
                                  ("1s", 1, 10), ("decimals", 0, 1)):
                sel = [t for t in coords if t[3] is not None and lo <= t[3] < hi]
                if not sel:
                    continue
                wrong = [t for t in sel if not t[5]]
                moves = [m for t in wrong if (m := displacement(t[6], t[7], t[3])) is not None]
                med = f"{statistics.median(moves):>13.1f}" if moves else f"{'-':>13}"
                mean = f"{statistics.mean(moves):>11.1f}" if moves else f"{'-':>11}"
                lines.append(f"{label:14}{len(sel):>8}{100 * len(wrong) / len(sel):>8.1f}%{med}{mean}")
            lines.append("coordinate tokens by nesting depth (enclosing transform groups)")
            lines.append(f"{'depth':14}{'tokens':>8}{'% wrong':>9}{'mean loss':>11}")
            for depth in sorted({min(t[2], 4) for t in coords}):
                sel = [t for t in coords if min(t[2], 4) == depth]
                lines.append(f"{(str(depth) if depth < 4 else '4+'):14}{len(sel):>8}"
                             f"{100 * sum(not t[5] for t in sel) / len(sel):>8.1f}%{sum(t[4] for t in sel) / len(sel):>11.3f}")

        numbers = [t for t in tokens if t[0] in ("coordinate", "other number")]
        if numbers:
            by_attr: dict[str, list] = defaultdict(list)
            for t in numbers:
                by_attr[t[1] or "?"].append(t)
            lines.append("numbers by attribute (12 with the most loss)")
            lines.append(f"{'attribute':14}{'tokens':>8}{'% loss':>9}{'% wrong':>9}{'mean loss':>11}")
            for attr, sel in sorted(by_attr.items(), key=lambda kv: -sum(t[4] for t in kv[1]))[:12]:
                lines.append(f"{attr:14}{len(sel):>8}{100 * sum(t[4] for t in sel) / total_loss:>8.1f}%"
                             f"{100 * sum(not t[5] for t in sel) / len(sel):>8.1f}%{sum(t[4] for t in sel) / len(sel):>11.3f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        rows = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip()]
        print(summarize(rows))
    else:
        main()
