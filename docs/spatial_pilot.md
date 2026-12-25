# Spatial pilot on training page 06

## Five additional pages

Use the same seven-model server described below. Run from the repository root.

```bash
python scripts/spatial_slots.py --multi
tar -czf spatial_slots_multi.tar.gz runs/spatial_slots_multi
```

The optional local command `python scripts/spatial_slots.py --multi --preview`
renders 30 references in a separate preview directory without calling vLLM.

| Page | Movable groups | First training subset containing this page |
|---|---|---|
| 01 | Eight adherence tips in staggered circles | 5 |
| 17 | Six prevention strategy cards | 5 |
| 19 | Six visit purpose cards | 20 |
| n01 | Three lower tiles under the HIV definition | 5 |
| n02 | Six symptoms in the left panel | 20 |

Each model receives 5 pages × 3 tasks × 2 list orders, giving 210 replies.
For each page, A and B present the same assignments in different orders.
The original task preserves the layout, swap exchanges two pairs, and shuffle
moves every pair. The renderer moves existing groups, keeping all other content fixed.

In `runs/spatial_slots_multi/scores.csv`, compare A and B by model, page and task.
Compare the `slots` arrays for valid answers, since they are in original component
order. Report invalid replies separately. Use `correct / total` for the original
and `moved_correct / moved_total` for changes. Check `kept_original` for returns
to the training layout. The `seen` flag tracks exact page membership in the SFT
subset. Compare models on the same pages and separate seen and unseen cases.
The five pages come from the training pool, so this is exploratory and does
not replace the held-out test. Page 06 remains a separate clock-based task.

## Fixed-template follow-up

Run `python scripts/spatial_slots.py --preview` locally to render the three answer
keys without a model. With the seven models served as below, run on the server

```bash
python scripts/spatial_slots.py
tar -czf spatial_slots_06.tar.gz runs/spatial_slots_06
```

Each model answers original, swap and shuffle once (21 short replies, temperature
0, seed 42, 128 tokens). The prompt maps clock intervals to numbered slots and
lists the pairs in the same mixed order for every task. The model returns one
slot per pair. The renderer places intact original SVG groups in those slots.
This measures text-based assignment given explicit instructions. It cannot
establish visual reasoning, memorization or generalization to new pages.

The script resumes from saved JSON replies. In `runs/spatial_slots_06/scores.csv`,
`slots` and `target` are in original component order. Check `valid` and `exact`
first. Compare `moved_correct` and `kept_original` against `moved_total` (2 for
swap, 8 for shuffle). For original use `correct` out of 8. Invalid replies earn
zero credit and have no PNG. Report those separately from placement errors.

## Free-form SVG pilot

The baseline and all six selected adapters receive two new text prompts each.
The original labels and picture descriptions stay in training order. A final paragraph
specifies the requested positions. The references stay out of the model inputs.

From the project root on the server, activate the usual environment. In terminal 1
use a free GPU (0 below) or reuse the existing seven-model vLLM server.

```bash
python scripts/spatial_pilot.py prepare
HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0 python scripts/generate_scaling.py serve
```

In terminal 2, verify the model list and generate one sample per prompt.

```bash
curl -fsS http://localhost:8000/v1/models
python scripts/spatial_pilot.py generate
find runs/spatial_06 -name record.json | wc -l
tar -czf spatial_06.tar.gz runs/spatial_06 runs/spatial_inputs
```

Expect 14 records. Generation resumes through the existing harness. Keep the first
attempts, including failures. The test uses the existing sampling settings and token
limit. Do not regenerate the original control pages. Use the existing reproduction
outputs for seed_06 as context when interpreting a return to the training positions.

## Reference key

The swap moves two pairs and the shuffle moves all eight. The title, outcome,
arrow, circle and sector boundaries stay fixed. The positions within each sector
allow for the different sizes of the labels and illustrations.

| Slot clockwise | Original | Swap | Shuffle |
|---|---|---|---|
| 1 · 10:30–12 | Medication | Labs | Labs |
| 2 · 12–1:30 | Food | Food | Medication |
| 3 · 1:30–3 | Social | Social | Doctor |
| 4 · 3–4:30 | Exercise | Exercise | Social |
| 5 · 4:30–6 | Spirituality | Spirituality | Food |
| 6 · 6–7:30 | Labs | Medication | Spirituality |
| 7 · 7:30–9 | Doctor | Doctor | Therapist |
| 8 · 9–10:30 | Therapist | Therapist | Exercise |

## Review and scoring

Use `runs/spatial_inputs/original.png` to identify the eight illustrations.
Inspect each `runs/spatial_06/<model>/spatial_06_<task>/sample_1/render.png`.
Enter observations in `runs/spatial_06/review.csv` **before** comparing against the
modified references. Keep column order unchanged. Each column names a component.
Enter the slot where you see it, separately for the illustration and the exact label.

- Use 1–8 for the wedge containing the visible centre of a recognizable component.
  Use the group's centre for multi-part illustrations. Ignore differences in artistic style.
- Use M for missing or unreadable, O for outside the circle or no usable circle,
  A for ambiguous, duplicated or colliding components. Score icons by what they show,
  independently of the adjacent wording.
- Leave failed renders blank. They count as missing. Review truncated pages as displayed
  and report their finish reasons separately.

Run `python scripts/spatial_pilot.py score` to write `runs/spatial_06/scores.csv`.
The primary score is the fraction of **requested moves** with both icon and label in
the target wedge. The six unchanged pairs cannot inflate the swap score.
Target and original rates are computed separately for icons and labels over requested moves.
Mean angular error uses the shortest distance between wedge centres and excludes
unlocatable components. Missing, outside and ambiguous counts cover all eight components.
The original-position rate is evidence to investigate, not proof of memorization.
Compare the swap and shuffle separately with baseline. One page cannot establish
generalization across topics.
