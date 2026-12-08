# Findings: SFT on Qwen3.5-9B and the training judge (2026-12-07 to 2026-12-08)

First fine-tuning runs on the 2x H100 server. Two SFT runs, scored on the val prompts, a look at
the pages by eye, and the check of the training judge.

## What was run

| | |
|---|---|
| Base model | Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, thinking off |
| Method | LoRA SFT (r 16, alpha 32, dropout 0.05, lr 1e-4, batch 1 x accumulation 4), loss on the HTML answer only |
| System prompt | `configs/system_prompt_ft.md` (the clinic's final style block plus the shared symbols) |
| Evaluation | `data/prompts/seed_val.jsonl`: 24 prompts, the 4 held-out treatment pages (04 side effects, 07 myths, 09 U=U, 11 normal life) x 6 variants; setup `s6_finetuned`, 1 sample per prompt |
| Scoring | `scripts/score_reward.py` without the judge: reward = gate x supported x checklist; copying = highest text similarity (0-100) to a training page |

Two runs:

- **v1** (`configs/training/sft_lora.yaml`): the 15 train pages, 3 epochs, 12 update steps.
- **v2** (`configs/training/sft_lora_v2.yaml`): the 15 train pages plus a short-prompt copy of each
  (no main message or pictures, like the test prompts; `make_sft_set.py --short-copies`), so 30
  examples, 6 epochs, 48 update steps. 16.5 minutes on one H100.

## 1. Decoding: temperature 0.2 loops

The first evaluation used the plan's temperature 0.2. Many pages never ended: the model repeated
one element (for example `<use href="#virus">`, 100 units further right each time, past x = 24,000
on a 2,488-wide page) until the 16,384-token limit, and the cut-off page rendered blank. The
untrained baseline rendered 16/24; the v1 epochs were slower still and were stopped.

All later evaluations use **temperature 0.7, top_p 0.8, top_k 20, max 12,288 tokens** (Qwen's
non-thinking recommendation; the longest approved page is 8,689 tokens). The configs were made on
the server in `checkpoints/sampling_t07/` and the runs are named `<model>__t07`.

## 2. SFT v1 (3 epochs, 15 examples)

| Model | Rendered | Checklist | Reward | Copying mean / max |
|---|---|---|---|---|
| Baseline (untrained) | 22/24 | 0.790 | 0.646 | 37 / 41 |
| v1 epoch 1 | 9/24 | 0.717 | 0.196 | 34 / 48 |
| v1 epoch 2 | 17/24 | 0.602 | 0.419 | 42 / 60 |
| v1 epoch 3 | 21/24 | 0.661 | 0.526 | 45 / 55 |

Checklist parts (rendered pages):

| Model | required_text | layout | style | supported |
|---|---|---|---|---|
| Baseline | 0.78 | 0.83 | 0.96 | 0.91 |
| v1 epoch 1 | 0.62 | 0.88 | 0.93 | 0.78 |
| v1 epoch 2 | 0.50 | 0.83 | 0.85 | 0.97 |
| v1 epoch 3 | 0.54 | 0.81 | 0.97 | 0.94 |

v1 lost about half of the required labels. By topic: pages with 3-6 labels (09, 11) were mostly
complete; the label-heavy pages (04 side effects, 14 labels; 07 myths, 10 labels) lost most of
theirs, usually the later ones, because the page ran out of tokens while repeating or over-drawing
earlier parts. Rendered pages rose with each epoch (9, 17, 21), so v1 was under-trained, not
over-fitted.

## 3. SFT v2 (6 epochs, 30 examples)

Training loss, averaged per epoch: about 0.38, 0.29, 0.25, 0.22, 0.18, 0.19 (token accuracy 87% to
94%). It levels off at epochs 5-6; single steps reach 0.10 (96% accuracy) on some pages.

| Model | Rendered | Checklist | Reward | Copying mean / max |
|---|---|---|---|---|
| Baseline (untrained) | 22/24 | 0.790 | 0.646 | 37 / 41 |
| v1 epoch 3 | 21/24 | 0.661 | 0.526 | 45 / 55 |
| v2 epoch 1 (`checkpoint-8`) | 20/24 | 0.692 | 0.564 | 44 / 54 |
| v2 epoch 2 (`checkpoint-16`) | 19/24 | 0.695 | 0.505 | 48 / 72 |
| v2 epoch 3 (`checkpoint-24`) | 23/24 | 0.720 | 0.680 | 51 / 69 |
| v2 epoch 4 (`checkpoint-32`) | 24/24 | 0.736 | 0.718 | 53 / 71 |
| **v2 epoch 5 (`checkpoint-40`)** | **24/24** | 0.732 | **0.732** | 52 / 71 |
| v2 epoch 6 (`checkpoint-48`) | 24/24 | 0.760 | 0.690 | 53 / 70 |

- From epoch 4 every page renders: the extra examples and steps fixed the runaway pages.
- **Chosen: v2 epoch 5** (`checkpoints/sft/sft_lora_v2/checkpoint-40`), the highest reward, with
  reward equal to checklist (no page penalised for added content). Epoch 6 reads labels slightly
  better but adds unsupported content on some pages.
- The untrained baseline still has the higher checklist (0.790 against 0.732).
- Copying stays well below 100: closer to the training pages than the baseline (same style), but
  not reproducing them.
- Many pages score a perfect 1.0, mostly on the short topics (09, 11).

## 4. The pages, by eye: poor

The scores above check text only (labels present and readable, style, nothing added). Looked at
by eye, the v2 pages are poor. Three examples:

- **11 "You can live a normal life"**: the shared people and activity symbols piled in a diagonal
  trail at the top left, over the title; most of the box empty; labels missing or clipped.
- **09 "Undetectable = Untransmittable"**: the best of them. The hero and heart-with-pill symbols
  are used well, but a meaningless "U = U" circle with two green U shapes sits on the title
  underline, the "no pill" sign overlaps the word "HIV", there is a trail of small hearts, and the
  title is squeezed narrow (`textLength`).
- **04 "Side effects and what to do"**: labels in empty circles, half-circle shapes covering text
  ("D zziness", "Wa t a few days"), one label overflowing its circle, and a large meaningless block
  of hatched lines.

Underlying problems:

1. **Repetition**: trails of symbols, rows of hearts, hatched blocks; a milder form of the loops.
2. **Placement**: the shared symbols are given in 2,488-unit coordinates while these pages use a
   1,080-unit canvas, and the model can't do the conversion, so symbols land at the wrong place and
   size, often over text.
3. **Meaningless shapes**: half circles, U shapes, hatched boxes.

The checklist misses all three (it only checks text against text). Page 09 probably scores near
1.0. The judge must be part of the GRPO reward, and the checklist could add checks for shapes over
text, symbols outside the page or piled up, and many repeated identical elements.

## 5. The training judge: Gemma 3 27B passes

`scripts/check_judge.py`: each of the 22 approved pages against four damaged copies of itself,
asked in both orders (176 calls, no failed or unparsed replies).

| Damage | Approved page wins | Same answer in both orders |
|---|---|---|
| no symbols (text only) | 100% | 100% |
| overlapping text | 95% | 95% |
| off-palette colours | 77% | 64% |
| covered middle | 100% | 100% |
| **all** | **93%** | **90%** |

Colours are its weak spot; the checklist's palette score covers that. Per-page verdicts:
`results/judge_check/gemma3_27b.jsonl` on the server.

The approved page against the real generated page for the same prompt (both orders):

| Generated page | 04 | 07 | 09 | 11 |
|---|---|---|---|---|
| Baseline (untrained) | approved | split | approved | split |
| v2 epoch 5 | approved | approved | approved | approved |

It ranks every v2 page below the approved one, as the eye does. The two splits (6 of 8 pairs
consistent) are against baseline pages.

Decision: **Gemma 3 27B is the training judge** (`configs/rewards/default.yaml`, reward version 4).
In GRPO it compares the model's own pages with each other, which are closer in quality than these
tests, so expect it to be less decisive there.

## 6. Untrained against fine-tuned, head to head: the judge prefers the untrained model

Gemma 3 27B compared the untrained baseline's page (`qwen3.5-9b__t07`) with v2 epoch 5's page
(`sft_lora_v2-checkpoint-40__t07`) for each of the 24 val prompts, in both orders (48 calls; no
failures; 20 of 24 pairs got the same answer in both orders).

| Topic | Baseline wins | Epoch 5 wins | Tie |
|---|---|---|---|
| 04 side effects (6 prompts) | 6 | 0 | 0 |
| 07 myths (6) | 6 | 0 | 0 |
| 09 U=U (6) | 2 | 1 | 3 |
| 11 normal life (6) | 4 | 1 | 1 |
| **all (24)** | **18** | **2** | **4** |

**Epoch 5 wins 17% of comparisons.** SFT made the pages more reliable and more on-style by the
rules (24/24 rendered, higher reward without the judge) but, in the judge's view, worse to look at,
most clearly on the label-heavy topics. Likely reasons:

- The untrained model draws simple, coherent pages its own way; SFT replaced that with an imitation
  of the approved pages it can't carry out (section 4).
- The approved answers lean on the shared symbols, placed in 2,488-unit coordinates; the model
  learned to use them, badly.
- 15 pages are too few to learn the approved layouts, but enough to unlearn some of the model's own.

So the reward without the judge (section 3) ranked the models the wrong way round on looks: it
rewards reliability, labels and palette, not pictures. Not yet checked by eye against these
verdicts.

Implications: GRPO from the untrained model is now the more promising start (22/24 rendered,
checklist 0.790, preferred by the judge); continuing from the current SFT checkpoint is not. SFT
needs rethinking before it's used again: a lighter touch (fewer steps, lower learning rate), easier
icon placement, more approved pages.

## Server notes from these runs

- vLLM: `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer fails to compile its sampler on this server).
  Serve several LoRA checkpoints with `--max-loras <n>`; the default of 1 swaps adapters between
  requests, which made the v1 evaluation much slower.
- `HF_HUB_OFFLINE=1`: use only the shared copies; nothing is fetched from outside.
- Gemma 3 27B in `/data/share/huggingface` has the weights (vision tower included) and tokenizer but
  not the image-processor files, and the model is gated. It is served from
  `/data2/srahul/models/gemma-3-27b-it`: links to every shared file plus these two files.

`preprocessor_config.json`:

```json
{
  "do_convert_rgb": null, "do_normalize": true, "do_pan_and_scan": null, "do_rescale": true,
  "do_resize": true, "image_mean": [0.5, 0.5, 0.5], "image_processor_type": "Gemma3ImageProcessor",
  "image_seq_length": 256, "image_std": [0.5, 0.5, 0.5], "pan_and_scan_max_num_crops": null,
  "pan_and_scan_min_crop_size": null, "pan_and_scan_min_ratio_to_activate": null,
  "processor_class": "Gemma3Processor", "resample": 2, "rescale_factor": 0.00392156862745098,
  "size": {"height": 896, "width": 896}
}
```

`processor_config.json`:

```json
{"image_seq_length": 256, "processor_class": "Gemma3Processor"}
```

## Open questions and next steps

- A short GRPO trial with the Gemma judge, from the untrained model (section 6), not from v2 epoch 5.
- Check the head-to-head verdicts by eye (for example seed_04 from both runs).
- Make placement easy: all shared symbols as square icons placed with x, y, width and height in
  the page's own units, with the approved answers rewritten the same way.
- More approved training pages (frontier model with the clinic's final prompt, filtered by the
  reward and the judge, checked by a clinician): the strongest fix for layout.
- Checklist checks for what the eye caught: shapes over text, symbols off the page or piled up,
  repeated identical elements.
- Why the judge split on baseline pages 07 and 11: look at them by eye.
