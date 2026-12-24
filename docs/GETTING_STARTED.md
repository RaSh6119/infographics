# Getting started

A guide for new people on the project. Read this first, then the [README](../README.md) for setup
details. Status as of 2026-12-08.

## What the project does

We make **patient-facing HIV infographics** (prevention and treatment) for a clinic. A model gets a
short text prompt (a title, the labels to show, sometimes a layout) and writes **one HTML page**
that draws the infographic with inline SVG. We render that page to a PNG and score it.

The project has two parts:

1. **Comparing setups.** Six ways of prompting models (zero-shot, few-shot, icon retrieval, ...),
   run on frontier models (GPT, Claude, Gemini) and small local models (Qwen, Gemma). Done for
   setups 1-3; results are in `runs/` and `docs/findings/`.
2. **Fine-tuning a small local model** (setup 6, the current work). We teach Qwen3.5-9B to draw
   in the clinic's style from a few clinician-approved pages: first **SFT** (copy the approved
   pages), then **GRPO** (reinforcement learning with an automatic reward).

## How one infographic is made

Every setup goes through the same pipeline:

```
prompt record ──> setup builds the messages ──> model (backend) ──> reply
   (jsonl)          setups/builders.py          backends/            │
                                                                     v
 score  <── PNG  <── render in Chromium  <── post-process  <── extract the HTML
 rewards/,         harness/renderer.py     (e.g. add icons)    harness/extract.py
 metrics/
```

`scripts/run_setup.py` runs this for one setup, one model and one prompt set, and saves
everything to `runs/<prompt set>/<setup>__<model>__<prompt set>/` (one folder per prompt, with
the raw reply, the HTML and the PNG). Rerunning the same command continues an interrupted run.

## Where things are

| Folder | What's in it |
|---|---|
| `src/infographics/harness/` | The pipeline: load prompts, render HTML, log runs, the shared symbol library |
| `src/infographics/backends/` | How we call models: any OpenAI-compatible server (vLLM, OpenAI, Gemini) and Claude |
| `src/infographics/setups/builders.py` | What each setup sends to the model (the only thing that differs between setups) |
| `src/infographics/rag/` | Setup 3: icon retrieval |
| `src/infographics/metrics/` | Scores for the setup comparison (OCR text, embedding similarity) |
| `src/infographics/promptgen/` | Builds prompt sets: the test set from the PrEP worksheet, training prompts from the approved pages |
| `src/infographics/rewards/` | The fine-tuning reward (render check, rule checklist) |
| `src/infographics/judge/` | The visual judge, for evaluation only (not part of the reward) |
| `src/infographics/training/` | Small helpers for SFT and GRPO data and serving checkpoints |
| `scripts/` | Everything you run. Each script's first lines say what it does and how to call it |
| `configs/` | Model configs (`models/`), judges (`judges/`), system prompts, reward and training settings |
| `data/infographics_html/` | The clinician-approved pages and `seeds.jsonl`, which describes them |
| `data/prompts/` | Prompt sets (see below) |
| `tests/` | `pytest` tests; run them after any change |
| `docs/` | This guide, the style guide, the old workstation runbook, findings |
| `runs/`, `checkpoints/` | Outputs and trained adapters (not in git) |

## Read these first

In this order; each file starts with a docstring explaining it:

1. `src/infographics/harness/prompts.py`: what a prompt record is.
2. `src/infographics/setups/builders.py`: what the model is sent.
3. `src/infographics/harness/runner.py` and `scripts/run_setup.py`: the pipeline.
4. `src/infographics/promptgen/seeds.py`: how approved pages become training prompts.
5. `src/infographics/harness/symbols.py`: the shared symbol library.
6. `src/infographics/rewards/reward.py`, then `checklist.py`: the reward.
7. `scripts/train_sft.py` and `scripts/train_grpo.py`: training.

## The data

### Approved pages (`data/infographics_html/`)

22 HTML infographics approved by clinicians, each described by one line in `seeds.jsonl` (title,
audience, items with what each picture shows, layout, which split it belongs to).

| Pages | Topic | Style | Split |
|---|---|---|---|
| 01-03, 05, 06, 08, 10, 12-16 | HIV treatment | illustrated, plain white | **train** |
| 04, 07, 09, 11 | HIV treatment | illustrated | **val** (pick the best checkpoint) |
| 17-19 | prevention: strategies, PEP, visit | tiled, accent colours | **train** |
| 20-22 | prevention: before PrEP, types of PrEP, insurance | tiled | **test reference** (never trained on) |

Pages 17-22 were made by a frontier model from the "final" prompts in the clinic's evaluation
prompts document and then approved; `seeds.jsonl` keeps each one's exact prompt as
`target_topic`. `original/2026-12-06/` holds those six files as delivered.
`original/2026-12-17/` holds the next 17 originals and their prompt PDF. The first eight
processed pages are in `train/` as seeds n01–n08. The other nine are in `unassigned/`.
The separate `variants/source/` archive holds the 18 generated layout variants.

### Prompt sets (`data/prompts/`, JSON Lines, one prompt per line)

| File | What | Used for |
|---|---|---|
| `dev_set.jsonl` | 6 development prompts | setup comparison |
| `seed_train.jsonl` | 300 prompts: the 15 train pages x 20 variants | GRPO |
| `seed_val.jsonl` | 24 prompts: the 4 val pages x 6 variants | choosing checkpoints |
| `worksheet_test.jsonl` | 105 prompts from the clinic's PrEP worksheet | **final test only**; locked by a hash |

A variant changes only the audience, adds design notes, or leaves out optional sections (main
message, layout, pictures). Titles and labels never change, so a variant never asks for anything
the approved page doesn't show. Test prompts load only with `load_prompts(path, allow_test=True)`,
and the training code refuses them.

### The shared symbol library

Pages 01-16 share one set of SVG drawings (bottle, pill, CD4 cells, people, ...); 17-19 add 15
icons. `scripts/build_symbol_library.py` collects them into `data/infographics_html/symbols.*`.
The fine-tuning system prompt lists them, the model places one with `<use href="#hero"/>`, and the
definitions are added before rendering. This keeps training answers short. Test pages' icons are
deliberately left out of the library.

## Fine-tuning (setup 6)

**System prompt:** `configs/system_prompt_ft.md`, based on the clinic's final style block. Setups
1-5 use `configs/system_prompt.md`, which stays unchanged.

**SFT** (`scripts/train_sft.py`, `configs/training/sft_lora.yaml`): LoRA on Qwen3.5-9B, trained on
the 15 train pages (prompt -> approved HTML). Saves one checkpoint per epoch.

**GRPO** (`scripts/train_grpo.py`, `configs/training/grpo.yaml`): starts from the best SFT epoch.
For each prompt the model writes 6 pages, the reward scores them, and the model moves toward its
better pages.

**The reward** (`src/infographics/rewards/`, settings in `configs/rewards/default.yaml`):

```
reward    = gate x supported x checklist
checklist = 0.5 x required_text + 0.5 x layout x style
```

- **gate** (0 or 1): the page is HTML, renders, has no scripts or other forbidden content, and
  isn't blank, too tall or broken.
- **supported**: penalises words, numbers, drug names or symbols the prompt (or the approved page
  it comes from) didn't give. An added medical claim sinks the whole page.
- **required_text**: share of the required labels a reader can actually read (drawn, not covered,
  14 px or larger, enough contrast).
- **layout**: share of the text that is readable; **style**: Arial, the palette, page height.

The visual judge (`src/infographics/judge/`) is not part of the reward. It compares rendered pages
pairwise, in both orders, and is used for evaluation only.

All 22 approved pages score 1.0 on the checklist (`scripts/calibrate_reward.py`), and on every
one of their GRPO prompt variants. If you change the reward, check that this still holds.

## Common commands

On your laptop (from the repo root, with the venv active):

```bash
python -m pytest -q                                   # run the tests
python scripts/make_sft_set.py                        # SFT data -> data/training/ (renders each answer)
python scripts/make_seed_prompt_set.py --seed 0       # GRPO prompts -> data/prompts/seed_*.jsonl
python scripts/calibrate_reward.py                    # approved pages should all score 1.0
python scripts/check_overlap.py                       # test prompts must not repeat training ones
python scripts/check_judge.py --render-only           # damaged pages for the judge check
```

On the GPU server (see the next section for setup):

```bash
# SFT, about 5 minutes
CUDA_VISIBLE_DEVICES=0 python scripts/train_sft.py --config configs/training/sft_lora.yaml
# serve the base model and the SFT epochs (the training script prints this command)
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3.5-9B --revision <pinned> --enable-lora ... --port 8000
# generate pages for one model on the val prompts, then score them
python scripts/run_setup.py --setup s6_finetuned --model <model config> --prompts data/prompts/seed_val.jsonl
python scripts/score_reward.py runs/seed_val/<run folder>
# check a judge model (served on port 8001) before using it for evaluation
python scripts/check_judge.py --judge configs/judges/gemma3_27b.yaml
```

## Working on the GPU server

The server has two H100 GPUs. Things we learned setting it up:

- **No Claude Code on the server, and no outside downloads by policy.** Develop on your laptop,
  push, then `git pull` and run on the server.
- **Python:** the default `python3` is 3.9 (too old). Use `python3.12 -m venv .venv`.
- **Caches on the big disk:** your `~/.bashrc` should set `HF_HUB_CACHE=/data/share/huggingface`
  (models already downloaded for the team, including Qwen3.5-9B and Gemma 3 27B), and `HF_HOME`,
  `PIP_CACHE_DIR` and `XDG_CACHE_HOME` under your folder on `/data2`.
- **Missing system pieces, fixed without admin rights:** `libatomic.so.1` (needed by Playwright)
  and the Python 3.12 headers (`Python.h`, needed when Triton compiles) were copied from conda
  packages already on the server into `/data2/<you>/lib` and `/data2/<you>/include`, and added
  through `LD_LIBRARY_PATH` and `C_INCLUDE_PATH` in `~/.bashrc`. Asking the admin for
  `libatomic` and `python3.12-devel` is the clean fix.
- **vLLM:** set `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer fails to compile its sampler here).
- **Use `tmux`** so runs survive a dropped connection.
- `python scripts/check_env.py` checks the machine before a long run.

## Rules

- **Never train on the test set** (`worksheet_test.jsonl`, pages 20-22). Evaluation on clinic
  prompts should only use test topics; the PEP, prevention strategies and prevention visit
  topics are trained on.
- Frontier APIs only see de-identified test prompts. No patient data in this repo or on the server.
- Approved pages are the clinicians' decision: don't change their content without asking.
- Run `pytest` before committing.

## Where things stand (2026-12-08)

- Done: reward, prompt sets, SFT (v2, 30 examples, 6 epochs; epoch 5 chosen), training judge
  (Gemma 3 27B, passed `check_judge.py`). Results and server notes:
  `docs/findings/2026-12-08_sft_and_judge.md`.
- Known problem: the SFT pages score well on text but look poor (symbols piled up or misplaced,
  repeated and meaningless shapes). The checklist can't see this; the judge can.
- Next: a short GRPO trial with the judge; easier icon placement; more approved training pages.
