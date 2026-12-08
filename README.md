# Infographic Generation Experiment

Compares six ways of generating infographics across local and frontier models, scored by the same
five automated metrics. The full design is in [docs/](docs/).

**New to the project? Start with [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).**

## Layout

```
configs/            Run configs. Pin model checkpoints and quantization here.
  models/ setups/ metrics/
data/
  prompts/          Dev prompts, plus previous students' prompts kept for the record
  ground_truth/     Reference infographics used as a style guide (not tracked)
  images_test/      Pilot images sent for clinician review (not tracked)
  few_shot/         The 3 fixed examples for setup 2
  checklists/       Yes/no questions per prompt, for metric 5
  icons/            Health Icons and the retrieval index (not tracked)
  training/         Synthetic prompts, SFT data and DPO pairs for setup 6 (not tracked)
  human_ratings/    Clinician ratings and comments (not tracked)
src/infographics/
  harness/          Prompt loader, Playwright renderer, run logging
  backends/         Local LLMs, local image models, frontier APIs
  rag/              Icon embedding, retrieval and SVG inlining
  metrics/          The 5 metrics
  setups/           s1_zero_shot, s2_few_shot, s3_rag_icons, s4_direct_image, s5_hybrid, s6_rl_finetune
scripts/            Entry points for running and scoring
models/             Downloaded weights (not tracked)
runs/<prompt set>/  Output, render and logs for each run (not tracked)
results/            Aggregated tables and figures
notebooks/          Analysis
tests/              Harness and metric tests
third_party/        Design2Code evaluation code (not tracked)
```

## Setup

Python 3.11+. Run from the repo root.

**Laptop (Windows, RTX 4050, CUDA 12.4 driver)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
playwright install chromium
```

**Server (Linux, 2×H100)**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt    # brings in vLLM and a matching CUDA build of torch
playwright install --with-deps chromium
```

**Both: Design2Code (metric 3)**

```bash
git clone https://github.com/NoviScl/Design2Code.git third_party/Design2Code
git -C third_party/Design2Code checkout 7a575e4c33f417c4be5c64072b8f5798de0d0f99
pip install --no-deps -e third_party/Design2Code
```

Use `--no-deps` because its own requirements pin old versions (torch 2.2, numpy 1.26) that conflict
with this stack.

**Secrets:** copy `.env.example` to `.env` and fill in the keys.

## Running and reviewing

```bash
# generate: one setup, one model, one prompt set (outputs go to runs/<prompt set>/)
python scripts/run_setup.py --setup s1_zero_shot --model configs/models/gpt5_5.yaml --prompts data/prompts/dev_set.jsonl

# score metric 4 (OCR): official score plus the as-rendered diagnostic
python scripts/score_runs.py runs/dev_set/s1_zero_shot__gpt-5.5__dev_set --out results/ocr_gpt_dev.csv

# Word file for review: one page per prompt, models as rows, setups as columns
npm install                       # once (Node.js 18+), installs the docx library
node scripts/make_review_doc.js --prompts data/prompts/dev_set.jsonl --out results/review/dev_set.docx
```

`make_review_doc.js` picks up every model with runs for that prompt set; `--models` limits it (for
example `--models qwen3.5-9b,gemma4-e4b`), `--title` and `--note` set the cover. The options are
listed at the top of the script. `results/review/` is gitignored.

## Fine-tuning, Phase 1: prompt set and rewards

Training data comes from the 22 clinician-approved pages in `data/infographics_html/`, described
in `seeds.jsonl`: 15 train, 4 held out for validation, and 3 test reference pages (20-22) that are
never trained on. The PrEP worksheet is the test set.

```bash
# shared symbol library from the gold pages: symbols.{svg,css,json} (rerun if the pages change)
python scripts/build_symbol_library.py
# SFT warm-up: data/training/sft_{train,val}.jsonl, seed prompts paired with their gold pages
python scripts/make_sft_set.py
# GRPO prompts: each seed plus variants (configs/seed_prompt_space.yaml) -> data/prompts/seed_{train,val}.jsonl
python scripts/make_seed_prompt_set.py --seed 0
# test set from the fact bank (data/facts/prep_worksheet.yaml, gitignored); locks worksheet_test.sha256
python scripts/make_prompt_set.py --per-blueprint 5 --seed 0
# the test set must not repeat training titles or most of a prompt's labels
python scripts/check_overlap.py
# score the gold pages with the reward (they should score near the top)
python scripts/calibrate_reward.py --out results/calibration/gold.jsonl
```

- Gold pages are normalized to the output contract before use (no web fonts, Arial, 1080 px wide,
  no page code: `promptgen/seeds.py`). Their shared `<defs>` block is the symbol library
  (`harness/symbols.py`): SFT answers leave it out and place symbols by id (`<use href="#hero">`),
  the fine-tuning system prompt (`configs/system_prompt_ft.md`) lists them, and the reward injects
  the definitions before rendering. `configs/system_prompt.md` stays unchanged for setups 1-5.
- Blueprints in the fact bank start `approved: false`; the script refuses them until they are
  reviewed (`--allow-draft` builds an unlocked set for pipeline tests only).
- `src/infographics/rewards/`: render gate, rule checklist (`checklist.py`, reads only text a reader
  can see, via `page_text.py`) and VLM ranking within each GRPO group (`visual_judge.py`).
  `reward.py` combines them and exposes a TRL reward function. Weights and thresholds:
  `configs/rewards/default.yaml`. The training judge is chosen with `scripts/check_judge.py`
  (candidates in `configs/judges/`, Gemma 3 27B first); evaluation uses a frontier judge instead.
- Prompts in the test split load only with `load_prompts(path, allow_test=True)`.

## Known issues

- `colormath` 3.0.0 calls `numpy.asscalar`, which numpy 2 removed, so `delta_e_cie2000` raises
  `AttributeError`. Design2Code's color score uses it. Fix this when building metric 3: either restore
  the function before importing, or swap in `skimage.color.deltaE_ciede2000`, which works here.
- `requirements-lock-windows.txt` records the laptop environment. Its `+cu124` torch builds need
  `--extra-index-url https://download.pytorch.org/whl/cu124`.

## Data rules

- Frontier APIs only ever see the de-identified test prompts.
- Patient data does not go on the server until the compliance controls in the plan are in place,
  and it never goes in this repo.
