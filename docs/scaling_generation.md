# Generate the 101 scaling comparisons

Use the project virtual environment on the lab server. Run from the repository root.
The six adapters must be in their existing checkpoint directories with the generated
`model.yaml` and adapter files. No training, judge or loss CSV is needed.

## 1. Prepare and serve

In terminal 1, choose a free GPU and check that port 8000 is available. The example uses GPU 0.

```bash
python scripts/generate_scaling.py prepare
CUDA_VISIBLE_DEVICES=0 python scripts/generate_scaling.py serve
```

Preparation builds four JSONL files in `runs/scaling_inputs/` from the seed records.
Serving loads the pinned Qwen3.5-9B base and these best available validation-loss adapters.

| Training size | 1 | 5 | 10 | 20 | 25 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Checkpoint step | 10 | 30 | 40 | 40 | 50 | 64 |

## 2. Generate 80 non-test outputs

After vLLM starts, run in terminal 2 with the same environment.

```bash
curl -fsS http://localhost:8000/v1/models
python scripts/generate_scaling.py generate
```

Check that the model listing includes the base and six adapters. The harness uses
`s6_finetuned`, temperature 0.2 and one sample per prompt. Rerunning the same command
skips logged samples. Failed renders remain in the evaluation. Inspect `record.json`,
`raw_output.txt`, extracted HTML and PNGs in `runs/scaling_<group>/<model>/`.

| Group | Seed IDs | Outputs |
|---|---|---:|
| reproduction | 06, 01, 13, 17, n01. SFT-1 gets only 06. | 31 |
| modified | 06_v101 rephrasing, 06_v102 card layout, 06_v103 reduced visual guidance | 21 |
| validation | 04, 07, 09, 11 | 28 |
| test | 20, 21, 22 | 21 |

The baseline sees the five reference prompts for comparison. Only 06 is shared across all
seven reproduction runs. All modified prompts cover just one topic. Compare them separately.

## 3. Generate the 21 held-out outputs

Once the model choices and generation settings are final, run this separately in terminal 2.

```bash
python scripts/generate_scaling.py test
```

After generation, stop your vLLM process in terminal 1 with Ctrl+C to release the GPU.
For an initial checklist and reference comparison, run the following in Bash.

```bash
python scripts/score_scaling.py runs/scaling_{reproduction,modified,validation}/*
python scripts/score_scaling.py --allow-test runs/scaling_test/*
```

See [evaluation options](scaling_evaluation.md) for OCR, embeddings, LPIPS and the judge.
Keep all four groups separate. Verify 101 sample records before interpreting averages.
