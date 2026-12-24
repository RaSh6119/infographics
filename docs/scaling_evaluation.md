# Scoring the training-size experiment

Run from the repository root on one or more completed HTML run directories. The input is
the harness log (`<prompt_id>/sample_*/record.json` and `raw_output.txt`). A training JSONL
file alone contains no model predictions. Keep each checkpoint and split in its own run.

```powershell
python scripts/score_scaling.py <run>
python scripts/score_scaling.py <run> --ocr --embeddings --prompt-similarity --lpips --judge configs/judges/gemma3_27b.yaml
```

Use the same flags and judge checkpoint for every run being compared. The second command
needs model weights and a running vision-language server. The judge receives the request,
expected items and rendered page. Use an approved endpoint. Reserve `--allow-test` for
the final evaluation of test seeds after model selection.

Each invocation replaces `scaling.jsonl` and `scaling_summary.json` in that run. The first
has one record per logged sample. The summary averages samples per prompt, prompts per
content family, then families equally. It reports counts for each metric. A failed
generation or render scores zero for render success and reward. Missing measurements
are excluded from other means. Always report render success alongside conditional scores.
Unlogged prompts are outside the denominator. Check run completeness before comparison.

## Generalization

- Default scoring uses the existing render gate and supported-text, layout, style and
  required-text checklist. Unsupported terms flag potential issues for human review.
- `--ocr` reports text fidelity, word recall, phrase recall and missing phrases.
- `--prompt-similarity` compares the rendered image with the normalized mean of SigLIP 2
  text-window embeddings. Windows cover the full prompt. This exploratory cosine is
  sensitive to layout instructions as well as topic.
- `--judge` returns separate 1–5 ratings for topic, semantic consistency, coverage,
  consistency with the supplied facts and absence of unrelated content. The judge sees
  the complete image and returns a binary decision per expected item in seed order.
  A missing item counts as incorrect. The component score is the fraction correct.
  For unknown prompts only required labels are available. Invalid responses are flagged.
  These judgments need human calibration and cannot establish clinical correctness.

Use validation reward for checkpoint selection. Keep fidelity and relevance separate.
The seed ID determines the source pool. For a smaller adapter, membership in its actual
training subset must be checked against its training JSONL.

## Reference reproduction

Paired scores require an exact match to the original seed prompt. IDs such as
`seed_04_v001` still map to family 04 for relevance. Free-form prompts have no paired scores.

- HTML exact match and RapidFuzz similarity, label recall, placement within 20 px and
  median displacement in pixels. Pixel difference (%) uses the common area and a 30-level
  threshold. SSIM compares grayscale pages padded to the larger dimensions.
- SVG ordered tag tree edit count (up to 250 tags per page), path-data string similarity
  and multiset F1 of symbol references exclude definitions. IDs can be renamed.
- Visible SVG `use` bounding boxes are cropped from the page, squared and resized to 64 px.
  Minimum-cost matching uses symmetric mean nearest-edge distance (Chamfer, lower is better).
  Match fraction counts distances at most 2 px divided by the larger icon count. This is
  an exploratory threshold. Overlapping crops can include nearby content. Inline drawings
  without `use` are outside this measure. Pages with over 100 crops are skipped.
- `--embeddings` reports separate SigLIP 2 and DINOv2 image cosines.
  `--lpips` reports AlexNet perceptual distance on padded 512 px squares (lower is better).

For a sanity check, identical pages should have zero pixel and label displacement, SSIM
near one and paired image cosines near one. An alternative valid design can score poorly
on reproduction. Never interpret a match in icon shape alone as correct label association.
