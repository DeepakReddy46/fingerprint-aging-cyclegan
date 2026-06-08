# Evaluation Report

Record measured values from `results/metrics/` after running the evaluation pipeline on a held-out test split.

## 1. Experimental setup

| Item | Value |
|------|-------|
| Test split | `data/processed/young/test`, `data/processed/aged/test` |
| Checkpoint | `experiments/cyclegan_baseline/checkpoints/latest.pt` |
| Directions evaluated | young → aged, aged → young |
| Config | `configs/evaluation.yaml` |

## 2. Translation quality (SSIM)

Record mean and standard deviation from `results/metrics/ssim_*.csv`.

| Comparison | Mean SSIM | Notes |
|------------|-----------|-------|
| Original young vs generated aged | — | |
| Original young vs reconstructed young | — | Cycle consistency |
| Original aged vs generated young | — | |
| Original aged vs reconstructed aged | — | Cycle consistency |

**Interpretation guide:** Higher SSIM suggests better structural alignment. Cycle reconstructions should approach or exceed direct cross-domain SSIM if mapping is consistent.

## 3. Feature matching (SIFT)

From `results/metrics/sift_*.csv`:

| Comparison | Mean match ratio | Mean good matches | Notes |
|------------|------------------|-------------------|-------|
| Young vs generated aged | — | — | |
| Young vs reconstructed young | — | — | |

Attach or link `results/figures/sift_matches_*.png` for qualitative review.

## 4. Minutiae-style analysis

From `results/metrics/minutiae_*.csv`:

| Metric | Young domain (orig) | After translation | Δ |
|--------|---------------------|-------------------|---|
| Ridge endings (mean) | — | — | — |
| Bifurcations (mean) | — | — | — |
| Minutiae density | — | — | — |

**Method note:** Approximate CN-based extraction on skeletonized ridges — see `docs/evaluation_metrics.md`. Not certified for forensic use.

## 5. Qualitative observations

_Describe ridge continuity, crease artifacts, border effects, failure cases._

Example prompts:

- Are ridge flows preserved in core regions?
- Do translations introduce blotches or broken ridges?
- Are minutiae-rich areas more sensitive than uniform ridge areas?

## 6. Summary

| Question | Finding |
|----------|---------|
| Does aging translation preserve global ridge structure? | — |
| Does cycle reconstruction recover the source? | — |
| Are SIFT matches sufficient for local alignment studies? | — |
| Are minutiae counts stable within acceptable tolerance? | — |

## 7. How to reproduce this report

```bash
python scripts/generate_samples.py \
  --checkpoint experiments/cyclegan_baseline/checkpoints/latest.pt \
  --input-dir data/processed/young/test \
  --direction young_to_aged \
  --output-dir results/generated_samples/young_to_aged

python scripts/evaluate_results.py \
  --config configs/evaluation.yaml \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --output-dir results/metrics

python scripts/create_report_figures.py \
  --metrics-dir results/metrics \
  --figures-dir results/figures
```

Copy measured aggregates from `results/metrics/summary_*.json` into the tables above.
