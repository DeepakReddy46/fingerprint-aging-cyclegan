# Evaluation Metrics

Evaluation measures whether translated fingerprints **preserve structure** relevant to biometrics, not just whether outputs look plausible.

Configuration: [`configs/evaluation.yaml`](../configs/evaluation.yaml)

## Workflow

```bash
# 1. Generate translations
python scripts/generate_samples.py \
  --checkpoint experiments/cyclegan_baseline/checkpoints/latest.pt \
  --input-dir data/processed/young/test \
  --direction young_to_aged \
  --output-dir results/generated_samples/young_to_aged

# 2. Run metrics
python scripts/evaluate_results.py \
  --config configs/evaluation.yaml \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --output-dir results/metrics

# 3. Optional SSIM distribution figure
python scripts/create_report_figures.py \
  --metrics-dir results/metrics \
  --figures-dir results/figures
```

Pass `--reconstructed-dir` to also score **original vs reconstructed** after a full cycle (e.g. young → aged → young).

## SSIM

**Structural Similarity Index** compares luminance, contrast, and structure between two grayscale images.

| Output | Description |
|--------|-------------|
| `ssim_<comparison>.csv` | Per-image SSIM, paths |
| `summary_<comparison>.json` | Mean SSIM across pairs |

**Typical comparisons**

- Original young vs generated aged (translation fidelity proxy).
- Original young vs reconstructed young (cycle consistency).

SSIM ∈ [-1, 1]; higher is more similar. File-based evaluation uses uint8 images with data range 255.

## SIFT

**Scale-Invariant Feature Transform** keypoints and descriptor matching test whether local ridge patterns remain alignable.

| Field | Meaning |
|-------|---------|
| `keypoints_original` | Keypoints in reference image |
| `keypoints_companion` | Keypoints in translated image |
| `good_matches` | Matches passing Lowe ratio test |
| `match_ratio` | `good_matches / min(keypoints)` |

Outputs:

- `sift_<comparison>.csv`
- `sift_matches_<comparison>.png` — visual match diagram for the first pair

When either image yields no descriptors, counts are zero and the pipeline continues without error.

## Minutiae-style analysis

> **Important:** This is an **approximate** research implementation (Otsu binarization, skeletonization, crossing-number rule). It is **not** equivalent to ANSI/NIST minutiae extraction or a certified biometric SDK.

| Field | Meaning |
|-------|---------|
| `ridge_endings_*` | CN = 1 on skeleton |
| `bifurcations_*` | CN = 3 on skeleton |
| `minutiae_density_*` | Minutiae per 10k pixels |
| `mean_nearest_neighbor_distance` | Average distance from minutiae in A to nearest in B |
| `method_note` | Documents approximation |

Output: `minutiae_<comparison>.csv`

Use these statistics for **relative** before/after comparison within an experiment, not for legal or forensic claims.

## Summary JSON

`summary_<comparison>.json` aggregates:

- `num_pairs`
- `mean_ssim`
- `mean_match_ratio`
- paths to CSV artifacts

## Figures

| File | Content |
|------|---------|
| `comparison_<comparison>.png` | Side-by-side original vs companion |
| `sift_matches_<comparison>.png` | SIFT match visualization |
| `ssim_distribution_<comparison>.png` | Histogram from `create_report_figures.py` |
