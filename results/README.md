# Results

Local outputs from inference and evaluation. Large folders are gitignored.

| Subfolder | Contents |
|-----------|----------|
| `metrics/` | `ssim_*.csv`, `sift_*.csv`, `minutiae_*.csv`, `summary_*.json` |
| `figures/` | Comparison grids, SIFT match images, SSIM histograms |
| `comparisons/` | Side-by-side exports |
| `generated_samples/` | Model translations (gitignored) |

Produced by `generate_samples.py`, `evaluate_results.py`, and `create_report_figures.py`. Summaries can be recorded in [`reports/evaluation.md`](../reports/evaluation.md).
