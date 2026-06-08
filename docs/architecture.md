# Architecture

Research codebase for CycleGAN-based fingerprint domain translation: packaging, configuration, Python package under `src/`, tests, and documentation.

## Top-level layout

| Path | Role |
|------|------|
| `configs/` | YAML defaults for dataset, training, and evaluation. |
| `data/` | Sensitive biometric data is not committed; see `data/README.md`. |
| `src/fingerprint_aging/` | Application and model code. |
| `scripts/` | Command-line entrypoints; see `scripts/README.md`. |
| `experiments/` | Per-run configs, logs, and notes; see `experiments/README.md`. |
| `results/` | Metrics, figures, and comparisons; see `results/README.md`. |
| `notebooks/` | Exploratory analysis; see `notebooks/README.md`. |
| `tests/` | Automated tests (no private dataset required in-repo). |
| `reports/` | Long-form write-ups; see `reports/README.md`. |

## Package layout

```text
src/fingerprint_aging/
├── __init__.py
├── data/           # dataset.py, transforms.py, preprocess.py, split_data.py
├── models/         # generators.py, discriminators.py, cyclegan.py; optional stylegan2_adapter.py
├── losses/         # adversarial.py, cycle_consistency.py, identity.py, perceptual.py
├── training/       # train_cyclegan.py, trainer.py, checkpoints.py, callbacks.py; optional train_stylegan2.py
├── inference/      # generate_aged.py, generate_young.py, batch_translate.py
├── evaluation/     # ssim_eval.py, sift_eval.py, minutiae_eval.py, fid_eval.py, report_metrics.py
├── visualization/  # plot_samples.py, plot_losses.py, plot_metrics.py, compare_translations.py
└── utils/          # config.py, image_io.py, seed.py, logging.py, device.py
```

Modules are organized by concern: data I/O and splits, model definitions, losses, training orchestration, inference, evaluation metrics, plotting, and shared utilities.
