# Architecture

Research codebase for CycleGAN-based fingerprint domain translation. Code lives under `src/fingerprint_aging/`; thin CLIs under `scripts/`.

## System flow

```text
Raw images (young / aged, unpaired)
        │
        ▼
prepare_dataset.py  →  processed train | val | test
        │
        ▼
train_cyclegan.py   →  CycleGAN weights + logs + sample grids
        │
        ▼
generate_samples.py →  translated PNG folders
        │
        ▼
evaluate_results.py →  SSIM / SIFT / minutiae CSVs + figures
```

## Top-level layout

| Path | Role |
|------|------|
| `configs/` | YAML defaults for dataset, training, evaluation |
| `data/` | Local biometric data (not committed); see `data/README.md` |
| `src/fingerprint_aging/` | Library implementation |
| `scripts/` | Command-line entrypoints |
| `experiments/` | Per-run configs, logs, checkpoints (checkpoints gitignored) |
| `results/` | Metrics, figures, generated samples (large outputs gitignored) |
| `notebooks/` | Exploratory analysis |
| `tests/` | Automated tests (synthetic data only) |
| `reports/` | Methodology, evaluation, ethics write-ups |
| `docs/` | Technical reference documentation |

## Package layout

```text
src/fingerprint_aging/
├── data/
│   ├── dataset.py          # FingerprintDomainDataset
│   ├── transforms.py       # [-1, 1] normalization, augmentation
│   ├── preprocess.py       # raw → processed export
│   └── split_data.py       # train / val / test splits
├── models/
│   ├── generators.py       # UNetGenerator
│   ├── discriminators.py   # PatchGANDiscriminator
│   └── cyclegan.py         # CycleGAN + CycleGANOutputs
├── losses/
│   ├── adversarial.py
│   ├── cycle_consistency.py
│   ├── identity.py
│   └── perceptual.py       # feature matching loss
├── training/
│   ├── trainer.py          # CycleGANTrainer
│   ├── train_cyclegan.py   # run_training()
│   ├── checkpoints.py
│   └── callbacks.py        # LossCsvLogger
├── inference/
│   └── batch_translate.py  # translate_folder()
├── evaluation/
│   ├── common.py
│   ├── ssim_eval.py
│   ├── sift_eval.py
│   ├── minutiae_eval.py
│   └── report_metrics.py   # run_evaluation()
├── visualization/
│   ├── plot_samples.py     # training sample grids
│   └── compare_translations.py
└── utils/
    ├── config.py           # DatasetSettings, TrainSettings, EvaluationSettings
    ├── device.py
    ├── seed.py
    ├── logging.py
    └── image_io.py
```

## CycleGAN mappings

| Symbol | Module | Direction |
|--------|--------|-----------|
| G_YA | `G_young_to_aged` | young → aged |
| G_AY | `G_aged_to_young` | aged → young |
| D_A | `D_aged` | discriminates aged realism |
| D_Y | `D_young` | discriminates young realism |

## Configuration files

| File | Consumed by |
|------|-------------|
| `configs/dataset.yaml` | `prepare_dataset.py` |
| `configs/train_cyclegan.yaml` | `train_cyclegan.py` |
| `configs/evaluation.yaml` | `evaluate_results.py` |

## Design principles

- **Unpaired domains** — no filename alignment between young and aged loaders.
- **Reproducibility** — seeds, YAML snapshots, CSV loss logs, checkpoint metadata.
- **Privacy** — no biometric blobs in git; tests use synthetic images.
- **Modularity** — models, losses, data, training, and evaluation are separate packages.

Further reading: [`training.md`](training.md), [`evaluation_metrics.md`](evaluation_metrics.md), [`dataset.md`](dataset.md).
