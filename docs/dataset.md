# Dataset

## What is included in the repository

This repository does **not** ship fingerprint images. Biometric data stays on your machine under `data/raw/` and `data/processed/`, both excluded by `.gitignore`.

You may add **synthetic** or **permission-safe** examples under `data/samples/` for documentation or tests.

## Expected directory layout

```text
data/
├── raw/
│   ├── young/     # unpaired young-domain captures
│   └── aged/      # unpaired aged-domain captures
├── processed/
│   ├── young/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── aged/
│       ├── train/
│       ├── val/
│       └── test/
└── samples/       # optional public-safe examples
```

Domains are **unpaired**: filenames and subjects do not align between young and aged folders.

## Supported formats

Default extensions (configurable in `configs/dataset.yaml`):

`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`

## Preparation pipeline

`scripts/prepare_dataset.py`:

1. Recursively discovers images under `data/raw/young` and `data/raw/aged`.
2. Skips unreadable or corrupt files (logged in `dataset_summary.json`).
3. Resizes to a square size (default 256×256).
4. Converts to grayscale (`channels: 1`) or RGB (`channels: 3`).
5. Splits each domain into train / val / test using configurable ratios and a fixed seed.
6. Writes processed PNGs and `data/processed/dataset_summary.json`.

```bash
python scripts/prepare_dataset.py --config configs/dataset.yaml
```

## PyTorch loading

`FingerprintDomainDataset` loads a single domain split and returns tensors in **[-1, 1]** via `build_train_transforms` or `build_eval_transforms`.

Training uses **independent** young and aged loaders; batches are paired only by iteration order (standard CycleGAN practice).

## Split defaults

From `configs/dataset.yaml`:

| Split | Ratio |
|-------|-------|
| train | 0.85 |
| val   | 0.10 |
| test  | remainder |

Adjust ratios per dataset size; very small collections may yield thin val/test folders.

## Privacy reminder

Only place data you are authorized to use locally. Never commit raw or processed biometric images unless you have explicit approval and a clear public-release policy.
