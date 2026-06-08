# Fingerprint Aging Simulation using CycleGAN

This project explores the simulation of human aging effects in fingerprint images using CycleGAN-based unpaired image-to-image translation. The objective is to translate fingerprints between **young** and **aged** domains while preserving biometric identity-relevant structures such as ridges, keypoints, and minutiae.

The project was developed as a university research project in computer vision and biometric image analysis. It focuses on deep learning experimentation, generative modeling, image preprocessing, and robustness evaluation using SSIM, SIFT feature matching, and minutiae-style analysis.

## Overview

Given two **unpaired** image collections — fingerprints from a young domain and an aged domain — a CycleGAN learns mappings in both directions without requiring the same person at two life stages. The repository provides a complete research pipeline: data preparation, model training, batch inference, and quantitative evaluation.

**Core model:** CycleGAN with U-Net generators and PatchGAN discriminators.

**Evaluation:** SSIM (structural similarity), SIFT keypoint matching, and approximate minutiae-style ridge feature comparison.

Quantitative results and figures are produced locally after training; they are not committed to this repository by default.

## Motivation

Fingerprints are widely used in biometric authentication and forensic identification. Over a lifetime, ridge clarity, skin elasticity, scars, and noise can change how a print appears. Understanding and simulating these effects helps study long-term matcher robustness without collecting paired longitudinal data for every subject.

Generative models offer a way to synthesize **aged-looking** or **young-looking** variants from existing archives, provided identity-relevant structure is preserved.

## Problem Statement

This project studies fingerprint aging simulation using **unpaired** image-to-image translation. Given independent young and aged fingerprint domains, the goal is to train a CycleGAN that can:

- generate aged-looking fingerprints from young fingerprints (`young → aged`);
- generate young-looking fingerprints from aged fingerprints (`aged → young`);
- reconstruct the source domain after a round trip (`cycle consistency`).

Success is judged not only by visual plausibility but by whether ridges, SIFT keypoints, and approximate minutiae statistics remain stable enough for biometric interpretation.

## Dataset

Fingerprint images are **not** included in this repository (biometric privacy). See [`data/README.md`](data/README.md) and [`docs/dataset.md`](docs/dataset.md).

Expected local layout:

```text
data/raw/young/          # source images (not committed)
data/raw/aged/           # source images (not committed)
data/processed/young/    # train | val | test splits after preparation
data/processed/aged/
```

Place permitted or synthetic sample images under `data/samples/` only when they are safe to share publicly.

## Methodology

1. **Preprocessing** — resize, grayscale conversion, train/val/test split, corrupt-file skipping.
2. **Training** — unpaired CycleGAN optimization with adversarial, cycle-consistency, and identity losses.
3. **Inference** — translate held-out folders with a saved checkpoint.
4. **Evaluation** — SSIM, SIFT, and minutiae-style metrics on original vs generated (and optional reconstructed) pairs.

Detailed narrative: [`reports/methodology.md`](reports/methodology.md).

## Architecture

| Component | Description |
|-----------|-------------|
| `G_young_to_aged` | Generator: young → aged |
| `G_aged_to_young` | Generator: aged → young |
| `D_aged` | PatchGAN discriminator on aged domain |
| `D_young` | PatchGAN discriminator on young domain |

**Generator loss:** adversarial + λ_cycle · L1 cycle + λ_identity · L1 identity (defaults: λ_cycle = 10, λ_identity = 5).

Package and directory layout: [`docs/architecture.md`](docs/architecture.md).

## Training Pipeline

Configuration: [`configs/train_cyclegan.yaml`](configs/train_cyclegan.yaml). Defaults include 256×256 grayscale inputs, Adam (lr = 2×10⁻⁴, β₁ = 0.5), 100 epochs, batch size 4.

Each run writes to `experiments/<name>/`:

```text
config.yaml
logs/losses.csv
samples/epoch_XXXX.png
checkpoints/latest.pt
```

See [`docs/training.md`](docs/training.md) for hyperparameters and logging conventions.

## Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| **SSIM** | Structural similarity between originals and generated or reconstructed images |
| **SIFT** | Whether local features remain matchable (keypoint counts, good matches, match ratio) |
| **Minutiae-style** | Approximate ridge ending / bifurcation counts and density (research-grade, not SDK-certified) |

Definitions and limitations: [`docs/evaluation_metrics.md`](docs/evaluation_metrics.md). Evaluation write-up: [`reports/evaluation.md`](reports/evaluation.md).

## Results

Run training and evaluation on a permitted dataset, then record summaries in [`reports/evaluation.md`](reports/evaluation.md). Typical outputs include:

- qualitative translation grids;
- mean SSIM on cycle reconstructions;
- SIFT match ratios before vs after translation;
- minutiae count and density comparisons.

Any figures committed to git should be synthetic, anonymized, or explicitly approved for release.

## How to Run

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -e ".[dev]"
```

### 2. Prepare data

```bash
python scripts/prepare_dataset.py --config configs/dataset.yaml
```

### 3. Train

```bash
python scripts/train_cyclegan.py --config configs/train_cyclegan.yaml
```

### 4. Generate translations

```bash
python scripts/generate_samples.py \
  --checkpoint experiments/cyclegan_baseline/checkpoints/latest.pt \
  --input-dir data/processed/young/test \
  --direction young_to_aged \
  --output-dir results/generated_samples/young_to_aged
```

### 5. Evaluate

```bash
python scripts/evaluate_results.py \
  --config configs/evaluation.yaml \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --output-dir results/metrics
```

Optional cycle-consistency evaluation:

```bash
python scripts/evaluate_results.py \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --reconstructed-dir results/generated_samples/young_reconstructed \
  --output-dir results/metrics
```

### 6. Report figures

```bash
python scripts/create_report_figures.py \
  --metrics-dir results/metrics \
  --figures-dir results/figures
```

### Tests

```bash
pytest tests/
```

## Repository Structure

```text
fingerprint-aging-cyclegan/
├── configs/              # dataset, training, evaluation YAML
├── data/                 # local data (raw/processed not committed)
├── docs/                 # architecture, dataset, training, metrics, references
├── experiments/          # per-run configs, logs, checkpoints (checkpoints gitignored)
├── reports/              # methodology, evaluation, ethics write-ups
├── results/              # metrics CSVs, figures, generated samples (samples gitignored)
├── scripts/              # CLI entrypoints
├── src/fingerprint_aging/  # library code
└── tests/                # unit and smoke tests (no private data)
```

## Privacy and Ethics

Fingerprint images are biometric identifiers. This repository ships **code and configuration only**. Do not commit raw prints, processed private data, checkpoints trained on restricted data, or identifiable metadata without explicit permission.

See [`reports/ethics_and_privacy.md`](reports/ethics_and_privacy.md) and [`data/README.md`](data/README.md).

## Limitations

- **Unpaired data** — the model learns domain style, not person-specific aging trajectories.
- **Approximate minutiae** — CN-based skeleton analysis is for research comparison, not forensic certification.
- **Domain gap** — performance depends on capture device, ridge quality, and preprocessing choices.
- **No paired ground truth** — SSIM/SIFT/minutiae metrics proxy structural preservation; they do not replace matcher ROC studies on live systems.
- **Compute** — full 256×256 U-Net CycleGAN training is GPU-intensive; CPU runs are for debugging only.

## Future Work

- Ablation on `lambda_identity` and augmentation for ridge preservation.
- Matcher-level evaluation with a commercial or open-source fingerprint SDK.
- Distribution-distance metrics once reference statistics are defined for fingerprint domains.

## References

Key citations and further reading: [`docs/references.md`](docs/references.md).

## License

MIT — see [`LICENSE`](LICENSE).
