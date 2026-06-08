# Project Summary

## Title

Fingerprint Aging Simulation using CycleGAN

## Type

University machine learning research project — computer vision, biometrics, and generative modeling.

## Objective

Learn unpaired mappings between **young** and **aged** fingerprint image domains and evaluate whether translations preserve structure that matters for biometric analysis (ridges, SIFT keypoints, approximate minutiae).

## Approach

1. Prepare two independent image corpora with consistent resizing and normalization.
2. Train a CycleGAN (U-Net generators, PatchGAN discriminators) with cycle-consistency and identity regularization.
3. Generate translated samples from held-out splits.
4. Quantify structural preservation with SSIM, SIFT matching, and skeleton-based minutiae-style statistics.

## Repository components

| Component | Location |
|-----------|----------|
| Data preparation | `scripts/prepare_dataset.py`, `src/fingerprint_aging/data/` |
| CycleGAN implementation | `src/fingerprint_aging/models/`, `src/fingerprint_aging/losses/` |
| Training | `scripts/train_cyclegan.py`, `src/fingerprint_aging/training/` |
| Inference | `scripts/generate_samples.py`, `src/fingerprint_aging/inference/` |
| Evaluation | `scripts/evaluate_results.py`, `src/fingerprint_aging/evaluation/` |
| Documentation | `README.md`, `docs/`, `reports/` |

## Results

Metric tables and figures are generated locally under `results/` after training. See [`evaluation.md`](evaluation.md) for the evaluation report format.
