# Scripts

Command-line tools for the fingerprint aging CycleGAN pipeline. Run from the repository root.

## prepare_dataset.py

Resize, validate, and split raw young/aged folders into processed train/val/test PNGs.

```bash
python scripts/prepare_dataset.py --config configs/dataset.yaml
python scripts/prepare_dataset.py --raw-dir data/raw --output-dir data/processed --image-size 256
```

## train_cyclegan.py

Train CycleGAN from YAML configuration. Writes logs, samples, and checkpoints under `experiments/<name>/`.

```bash
python scripts/train_cyclegan.py --config configs/train_cyclegan.yaml
```

## generate_samples.py

Translate all images in a folder using a checkpoint.

```bash
python scripts/generate_samples.py \
  --checkpoint experiments/cyclegan_baseline/checkpoints/latest.pt \
  --input-dir data/processed/young/test \
  --direction young_to_aged \
  --output-dir results/generated_samples/young_to_aged \
  --device cuda \
  --batch-size 4
```

`--direction` may be `young_to_aged` or `aged_to_young`.

## evaluate_results.py

Compute SSIM, SIFT, and minutiae-style metrics; write CSVs and figures.

```bash
python scripts/evaluate_results.py \
  --config configs/evaluation.yaml \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --output-dir results/metrics
```

Optional cycle-consistency path:

```bash
python scripts/evaluate_results.py \
  --original-dir data/processed/young/test \
  --generated-dir results/generated_samples/young_to_aged \
  --reconstructed-dir results/generated_samples/young_reconstructed \
  --output-dir results/metrics
```

## create_report_figures.py

Build SSIM distribution histograms from evaluation CSVs.

```bash
python scripts/create_report_figures.py \
  --metrics-dir results/metrics \
  --figures-dir results/figures
```
