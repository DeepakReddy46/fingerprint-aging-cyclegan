# Scripts

Optional command-line tools for dataset preparation, training, generation, evaluation, and figure generation. Invoke them from the repository root when present.

| Script | Purpose |
|--------|---------|
| `prepare_dataset.py` | Raw → processed images, validation, summary |
| `train_cyclegan.py` | Train using `configs/train_cyclegan.yaml` |
| `train_stylegan2.py` | Optional StyleGAN2 training |
| `generate_samples.py` | Run a checkpoint on an input folder |
| `evaluate_results.py` | SSIM, SIFT, minutiae-style metrics → CSV |
| `create_report_figures.py` | Build figures for reports or README |

Examples:

```bash
python scripts/prepare_dataset.py --raw-dir data/raw --output-dir data/processed --image-size 256
python scripts/train_cyclegan.py --config configs/train_cyclegan.yaml
```

Equivalent workflows can be run via `python -m` on package modules if you expose entrypoints that way.
