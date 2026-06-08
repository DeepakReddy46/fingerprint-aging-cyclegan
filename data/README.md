# Data directory

Fingerprint images used for training and evaluation are **not** committed to this repository (biometric privacy).

Use your own permitted datasets or synthetic images locally under:

- `data/raw/young/` — unpaired young-domain images (not committed)
- `data/raw/aged/` — unpaired aged-domain images (not committed)
- `data/processed/` — resized and normalized outputs from the preparation script (not committed)

The folder `data/samples/` may contain **synthetic** or **permission-safe** example images for documentation and tests.

## Prepare processed data

From the repository root (with `data/raw/young/` and `data/raw/aged/` populated):

```bash
python scripts/prepare_dataset.py --config configs/dataset.yaml
```

Optional overrides: `--raw-dir data/raw`, `--output-dir data/processed`, `--image-size 256`.

Outputs PNGs under `data/processed/young/{train,val,test}/` and `data/processed/aged/{train,val,test}/`, plus `data/processed/dataset_summary.json`.
