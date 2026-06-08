# Fingerprint Aging Simulation using CycleGAN

Unpaired image-to-image translation between **young** and **aged** fingerprint domains using CycleGAN, with evaluation via SSIM, SIFT, and minutiae-style metrics.

Results will be added after training on a permitted dataset.

## Quick start (development)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -e ".[dev]"
python -c "import fingerprint_aging; print(fingerprint_aging.__version__)"
```

## Documentation

- Layout and package map: `docs/architecture.md`
- CLI scripts: `scripts/README.md`
- Data handling and privacy: `data/README.md`

## License

See `LICENSE`.
