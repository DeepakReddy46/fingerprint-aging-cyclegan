# Experiments

Use a separate subdirectory per training or ablation run:

```text
experiments/<name>/
├── config.yaml      # copy of the training config used for that run
├── notes.md         # run notes
├── logs/            # e.g. losses.csv
├── samples/         # periodic sample grids
└── checkpoints/     # excluded by root `.gitignore`
```

Example run names: `cyclegan_baseline`, `cyclegan_identity_loss`, `stylegan2_exploration`.
