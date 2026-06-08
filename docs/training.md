# Training

## Configuration

Primary file: [`configs/train_cyclegan.yaml`](../configs/train_cyclegan.yaml)

| Block | Purpose |
|-------|---------|
| `project` | Name, random seed, device (`cuda` / `cpu`) |
| `data` | Processed young/aged paths, image size, channels, workers, augmentation flag |
| `training` | Epochs, batch size, optimizer, loss weights, checkpoint/sample intervals |
| `model` | Generator/discriminator architecture and width (`ngf`, `ndf`) |
| `logging` | Experiment output directory and artifact toggles |

## Model

- **Generators:** U-Net with skip connections, InstanceNorm, `tanh` output.
- **Discriminators:** PatchGAN (70×70 receptive field style), logits + `BCEWithLogitsLoss`.
- **Mappings:**
  - `G_young_to_aged` — young → aged
  - `G_aged_to_young` — aged → young
  - `D_aged`, `D_young` — domain discriminators

## Losses

Per training step:

**Generators**

```text
L_G = L_adv(G_YA) + L_adv(G_AY) + λ_cycle · L_cycle + λ_identity · L_identity
```

- `L_cycle` — L1 between originals and round-trip reconstructions (both directions).
- `L_identity` — L1 when a generator receives an image already in its target domain.

**Discriminators**

```text
L_D = L_D_aged(real, fake_aged) + L_D_young(real, fake_young)
```

Fake images are detached when updating discriminators.

Default weights: `lambda_cycle: 10.0`, `lambda_identity: 5.0`.

## Optimizer

Adam, learning rate `2e-4`, `β1 = 0.5`, `β2 = 0.999` — two optimizers (generators jointly, discriminators jointly).

## Running training

```bash
python scripts/train_cyclegan.py --config configs/train_cyclegan.yaml
```

On start, a copy of the config is saved to the experiment directory. Checkpoints include `model_config` metadata for inference.

## Experiment artifacts

```text
experiments/<name>/
├── config.yaml           # frozen training config
├── logs/
│   └── losses.csv        # per-step generator/discriminator losses
├── samples/
│   └── epoch_XXXX.png    # qualitative young↔aged grids
└── checkpoints/
    ├── latest.pt
    └── epoch_XXXX.pt     # every checkpoint_interval epochs
```

`checkpoints/` is gitignored by default.

## Reproducibility

- Fixed seed via `project.seed` (Python, NumPy, PyTorch).
- YAML config snapshot per run.
- CSV loss log with epoch and step indices.

CUDA is used when available and requested; training falls back to CPU with a warning.

## Hardware notes

- **GPU recommended** for 256×256 U-Net CycleGAN at batch size ≥ 4.
- Reduce `ngf` / `ndf` or `batch_size` for memory-constrained GPUs.
- Set `num_workers: 0` on Windows if DataLoader workers cause issues.

## Monitoring

Inspect `logs/losses.csv` columns: `loss_g`, `loss_d`, `loss_g_ya`, `loss_g_ay`, `loss_cycle`, `loss_identity`, `loss_d_aged`, `loss_d_young`.

Qualitative review: `samples/epoch_XXXX.png` shows young → fake aged → reconstructed young and the reverse for aged inputs.
