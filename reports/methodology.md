# Methodology

## 1. Problem framing

Fingerprint aging affects ridge clarity, contrast, and fine detail. Paired datasets (same finger at young and old ages) are rare. **CycleGAN** is appropriate because it learns a mapping between two **unpaired** domains using adversarial training and cycle consistency.

**Domains**

- **Young (Y):** prints associated with a younger cohort or capture condition.
- **Aged (A):** prints associated with an older cohort or aged appearance.

There is no one-to-one correspondence between files in Y and A.

## 2. Data preparation

Raw images are organized under `data/raw/young` and `data/raw/aged`. The preparation script:

- validates readability;
- resizes to a fixed square resolution (default 256×256);
- converts to grayscale (default) or RGB;
- splits each domain into train / validation / test with a fixed random seed;
- exports PNGs to `data/processed/`.

Training tensors are normalized to **[-1, 1]** before entering the network.

## 3. Model architecture

### Generators

Two U-Net generators with skip connections:

- `G_YA`: Y → A (simulate aging on young prints)
- `G_AY`: A → Y (simulate rejuvenation on aged prints)

Outputs pass through `tanh`, matching the input value range.

### Discriminators

Two PatchGAN discriminators output spatial maps of real-vs-fake logits:

- `D_A` judges aged-domain realism
- `D_Y` judges young-domain realism

### Loss functions

| Term | Role |
|------|------|
| Adversarial | Generators fool discriminators; discriminators separate real and fake |
| Cycle (L1, λ = 10) | `G_AY(G_YA(y)) ≈ y` and `G_YA(G_AY(a)) ≈ a` |
| Identity (L1, λ = 5) | `G_AY(y) ≈ y` and `G_YA(a) ≈ a` when input is already in target domain |

## 4. Training procedure

- Optimizer: Adam, lr = 2×10⁻⁴, β₁ = 0.5.
- Unpaired batches: young and aged loaders are zipped; the shorter domain cycles.
- Each epoch logs per-step losses to CSV and periodically saves sample grids and checkpoints.
- Checkpoints store weights and `model_config` for downstream inference.

## 5. Inference

A saved checkpoint translates all images in a folder:

- `young_to_aged` — applies `G_YA`
- `aged_to_young` — applies `G_AY`

Outputs are denormalized and written as PNG files with preserved stems.

## 6. Evaluation protocol

For each aligned pair (same filename stem):

1. **SSIM** between original and generated (and optionally reconstructed) images.
2. **SIFT** keypoint detection, descriptor matching, Lowe ratio filtering, match ratio.
3. **Minutiae-style** counts on skeletonized ridge maps (approximate CN method).

Results are exported as CSV and summary JSON; representative figures support qualitative review.

## 7. Experimental controls

- Fix `project.seed` for repeatable splits and weight initialization.
- Store a config snapshot in each experiment directory.
- Do not report metric values until they are computed on a defined test split.

## 8. Experiment variants

Example experiment directories:

- `cyclegan_baseline` — default λ_cycle and λ_identity
- `cyclegan_identity_loss` — higher identity weight for ridge stability
- augmentation on/off for ridge jitter robustness
