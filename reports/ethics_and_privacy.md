# Ethics and Privacy

## Biometric sensitivity

Fingerprint images are **biometric identifiers**. They can be linked to individuals and must be treated as sensitive personal data under many jurisdictions and institutional policies.

## What this repository contains

- Source code, configuration files, and documentation.
- Automated tests that use **synthetic** images only.
- No subject fingerprint data by default.

## What must stay local

Unless you have **explicit written permission** to publish:

- `data/raw/` and `data/processed/` fingerprint images
- Model checkpoints trained on private biometric corpora
- Generated samples derived from non-public prints
- Metadata that could identify subjects (names, IDs, capture dates tied to individuals)

The root `.gitignore` excludes these paths to reduce accidental commits.

## Responsible use

1. **Consent and authorization** — use only datasets you are permitted to use for research and public code release.
2. **Minimize exposure** — prefer aggregate metrics and anonymized figures in public write-ups.
3. **No re-identification claims** — synthesized aged prints must not be presented as ground-truth predictions of how a specific person's finger will age.
4. **Evaluation honesty** — report limitations of approximate minutiae and SIFT metrics; do not imply forensic certification.
5. **Non-redistribution** — if a dataset was provided under academic or institutional terms, assume it cannot be published unless explicitly allowed.

## Synthetic and sample data

`data/samples/` may hold synthetic or permission-safe images for illustration. Label any public figure clearly if it is **not** from the private evaluation set.

## Security practices

- Do not store dataset paths or credentials in committed configs.
- Use local experiment directories; avoid syncing checkpoints to public remotes without review.
- Rotate access if a machine with local biometric copies is shared or imaged.

## Compliance

Follow applicable IRB, ethics board, or data-protection requirements when human-derived biometrics are involved. When in doubt, treat fingerprint images as **non-publishable** and keep analysis entirely offline.
