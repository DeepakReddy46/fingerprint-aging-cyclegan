"""Loss terms for adversarial, cycle, identity, and perceptual training."""

from fingerprint_aging.losses.adversarial import (
    discriminator_adversarial_loss,
    generator_adversarial_loss,
)
from fingerprint_aging.losses.cycle_consistency import cycle_consistency_loss
from fingerprint_aging.losses.identity import identity_loss
from fingerprint_aging.losses.perceptual import feature_matching_loss

__all__ = [
    "cycle_consistency_loss",
    "discriminator_adversarial_loss",
    "feature_matching_loss",
    "generator_adversarial_loss",
    "identity_loss",
]
