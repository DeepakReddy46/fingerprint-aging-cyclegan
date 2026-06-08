"""CycleGAN training loop."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader

from fingerprint_aging.data.dataset import FingerprintDomainDataset
from fingerprint_aging.data.transforms import build_eval_transforms, build_train_transforms
from fingerprint_aging.losses import (
    cycle_consistency_loss,
    discriminator_adversarial_loss,
    generator_adversarial_loss,
    identity_loss,
)
from fingerprint_aging.models.cyclegan import CycleGAN
from fingerprint_aging.training.callbacks import LossCsvLogger
from fingerprint_aging.training.checkpoints import save_checkpoint
from fingerprint_aging.utils.config import TrainSettings
from fingerprint_aging.utils.device import resolve_device
from fingerprint_aging.utils.seed import set_seed
from fingerprint_aging.visualization.plot_samples import save_translation_grid

logger = logging.getLogger(__name__)


@dataclass
class StepLosses:
    loss_g: float
    loss_d: float
    loss_g_ya: float
    loss_g_ay: float
    loss_cycle: float
    loss_identity: float
    loss_d_aged: float
    loss_d_young: float


class CycleGANTrainer:
    """Unpaired CycleGAN trainer with logging, checkpoints, and sample grids."""

    def __init__(self, settings: TrainSettings, *, cwd: Path | None = None) -> None:
        self.settings = settings
        self.cwd = cwd or Path.cwd()
        self.device = resolve_device(settings.device)
        set_seed(settings.seed)

        norm = settings.normalization  # type: ignore[arg-type]
        self.model = CycleGAN(
            in_channels=settings.channels,
            ngf=settings.ngf,
            ndf=settings.ndf,
            norm=norm,
            generator_arch=settings.generator_arch,
            discriminator_arch=settings.discriminator_arch,
        ).to(self.device)

        lr = settings.learning_rate
        betas = (settings.beta1, settings.beta2)
        self.optimizer_g = torch.optim.Adam(
            list(self.model.G_young_to_aged.parameters())
            + list(self.model.G_aged_to_young.parameters()),
            lr=lr,
            betas=betas,
        )
        self.optimizer_d = torch.optim.Adam(
            list(self.model.D_aged.parameters()) + list(self.model.D_young.parameters()),
            lr=lr,
            betas=betas,
        )

        self.output_dir = (self.cwd / settings.output_dir).resolve()
        self.logs_dir = self.output_dir / "logs"
        self.samples_dir = self.output_dir / "samples"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.loss_logger = LossCsvLogger(self.logs_dir / "losses.csv")
        self.global_step = 0

    def _build_loaders(self) -> tuple[DataLoader, DataLoader]:
        s = self.settings
        train_tfm = build_train_transforms(
            image_size=s.image_size,
            channels=s.channels,
            augment=s.augment_train,
        )
        young_root = (self.cwd / s.young_dir).resolve()
        aged_root = (self.cwd / s.aged_dir).resolve()
        young_ds = FingerprintDomainDataset(
            young_root,
            split="train",
            channels=s.channels,
            transform=train_tfm,
        )
        aged_ds = FingerprintDomainDataset(
            aged_root,
            split="train",
            channels=s.channels,
            transform=train_tfm,
        )
        loader_kwargs: dict = {
            "batch_size": s.batch_size,
            "shuffle": True,
            "drop_last": True,
            "num_workers": s.num_workers,
        }
        if s.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
        young_loader = DataLoader(young_ds, **loader_kwargs)
        aged_loader = DataLoader(aged_ds, **loader_kwargs)
        return young_loader, aged_loader

    def _paired_batches(
        self,
        young_loader: DataLoader,
        aged_loader: DataLoader,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Zip loaders, cycling the shorter domain each epoch."""
        aged_iter = cycle(iter(aged_loader))
        for young_batch in young_loader:
            aged_batch = next(aged_iter)
            yield young_batch, aged_batch

    def _train_step(self, young: torch.Tensor, aged: torch.Tensor) -> StepLosses:
        s = self.settings
        young = young.to(self.device, non_blocking=True)
        aged = aged.to(self.device, non_blocking=True)

        # --- Generators ---
        self.optimizer_g.zero_grad(set_to_none=True)
        outputs = self.model(young, aged)

        loss_g_ya = generator_adversarial_loss(self.model.D_aged(outputs.fake_aged))
        loss_g_ay = generator_adversarial_loss(self.model.D_young(outputs.fake_young))
        loss_cycle = cycle_consistency_loss(young, outputs.cycle_young, lambda_cycle=s.lambda_cycle) + (
            cycle_consistency_loss(aged, outputs.cycle_aged, lambda_cycle=s.lambda_cycle)
        )
        loss_identity = identity_loss(young, outputs.identity_young, lambda_identity=s.lambda_identity) + (
            identity_loss(aged, outputs.identity_aged, lambda_identity=s.lambda_identity)
        )
        loss_g = loss_g_ya + loss_g_ay + loss_cycle + loss_identity
        loss_g.backward()
        self.optimizer_g.step()

        # --- Discriminators (fake images detached) ---
        self.optimizer_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake_aged = self.model.G_young_to_aged(young)
            fake_young = self.model.G_aged_to_young(aged)
        loss_d_aged = discriminator_adversarial_loss(
            self.model.D_aged(aged),
            self.model.D_aged(fake_aged.detach()),
        )
        loss_d_young = discriminator_adversarial_loss(
            self.model.D_young(young),
            self.model.D_young(fake_young.detach()),
        )
        loss_d = loss_d_aged + loss_d_young
        loss_d.backward()
        self.optimizer_d.step()

        return StepLosses(
            loss_g=float(loss_g.item()),
            loss_d=float(loss_d.item()),
            loss_g_ya=float(loss_g_ya.item()),
            loss_g_ay=float(loss_g_ay.item()),
            loss_cycle=float(loss_cycle.item()),
            loss_identity=float(loss_identity.item()),
            loss_d_aged=float(loss_d_aged.item()),
            loss_d_young=float(loss_d_young.item()),
        )

    @torch.no_grad()
    def _save_samples(self, young_loader: DataLoader, aged_loader: DataLoader, epoch: int) -> None:
        young_batch = next(iter(young_loader)).to(self.device)
        aged_batch = next(iter(aged_loader)).to(self.device)
        outputs = self.model(young_batch, aged_batch)
        path = self.samples_dir / f"epoch_{epoch:04d}.png"
        save_translation_grid(
            path,
            young=young_batch,
            fake_aged=outputs.fake_aged,
            recon_young=outputs.cycle_young,
            aged=aged_batch,
            fake_young=outputs.fake_young,
            recon_aged=outputs.cycle_aged,
        )
        logger.info("Saved sample grid: %s", path)

    def _model_config_dict(self) -> dict[str, int | str]:
        s = self.settings
        return {
            "in_channels": s.channels,
            "ngf": s.ngf,
            "ndf": s.ndf,
            "norm": s.normalization,
            "generator_arch": s.generator_arch,
            "discriminator_arch": s.discriminator_arch,
            "image_size": s.image_size,
        }

    def _maybe_save_checkpoint(self, epoch: int) -> None:
        if not self.settings.save_checkpoints:
            return
        latest = self.checkpoints_dir / "latest.pt"
        save_checkpoint(
            latest,
            epoch=epoch,
            global_step=self.global_step,
            model=self.model,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            extra={"model_config": self._model_config_dict()},
        )
        if epoch % self.settings.checkpoint_interval == 0:
            numbered = self.checkpoints_dir / f"epoch_{epoch:04d}.pt"
            shutil.copy2(latest, numbered)
            logger.info("Saved checkpoint: %s", numbered)

    def train(self) -> None:
        """Run the full training schedule."""
        s = self.settings
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        young_loader, aged_loader = self._build_loaders()
        logger.info(
            "Training on %s | young batches=%s aged batches=%s device=%s",
            self.device,
            len(young_loader),
            len(aged_loader),
            self.device,
        )

        for epoch in range(1, s.epochs + 1):
            self.model.train()
            epoch_loss_g = 0.0
            epoch_loss_d = 0.0
            steps = 0
            for step, (young, aged) in enumerate(self._paired_batches(young_loader, aged_loader), start=1):
                losses = self._train_step(young, aged)
                self.global_step += 1
                steps += 1
                epoch_loss_g += losses.loss_g
                epoch_loss_d += losses.loss_d
                self.loss_logger.log(
                    {
                        "epoch": epoch,
                        "step": step,
                        **losses.__dict__,
                    }
                )

            logger.info(
                "Epoch %s/%s | loss_g=%.4f loss_d=%.4f steps=%s",
                epoch,
                s.epochs,
                epoch_loss_g / max(steps, 1),
                epoch_loss_d / max(steps, 1),
                steps,
            )

            if s.save_samples and epoch % s.sample_interval == 0:
                eval_young = DataLoader(
                    FingerprintDomainDataset(
                        (self.cwd / s.young_dir).resolve(),
                        split="train",
                        channels=s.channels,
                        transform=build_eval_transforms(
                            image_size=s.image_size,
                            channels=s.channels,
                        ),
                    ),
                    batch_size=s.batch_size,
                    shuffle=True,
                    drop_last=True,
                    num_workers=0,
                )
                eval_aged = DataLoader(
                    FingerprintDomainDataset(
                        (self.cwd / s.aged_dir).resolve(),
                        split="train",
                        channels=s.channels,
                        transform=build_eval_transforms(
                            image_size=s.image_size,
                            channels=s.channels,
                        ),
                    ),
                    batch_size=s.batch_size,
                    shuffle=True,
                    drop_last=True,
                    num_workers=0,
                )
                self.model.eval()
                self._save_samples(eval_young, eval_aged, epoch)
                self.model.train()

            self._maybe_save_checkpoint(epoch)
