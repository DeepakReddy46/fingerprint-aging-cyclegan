"""YAML-backed configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetSettings:
    """Settings for raw → processed preparation and PyTorch loading."""

    root_dir: str
    young_dir: str
    aged_dir: str
    raw_young_dir: str
    raw_aged_dir: str
    image_size: int
    channels: int
    num_workers: int
    train_ratio: float
    val_ratio: float
    seed: int
    augment_train: bool
    extensions: tuple[str, ...]

    @staticmethod
    def from_mapping(data: dict[str, Any]) -> DatasetSettings:
        block = data.get("data") or {}
        exts = block.get("extensions") or [".png", ".jpg", ".jpeg"]
        if isinstance(exts, str):
            exts = [exts]
        normalized = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts)
        return DatasetSettings(
            root_dir=str(block["root_dir"]),
            young_dir=str(block["young_dir"]),
            aged_dir=str(block["aged_dir"]),
            raw_young_dir=str(block["raw_young_dir"]),
            raw_aged_dir=str(block["raw_aged_dir"]),
            image_size=int(block["image_size"]),
            channels=int(block["channels"]),
            num_workers=int(block["num_workers"]),
            train_ratio=float(block["train_ratio"]),
            val_ratio=float(block["val_ratio"]),
            seed=int(block.get("seed", 42)),
            augment_train=bool(block.get("augment_train", False)),
            extensions=normalized,
        )


def load_yaml_mapping(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        msg = f"Expected mapping at root of YAML, got {type(loaded).__name__}"
        raise ValueError(msg)
    return loaded


def load_dataset_settings(path: Path | str) -> DatasetSettings:
    return DatasetSettings.from_mapping(load_yaml_mapping(path))


def _parse_norm(value: str) -> str:
    mapping = {
        "instance_norm": "instance",
        "instance": "instance",
        "batch_norm": "batch",
        "batch": "batch",
        "none": "none",
    }
    key = value.strip().lower()
    if key not in mapping:
        msg = f"Unsupported normalization: {value}"
        raise ValueError(msg)
    return mapping[key]


@dataclass(frozen=True)
class TrainSettings:
    """CycleGAN training configuration."""

    project_name: str
    seed: int
    device: str
    young_dir: str
    aged_dir: str
    image_size: int
    channels: int
    num_workers: int
    augment_train: bool
    epochs: int
    batch_size: int
    learning_rate: float
    beta1: float
    beta2: float
    lambda_cycle: float
    lambda_identity: float
    checkpoint_interval: int
    sample_interval: int
    generator_arch: str
    discriminator_arch: str
    normalization: str
    ngf: int
    ndf: int
    output_dir: str
    save_samples: bool
    save_checkpoints: bool

    @staticmethod
    def from_mapping(data: dict[str, Any]) -> TrainSettings:
        project = data.get("project") or {}
        dblock = data.get("data") or {}
        tblock = data.get("training") or {}
        mblock = data.get("model") or {}
        lblock = data.get("logging") or {}
        return TrainSettings(
            project_name=str(project.get("name", "fingerprint-aging-cyclegan")),
            seed=int(project.get("seed", 42)),
            device=str(project.get("device", "cuda")),
            young_dir=str(dblock["young_dir"]),
            aged_dir=str(dblock["aged_dir"]),
            image_size=int(dblock["image_size"]),
            channels=int(dblock["channels"]),
            num_workers=int(dblock.get("num_workers", 4)),
            augment_train=bool(dblock.get("augment_train", False)),
            epochs=int(tblock["epochs"]),
            batch_size=int(tblock["batch_size"]),
            learning_rate=float(tblock["learning_rate"]),
            beta1=float(tblock["beta1"]),
            beta2=float(tblock["beta2"]),
            lambda_cycle=float(tblock["lambda_cycle"]),
            lambda_identity=float(tblock["lambda_identity"]),
            checkpoint_interval=int(tblock["checkpoint_interval"]),
            sample_interval=int(tblock["sample_interval"]),
            generator_arch=str(mblock.get("generator", "unet")),
            discriminator_arch=str(mblock.get("discriminator", "patchgan")),
            normalization=_parse_norm(str(mblock.get("normalization", "instance_norm"))),
            ngf=int(mblock.get("ngf", 64)),
            ndf=int(mblock.get("ndf", 64)),
            output_dir=str(lblock["output_dir"]),
            save_samples=bool(lblock.get("save_samples", True)),
            save_checkpoints=bool(lblock.get("save_checkpoints", True)),
        )


def load_train_settings(path: Path | str) -> TrainSettings:
    return TrainSettings.from_mapping(load_yaml_mapping(path))


@dataclass(frozen=True)
class EvaluationSettings:
    """Metric computation defaults and output directories."""

    ssim_data_range: float
    sift_max_features: int
    sift_match_ratio_threshold: float
    minutiae_note: str
    metrics_dir: str
    figures_dir: str

    @staticmethod
    def from_mapping(data: dict[str, Any]) -> EvaluationSettings:
        ev = data.get("evaluation") or {}
        ssim = ev.get("ssim") or {}
        sift = ev.get("sift") or {}
        minutiae = ev.get("minutiae") or {}
        out = data.get("output") or {}
        note = minutiae.get("note", "")
        if isinstance(note, str):
            note = note.strip()
        else:
            note = str(note)
        return EvaluationSettings(
            ssim_data_range=float(ssim.get("data_range", 1.0)),
            sift_max_features=int(sift.get("max_features", 500)),
            sift_match_ratio_threshold=float(sift.get("match_ratio_threshold", 0.75)),
            minutiae_note=note,
            metrics_dir=str(out.get("metrics_dir", "results/metrics")),
            figures_dir=str(out.get("figures_dir", "results/figures")),
        )


def load_evaluation_settings(path: Path | str) -> EvaluationSettings:
    return EvaluationSettings.from_mapping(load_yaml_mapping(path))
