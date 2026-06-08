"""Batch inference: translate all images in a folder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fingerprint_aging.data.transforms import build_eval_transforms
from fingerprint_aging.evaluation.common import IMAGE_EXTENSIONS, list_images
from fingerprint_aging.models.cyclegan import CycleGAN
from fingerprint_aging.training.checkpoints import load_checkpoint
from fingerprint_aging.utils.device import resolve_device

logger = logging.getLogger(__name__)

Direction = Literal["young_to_aged", "aged_to_young"]


def _collate_inference_batch(
    batch: list[tuple[torch.Tensor, Path]],
) -> tuple[torch.Tensor, list[Path]]:
    tensors = torch.stack([item[0] for item in batch], dim=0)
    paths = [item[1] for item in batch]
    return tensors, paths


class _InferenceImageDataset(Dataset):
    def __init__(self, paths: list[Path], channels: int, image_size: int) -> None:
        self.paths = paths
        self.channels = channels
        self.transform = build_eval_transforms(image_size=image_size, channels=channels)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, Path]:
        path = self.paths[index]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("L" if self.channels == 1 else "RGB")
            tensor = self.transform(im)
        return tensor, path


def _model_config_from_checkpoint(payload: dict) -> dict:
    cfg = payload.get("model_config")
    if isinstance(cfg, dict):
        return cfg
    extra = payload.get("extra") or {}
    if isinstance(extra, dict):
        nested = extra.get("model_config")
        if isinstance(nested, dict):
            return nested
    return {}


def _build_model_from_config(cfg: dict) -> CycleGAN:
    return CycleGAN(
        in_channels=int(cfg.get("in_channels", 1)),
        ngf=int(cfg.get("ngf", 64)),
        ndf=int(cfg.get("ndf", 64)),
        norm=cfg.get("norm", "instance"),  # type: ignore[arg-type]
        generator_arch=str(cfg.get("generator_arch", "unet")),
        discriminator_arch=str(cfg.get("discriminator_arch", "patchgan")),
    )


def _tensor_to_pil(tensor: torch.Tensor, channels: int) -> Image.Image:
    arr = tensor.detach().cpu().clamp(-1.0, 1.0)
    arr = ((arr + 1.0) * 127.5).byte().squeeze(0)
    if channels == 1:
        return Image.fromarray(arr.numpy(), mode="L")
    return Image.fromarray(arr.permute(1, 2, 0).numpy(), mode="RGB")


def translate_folder(
    *,
    checkpoint: Path,
    input_dir: Path,
    output_dir: Path,
    direction: Direction,
    device: str = "cpu",
    batch_size: int = 4,
    image_size: int | None = None,
    channels: int | None = None,
) -> int:
    """
    Run translation on every image in ``input_dir`` and write PNGs to ``output_dir``.

    Returns the number of images written.
    """
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = list_images(input_dir)
    if not paths:
        msg = f"No images found in {input_dir}"
        raise ValueError(msg)

    dev = resolve_device(device)
    payload = torch.load(checkpoint, map_location=dev, weights_only=False)
    cfg = _model_config_from_checkpoint(payload)
    model = _build_model_from_config(cfg).to(dev)
    load_checkpoint(checkpoint, model=model, map_location=dev)
    model.eval()

    ch = int(channels or cfg.get("in_channels", 1))
    size = int(image_size or cfg.get("image_size", 256))
    dataset = _InferenceImageDataset(paths, channels=ch, image_size=size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_inference_batch,
    )

    written = 0
    with torch.no_grad():
        for batch, batch_paths in tqdm(loader, desc=f"translate ({direction})"):
            batch = batch.to(dev)
            if direction == "young_to_aged":
                out = model.translate_young_to_aged(batch)
            else:
                out = model.translate_aged_to_young(batch)
            for i in range(out.size(0)):
                out_path = output_dir / f"{batch_paths[i].stem}.png"
                _tensor_to_pil(out[i], ch).save(out_path)
                written += 1
    logger.info("Wrote %s images to %s", written, output_dir)
    return written
