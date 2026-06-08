"""Training callbacks: CSV loss logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class LossCsvLogger:
    """Append one row per training step to ``losses.csv``."""

    FIELDNAMES = [
        "epoch",
        "step",
        "loss_g",
        "loss_d",
        "loss_g_ya",
        "loss_g_ay",
        "loss_cycle",
        "loss_identity",
        "loss_d_aged",
        "loss_d_young",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.FIELDNAMES).writeheader()

    def log(self, row: dict[str, Any]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow({k: row.get(k, "") for k in self.FIELDNAMES})
