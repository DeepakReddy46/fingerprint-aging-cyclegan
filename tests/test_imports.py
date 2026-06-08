"""Smoke tests: package importability."""

from __future__ import annotations

import importlib


def test_import_package() -> None:
    pkg = importlib.import_module("fingerprint_aging")
    assert hasattr(pkg, "__version__")
    assert isinstance(pkg.__version__, str)


def test_import_subpackages() -> None:
    importlib.import_module("fingerprint_aging.data")
    importlib.import_module("fingerprint_aging.models")
    importlib.import_module("fingerprint_aging.losses")
    importlib.import_module("fingerprint_aging.training")
    importlib.import_module("fingerprint_aging.inference")
    importlib.import_module("fingerprint_aging.evaluation")
    importlib.import_module("fingerprint_aging.visualization")
    importlib.import_module("fingerprint_aging.utils")
