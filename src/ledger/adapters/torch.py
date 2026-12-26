"""PyTorch modules, stored as safetensors.

safetensors files hold tensors and nothing else, so loading one runs no code, and
`ledger verify` can compare them tensor by tensor.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from ledger.adapters import record


def save(module: torch.nn.Module, path: Path | str) -> Path:
    """Write a module's parameters and buffers. Weights shared by layers are kept once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_model(module, str(path))
    return path


def load(module: torch.nn.Module, path: Path | str) -> torch.nn.Module:
    """Fill a module of the same shape. Raises if a tensor is missing or left over."""
    load_model(module, str(path), strict=True)
    return module


def snapshot(
    module: torch.nn.Module,
    path: Path | str,
    data: Path | str | None = None,
    config: Path | str | None = None,
    tags: Iterable[str] | None = None,
    message: str | None = None,
) -> str:
    """Save a module and record it together with its data and config."""
    file = save(module, path).resolve()
    return record(file.parent, file, data, config, tags, message)
