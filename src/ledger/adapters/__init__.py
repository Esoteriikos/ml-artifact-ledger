"""Record models from common frameworks without writing the glue yourself.

``ledger.adapters.sklearn``      save an estimator so that `ledger verify` can compare it
``ledger.adapters.torch``        the same for a PyTorch module, as safetensors
``ledger.adapters.huggingface``  a Trainer callback that records every checkpoint
``ledger.adapters.hydra``        a Hydra callback that records every job, sweeps included

Each needs its framework installed, and importing one does not import the others.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ledger.api import Ledger


def record(
    near: Path,
    model: Path,
    data: Path | str | None,
    config: Path | str | None,
    tags: Iterable[str] | None,
    message: str | None,
) -> str:
    """Snapshot ``model`` in the ledger whose folder contains ``near``."""
    led = Ledger.find(near)
    try:
        return led.snapshot(data=data, model=model, config=config, tags=tags, message=message)
    finally:
        led.close()
