"""Hydra: record every job that finishes, one snapshot per job of a sweep.

In the config of the application::

    hydra:
      callbacks:
        ledger:
          _target_: ledger.adapters.hydra.LedgerCallback
          model: model.npz        # inside the job's output folder
          data: data/train.csv    # from where the application was started
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from hydra.core.utils import JobReturn, JobStatus
from hydra.experimental.callback import Callback
from omegaconf import DictConfig

from ledger.adapters import record

log = logging.getLogger(__name__)


class LedgerCallback(Callback):
    def __init__(self, model: str, data: str | None = None, tags: list[str] | None = None) -> None:
        self.model = model
        self.data = data
        self.tags = list(tags or [])

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        if job_return.status != JobStatus.COMPLETED:
            return
        hydra = config.hydra
        out = Path(hydra.runtime.output_dir).resolve()
        if hydra.output_subdir is None:
            raise ValueError("the ledger callback needs hydra.output_subdir to find the config")
        started_in = Path(hydra.runtime.cwd)
        snapshot_id = record(
            near=out,
            model=out / self.model,
            data=started_in / self.data if self.data else None,
            config=out / hydra.output_subdir / "config.yaml",
            tags=self.tags,
            message=hydra.job.override_dirname or None,
        )
        log.info("ledger snapshot %s", snapshot_id[:12])
