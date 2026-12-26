"""Hugging Face ``Trainer``: record every checkpoint it saves.

from ledger.adapters.huggingface import LedgerCallback

trainer = Trainer(..., callbacks=[LedgerCallback(data="data/train.jsonl")])
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from ledger.adapters import record

CONFIG_NAME = "training_config.json"


class LedgerCallback(TrainerCallback):
    """Snapshots each checkpoint with the data it was trained on and its settings.

    The settings are written to ``<output_dir>/training_config.json`` and hold the
    training arguments and the model's own config. Tokens in them are masked by
    ``TrainingArguments.to_dict``. Snapshot ids end up in ``self.snapshots``.
    """

    def __init__(self, data: Path | str | None = None, tags: Iterable[str] = ()) -> None:
        self.data = data
        self.tags = list(tags)
        self.snapshots: list[str] = []

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not state.is_world_process_zero:
            return
        out = Path(args.output_dir).resolve()
        config = {"training_args": args.to_dict()}
        model_config = getattr(kwargs.get("model"), "config", None)
        if hasattr(model_config, "to_dict"):
            config["model"] = model_config.to_dict()
        file = out / CONFIG_NAME
        file.write_text(json.dumps(config, indent=2, sort_keys=True, default=str), "utf-8")
        self.snapshots.append(
            record(
                near=out,
                model=out / f"checkpoint-{state.global_step}",
                data=self.data,
                config=file,
                tags=[*self.tags, f"step-{state.global_step}"],
                message=None,
            )
        )
