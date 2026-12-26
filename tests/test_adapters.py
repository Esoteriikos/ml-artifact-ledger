"""The adapters against the real libraries. CI has all of them; elsewhere some are skipped."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ledger.api import Ledger
from ledger.compare import compare_file


def need(name: str):
    """Import a library, or skip. In the CI job that installs them all, never skip."""
    if os.environ.get("LEDGER_TEST_ADAPTERS"):
        return __import__(name)
    return pytest.importorskip(name)


@pytest.fixture
def led(tmp_path: Path) -> Ledger:
    (tmp_path / "train.csv").write_text("1,2\n3,4\n")
    return Ledger.init(tmp_path)


# ----- scikit-learn ---------------------------------------------------------------


def _estimators() -> dict:
    need("sklearn")
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return {
        "pipeline": lambda s: make_pipeline(StandardScaler(with_std=s == 0), LogisticRegression()),
        "forest": lambda s: RandomForestClassifier(5, random_state=s),
        "boosting": lambda s: GradientBoostingClassifier(
            n_estimators=5, subsample=0.5, random_state=s
        ),
        "histogram": lambda s: HistGradientBoostingClassifier(
            max_iter=5, max_features=0.5, random_state=s
        ),
        "network": lambda s: MLPClassifier((8,), max_iter=5, random_state=s),
        "svm": lambda s: SVC(C=1 + s),
    }


@pytest.mark.filterwarnings("ignore:Stochastic Optimizer")
@pytest.mark.parametrize("name", ["pipeline", "forest", "boosting", "histogram", "network", "svm"])
def test_sklearn_state_tells_models_apart(tmp_path: Path, name: str) -> None:
    make = _estimators()[name]
    from sklearn.datasets import load_iris

    from ledger.adapters import sklearn as adapter

    x, y = load_iris(return_X_y=True)
    y = np.array(["setosa", "versicolor", "virginica"])[y]
    first = adapter.save(make(0).fit(x, y), tmp_path / "first")
    again = adapter.save(make(0).fit(x, y), tmp_path / "again")
    other = adapter.save(make(1).fit(x, y), tmp_path / "other")
    states = [p / "state.npz" for p in (first, again, other)]
    assert compare_file("m", states[0], [states[1]]).outcome == "identical"
    assert compare_file("m", states[0], [states[2]], rtol=1e-6).outcome == "different"
    np.testing.assert_array_equal(adapter.load(first).predict(x), make(0).fit(x, y).predict(x))


def test_sklearn_state_holds_what_predictions_depend_on(tmp_path: Path) -> None:
    """Change one split of one tree: the numbers must show it."""
    make = _estimators()["forest"]
    from sklearn.datasets import load_iris

    from ledger.adapters import sklearn as adapter

    model = make(0).fit(*load_iris(return_X_y=True))
    before, _ = adapter.state(model)
    before = {k: v.copy() for k, v in before.items()}
    model.estimators_[3].tree_.threshold[0] += 0.5
    after, _ = adapter.state(model)
    changed = [k for k in before if not np.array_equal(before[k], after[k])]
    assert changed == ["estimators_[3].tree_.nodes.threshold"]


def test_sklearn_snapshot_and_parameter_diff(led: Ledger) -> None:
    make = _estimators()["pipeline"]
    from sklearn.datasets import load_iris

    from ledger.adapters import sklearn as adapter

    x, y = load_iris(return_X_y=True)
    ids = [
        adapter.snapshot(make(s).fit(x, y), led.root / "model", data="train.csv") for s in (0, 1)
    ]
    keys = {k["key"]: k for k in led.diff(*ids)["config"]["keys"]}
    assert "params.standardscaler__with_std" in keys


# ----- PyTorch ---------------------------------------------------------------------


def test_torch_round_trip_with_shared_weights(led: Ledger) -> None:
    torch = need("torch")
    need("safetensors")
    from ledger.adapters import torch as adapter

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(10, 4)
            self.norm = torch.nn.BatchNorm1d(4)
            self.out = torch.nn.Linear(4, 10, bias=False)
            self.out.weight = self.embed.weight

        def forward(self, x):
            return self.out(self.norm(self.embed(x)))

    torch.manual_seed(0)
    model = Tied()
    model(torch.arange(10))  # moves the running statistics, which are buffers
    path = led.root / "weights" / "m.safetensors"
    first = adapter.snapshot(model, path, data=led.root / "train.csv", tags=["a"])
    torch.manual_seed(1)
    fresh = adapter.load(Tied(), path)
    assert all(
        torch.equal(a, b)
        for a, b in zip(model.state_dict().values(), fresh.state_dict().values(), strict=True)
    )
    with torch.no_grad():
        model.embed.weight[0, 0] += 1e-3
    second = adapter.snapshot(model, path)
    led.checkout(first, into=led.root / "old", axes=["model"])
    result = compare_file("m", led.root / "old" / "weights" / "m.safetensors", [path], rtol=1e-5)
    assert first != second and result.outcome == "different"


# ----- Hugging Face ----------------------------------------------------------------


def test_huggingface_trainer_records_every_checkpoint(led: Ledger) -> None:
    torch = need("torch")
    need("transformers")
    need("accelerate")
    from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

    from ledger.adapters.huggingface import LedgerCallback

    def train(lr: float, out: str) -> list[str]:
        torch.manual_seed(0)
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=16, n_positions=8, n_embd=8, n_layer=1, n_head=1)
        )
        rows = [{"input_ids": torch.arange(8), "labels": torch.arange(8)}] * 8
        callback = LedgerCallback(data=led.root / "train.csv", tags=[out])
        args = TrainingArguments(
            output_dir=str(led.root / "out" / out),
            max_steps=4,
            save_steps=2,
            per_device_train_batch_size=2,
            learning_rate=lr,
            report_to=[],
            use_cpu=True,
            hub_token="hf_not_a_real_token",
        )
        Trainer(model=model, args=args, train_dataset=rows, callbacks=[callback]).train()
        return callback.snapshots

    first, second = train(0.001, "one"), train(0.01, "two")
    assert len(first) == 2 and led.get("step-4").id == second[1]
    keys = {k["key"]: k for k in led.diff(first[1], second[1])["config"]["keys"]}
    assert keys["training_args.learning_rate"]["new"] == 0.01
    assert not any(k.startswith("model.") for k in keys)
    config = led.entries(first[0], "config")[0]
    assert b"hf_not_a_real_token" not in led.read_bytes(config.hash)
    weights = [e for e in led.entries(first[0], "model") if e.path.endswith(".safetensors")]
    assert weights
    report = led.checkout(first[0], into=led.root / "back", axes=["model"])
    folder = led.root / "back" / "out" / "one" / "checkpoint-2"
    assert report.restored and GPT2LMHeadModel.from_pretrained(folder).config.n_embd == 8


# ----- Hydra ------------------------------------------------------------------------

APP = """
import pathlib
import hydra
from hydra.core.hydra_config import HydraConfig

@hydra.main(version_base=None, config_path=".", config_name="app")
def main(cfg):
    if cfg.lr > 1:
        raise ValueError("diverged")
    out = pathlib.Path(HydraConfig.get().runtime.output_dir)
    (out / "model.txt").write_text(str(cfg.lr * 2))

main()
"""
APP_CONFIG = """
lr: 0.1
depth: 3
hydra:
  callbacks:
    ledger:
      _target_: ledger.adapters.hydra.LedgerCallback
      model: model.txt
      data: train.csv
      tags: [sweep]
"""


def test_hydra_sweep_records_one_snapshot_per_finished_job(led: Ledger) -> None:
    need("hydra")
    (led.root / "app.py").write_text(APP)
    (led.root / "app.yaml").write_text(APP_CONFIG)
    done = subprocess.run(
        [sys.executable, "app.py", "--multirun", "lr=0.1,0.2,5"],
        cwd=led.root,
        capture_output=True,
        text=True,
    )
    assert "diverged" in done.stdout + done.stderr
    snaps = led.log()
    assert [s.message for s in snaps] == ["lr=0.2", "lr=0.1"], done.stderr
    keys = led.diff(snaps[1].id, snaps[0].id)["config"]["keys"]
    assert [(k["key"], k["old"], k["new"]) for k in keys] == [("lr", 0.1, 0.2)]
    (schema,) = led.schema("multirun/*/config.yaml").values()
    assert schema.versions == 2 and schema.tuned() == ["lr"] and schema.constant() == ["depth"]
    assert json.dumps(schema.to_dict())
