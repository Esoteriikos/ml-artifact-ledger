"""Quickstart: train, snapshot, change one config key, retrain, snapshot, diff, checkout.

Run from the repo root:

    uv run --group examples python examples/quickstart.py

Everything happens inside examples/quickstart_run/ (created fresh each run).
Data is scikit-learn's bundled digits dataset (1797 rows, 64 features), written
to CSV so the ledger sees real files. The model is a small random forest.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import joblib
import yaml
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import ledger

RUN_DIR = Path(__file__).resolve().parent / "quickstart_run"


def say(text: str = "") -> None:
    print(text, flush=True)


def cli(*args: str) -> None:
    """Run the `ledger` CLI inside RUN_DIR and echo its output."""
    say(f"$ ledger {' '.join(args)}")
    subprocess.run([sys.executable, "-m", "ledger.cli", *args], cwd=RUN_DIR, check=True)
    say()


def write_dataset() -> None:
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=0
    )
    (RUN_DIR / "data").mkdir()
    for name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        with open(RUN_DIR / "data" / f"{name}.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([f"px{i}" for i in range(x.shape[1])] + ["label"])
            for row, label in zip(x, y, strict=True):
                writer.writerow([int(v) for v in row] + [int(label)])


def load_split(name: str) -> tuple[list[list[int]], list[int]]:
    with open(RUN_DIR / "data" / f"{name}.csv", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    return [[int(v) for v in r[:-1]] for r in rows], [int(r[-1]) for r in rows]


def train(config: dict) -> float:
    x_train, y_train = load_split("train")
    x_test, y_test = load_split("test")
    clf = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        random_state=config["seed"],
    )
    clf.fit(x_train, y_train)
    (RUN_DIR / "model").mkdir(exist_ok=True)
    joblib.dump(clf, RUN_DIR / "model" / "forest.joblib")
    return float(clf.score(x_test, y_test))


def main() -> None:
    t0 = time.time()
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    RUN_DIR.mkdir()
    write_dataset()

    config = {"seed": 0, "model": {"n_estimators": 50, "max_depth": 4}}
    cfg_path = RUN_DIR / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))

    led = ledger.init(RUN_DIR)

    acc = train(config)
    say(f"trained baseline: test accuracy {acc:.3f}")
    first = led.snapshot(
        data="data",
        model="model",
        config="config.yaml",
        tags=["baseline"],
        message=f"accuracy={acc:.3f}",
    )
    say(f"snapshot {first[:12]} (baseline)\n")

    # Change exactly one config key, retrain, snapshot again.
    config["model"]["max_depth"] = 12
    cfg_path.write_text(
        "# deeper trees\n" + yaml.safe_dump(config, sort_keys=False)  # comment + same keys
    )
    acc2 = train(config)
    say(f"trained deeper: test accuracy {acc2:.3f}")
    second = led.snapshot(
        data="data",
        model="model",
        config="config.yaml",
        tags=["deeper"],
        message=f"accuracy={acc2:.3f}",
    )
    say(f"snapshot {second[:12]} (deeper)\n")

    cli("log")
    cli("diff", "baseline", "deeper")

    # The structured diff as Python, for scripts.
    keys = led.diff(first, second)["config"]["keys"]
    say(f"config keys changed: {[(k['op'], k['key'], k['old'], k['new']) for k in keys]}\n")

    # Restore the baseline model and config in place. Files that differ need --force.
    cli("checkout", "baseline", "--force")
    restored = led.snapshot(data="data", model="model", config="config.yaml")
    same = led.get(restored).axes["model"].hash == led.get(first).axes["model"].hash
    say(f"model after checkout matches baseline snapshot: {same}")
    say(f"done in {time.time() - t0:.1f}s; ledger at {led.dir}")


if __name__ == "__main__":
    main()
