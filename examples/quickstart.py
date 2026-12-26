"""Record two training runs, see what changed, prove one can be rebuilt, catch one that cannot.

    uv run --group examples python examples/quickstart.py
    uv run --group examples python examples/quickstart.py --container   # rebuild in Docker

Works in examples/quickstart_run/, made fresh each time. The data is scikit-learn's copy
of the UCI handwritten digits (1,797 images of 8 x 8 pixels).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

import ledger

HERE = Path(__file__).resolve().parent
RUN = HERE / "quickstart_run"
INPUTS = "--data data --config config.yaml --code train.py --model model"
CONFIG = "seed: 0\nmodel:\n  n_estimators: 50\n  max_depth: {depth}\n"
REBUILD = "" if "--container" in sys.argv else " --here"


def sh(command: str, expect: int = 0, **env: str) -> None:
    """Show a command, run it in the project folder, and check how it ends."""
    shown = " ".join(f"{k}={v}" for k, v in env.items())
    print(f"$ {shown + ' ' if shown else ''}{command}", flush=True)
    args = [sys.executable, "-m", "ledger.cli", *command.split()[1:]]
    code = subprocess.run(args, cwd=RUN, env=os.environ | env).returncode
    if code != expect:
        sys.exit(f"expected exit code {expect}, got {code}")
    print(flush=True)


def main() -> None:
    shutil.rmtree(RUN, ignore_errors=True)
    (RUN / "data").mkdir(parents=True)
    digits = load_digits()
    rows = np.column_stack([digits.data, digits.target]).astype(int)
    rows = np.random.default_rng(0).permutation(rows)
    np.savetxt(RUN / "data" / "train.csv", rows[:1350], fmt="%d", delimiter=",")
    np.savetxt(RUN / "data" / "test.csv", rows[1350:], fmt="%d", delimiter=",")
    shutil.copy(HERE / "train.py", RUN)
    config = RUN / "config.yaml"

    # Two runs that differ in one setting. The second file also gains a comment.
    sh("ledger init")
    config.write_text(CONFIG.format(depth=4))
    sh(f"ledger run {INPUTS} -t baseline -- python train.py")
    config.write_text("# deeper trees\n" + CONFIG.format(depth=12))
    sh(f"ledger run {INPUTS} -t deeper -- python train.py")
    sh("ledger diff baseline deeper")

    # Rebuild the first model from nothing but what was recorded.
    sh(f"ledger verify baseline{REBUILD}")

    # A variable left over in the shell overrides the config. The record says depth 12,
    # the model has depth 3, and everything looks fine until someone tries to rebuild it.
    sh(f"ledger run {INPUTS} -t leftover -- python train.py", MAX_DEPTH="3")
    sh(f"ledger verify leftover{REBUILD}", expect=1)

    # Back to the first model.
    sh("ledger checkout baseline --force")
    led = ledger.Ledger.find(RUN)
    restored = led.get(led.snapshot(data="data", model="model", config="config.yaml"))
    same = restored.axes["model"].hash == led.get("baseline").axes["model"].hash
    print(f"model on disk is the baseline again: {same}")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
