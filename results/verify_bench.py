"""Which comparison tells an honest snapshot from a wrong one?

A small network is trained many times. For an honest snapshot the recorded weights come
from the recorded settings and data. For a wrong one, something was changed that the
snapshot does not say: a setting, a row of data, or the weights afterwards. Each policy
sees the recorded weights and some rebuilds, and either accepts or does not.

Three kinds of training are used:
  repeatable    same settings, same bytes
  thread order  gradients are added up in the order threads finish, so rounding differs
  unseeded      the shuffling of the rows is not recorded

    uv run python results/verify_bench.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ledger.api import Ledger
from ledger.compare import compare_file

BASE = {"lr": 0.2, "epochs": 15, "decay": 1e-4, "seed": 0}
POOL = ThreadPoolExecutor(4)

# name -> (recorded settings differ from the real ones by, data changed, weights changed)
CHANGES = {
    "learning rate +10%": ({"lr": 0.22}, None, None),
    "learning rate +1%": ({"lr": 0.202}, None, None),
    "one epoch more": ({"epochs": 16}, None, None),
    "weight decay x10": ({"decay": 1e-3}, None, None),
    "other seed for the first weights": ({"seed": 1}, None, None),
    "1% of labels changed": ({}, 0.01, None),
    "one label changed": ({}, 0, None),
    "one weight +0.01 afterwards": ({}, None, 0.01),
}


def dataset(labels_changed: float | None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(800, 12)).astype("f4")
    y = np.argmax(x @ rng.normal(size=(12, 4)) + 0.5 * rng.normal(size=(800, 4)), axis=1)
    if labels_changed is not None:
        n = max(1, int(labels_changed * len(y)))
        y[:n] = (y[:n] + 1) % 4
    return x, y


def train(kind: str, settings: dict, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    first = np.random.default_rng(settings["seed"])
    order = np.random.default_rng(None if kind == "unseeded" else settings["seed"])
    w1 = (first.normal(size=(12, 24)) * 0.3).astype("f4")
    w2 = (first.normal(size=(24, 4)) * 0.3).astype("f4")
    target = np.eye(4, dtype="f4")[y]
    lr, decay = np.float32(settings["lr"]), np.float32(settings["decay"])

    def gradient(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(x[rows] @ w1)
        scores = np.exp(hidden @ w2)
        error = scores / scores.sum(1, keepdims=True) - target[rows]
        return x[rows].T @ ((error @ w2.T) * (1 - hidden**2)), hidden.T @ error

    for _ in range(settings["epochs"]):
        for batch in np.split(order.permutation(len(x)), 10):
            parts = np.split(batch, 8)
            if kind == "thread order":
                jobs = [POOL.submit(gradient, p) for p in parts]
                grads = [j.result() for j in as_completed(jobs)]
            else:
                grads = [gradient(p) for p in parts]
            g1, g2 = np.zeros_like(w1), np.zeros_like(w2)
            for a, b in grads:
                g1 += a
                g2 += b
            w1 = w1 - lr * (g1 / np.float32(len(batch)) + decay * w1)
            w2 = w2 - lr * (g2 / np.float32(len(batch)) + decay * w2)
    return {"w1": w1, "w2": w2}


POLICIES = {
    "same bytes": {"n": 1, "strict": True},
    "within 1e-6": {"n": 1, "rtol": 1e-6},
    "within 1e-3": {"n": 1, "rtol": 1e-3},
    "within 1e-1": {"n": 1, "rtol": 1e-1},
    "spread of 3 rebuilds": {"n": 3},
    "spread of 5 rebuilds": {"n": 5},
}


def judge(policy: dict, recorded: Path, rebuilt: list[Path]) -> str:
    if policy.get("strict"):
        return "accept" if recorded.read_bytes() == rebuilt[0].read_bytes() else "reject"
    result = compare_file("model", recorded, rebuilt[: policy["n"]], rtol=policy.get("rtol"))
    return {"identical": "accept", "equivalent": "accept", "inconclusive": "unsure"}.get(
        result.outcome, "reject"
    )


SCRIPT = """
import json, pathlib
import numpy as np
cfg = json.loads(pathlib.Path("config.json").read_text())
table = np.loadtxt("data.csv", delimiter=",")
w = np.random.default_rng(cfg["seed"]).normal(size=table.shape[1] - 1)
for _ in range(cfg["steps"]):
    x, y = table[:, :-1], table[:, -1]
    w -= cfg["lr"] * x.T @ (x @ w - y) / len(y)
np.savez("model.npz", w=w)
"""


def in_container() -> dict:
    """Time `ledger verify` from start to end, in a container with the recorded packages."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(0)
        np.savetxt(root / "data.csv", rng.normal(size=(2000, 9)), delimiter=",")
        (root / "config.json").write_text(json.dumps({"seed": 0, "steps": 200, "lr": 0.1}))
        (root / "train.py").write_text(SCRIPT)
        led = Ledger.init(root)
        inputs = {"data": "data.csv", "config": "config.json", "code": "train.py"}
        led.run(["python", "train.py"], "model.npz", **inputs)
        out = {"packages": len(led.get("HEAD").environment.packages)}
        for name in ("first_s", "image_cached_s"):
            start = time.perf_counter()
            out["verdict"] = led.verify("HEAD").verdict
            out[name] = round(time.perf_counter() - start, 1)
        led.close()
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trials", type=int, default=40, help="honest snapshots per kind")
    parser.add_argument("--wrong", type=int, default=10, help="snapshots per kind and change")
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("verify.json"))
    parser.add_argument("--container", action="store_true", help="also time it in Docker")
    args = parser.parse_args()
    started = time.perf_counter()
    report = {
        "command": f"python results/verify_bench.py --trials {args.trials} --wrong {args.wrong}",
        "machine": {"os": platform.platform(), "cpus": os.cpu_count(), "note": args.note},
        "numpy": np.__version__,
        "kinds": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)

        def write(name: str, weights: dict[str, np.ndarray]) -> Path:
            np.savez(folder / name, **weights)
            return folder / name

        x, y = dataset(None)
        for kind in ("repeatable", "thread order", "unseeded"):
            blank = {p: {"accept": 0, "reject": 0, "unsure": 0} for p in POLICIES}
            honest = {p: dict(v) for p, v in blank.items()}
            wrong = {c: {p: dict(v) for p, v in blank.items()} for c in CHANGES}
            different = set()

            def rebuilds(kind: str = kind) -> list[Path]:
                return [write(f"r{i}.npz", train(kind, BASE, x, y)) for i in range(5)]

            for _ in range(args.trials):
                recorded = write("m.npz", train(kind, BASE, x, y))
                different.add(recorded.read_bytes())
                again = rebuilds()
                for name, policy in POLICIES.items():
                    honest[name][judge(policy, recorded, again)] += 1
            for change, (settings, labels, weight) in CHANGES.items():
                data = dataset(labels)
                for _ in range(args.wrong):
                    weights = train(kind, BASE | settings, *data)
                    if weight:
                        weights["w1"][3, 5] += np.float32(weight)
                    recorded, again = write("m.npz", weights), rebuilds()
                    for name, policy in POLICIES.items():
                        wrong[change][name][judge(policy, recorded, again)] += 1
            report["kinds"][kind] = {
                "distinct_results_of_honest_runs": len(different),
                "honest": honest,
                "wrong": wrong,
            }
    if args.container:
        report["container"] = in_container()
        print("in a container:", report["container"])
    report["seconds"] = round(time.perf_counter() - started, 1)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for kind, r in report["kinds"].items():
        print(
            f"\n{kind}: {r['distinct_results_of_honest_runs']} different results in {args.trials}"
        )
        print(f"  {'policy':<22} honest accepted   wrong accepted   unsure (honest/wrong)")
        for p in POLICIES:
            h = r["honest"][p]
            w = {k: sum(c[p][k] for c in r["wrong"].values()) for k in ("accept", "unsure")}
            total = args.wrong * len(CHANGES)
            print(
                f"  {p:<22} {h['accept']:>4}/{args.trials:<10} {w['accept']:>5}/{total:<10} "
                f"{h['unsure']}/{w['unsure']}"
            )
    print(f"\n{report['seconds']} s")


if __name__ == "__main__":
    main()
