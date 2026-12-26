"""Compare snapshot time and storage with DVC and git-lfs on the same files.

    uv run python results/compare_bench.py [--size-mib 1024] [--out results/compare.json]

Each tool gets a fresh directory holding the same content: one large random
file (data/big.bin), 200 small random files (data/small/*.bin, 16 KiB each) and
one config (config.yaml). Steps timed for each tool:

  v1       record everything the first time
  same     record again with nothing changed
  v2       record after a 1% contiguous change to big.bin, one small file
           rewritten and one config key changed
  restore  bring v1's files back

Storage is the size of the tool's own store after v1 and after v2 (.ledger/,
.dvc/cache/, .git/lfs/objects/). Wall-clock, single run, no warm-up, so the
numbers are indicative. Random data is the worst case for every tool.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import ledger
from ledger.api import Ledger

MIB = 1024 * 1024
SMALL_FILES = 200
SMALL_SIZE = 16 * 1024


def sh(cmd: list[str], cwd: Path, env: dict | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def timed(fn, *args):
    t = time.perf_counter()
    fn(*args)
    return round(time.perf_counter() - t, 2)


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def write_content(root: Path, size: int) -> None:
    rng = np.random.default_rng(1)
    (root / "data" / "small").mkdir(parents=True)
    with open(root / "data" / "big.bin", "wb") as fh:
        left = size
        while left:
            n = min(64 * MIB, left)
            fh.write(rng.integers(0, 256, n, dtype=np.uint8).tobytes())
            left -= n
    for i in range(SMALL_FILES):
        (root / "data" / "small" / f"{i:03d}.bin").write_bytes(
            rng.integers(0, 256, SMALL_SIZE, dtype=np.uint8).tobytes()
        )
    (root / "config.yaml").write_text("lr: 0.1\ndepth: 4\n")


def mutate(root: Path, size: int) -> None:
    rng = np.random.default_rng(2)
    with open(root / "data" / "big.bin", "r+b") as fh:
        fh.seek(size // 2)
        fh.write(rng.integers(0, 256, size // 100, dtype=np.uint8).tobytes())
    (root / "data" / "small" / "007.bin").write_bytes(
        rng.integers(0, 256, SMALL_SIZE, dtype=np.uint8).tobytes()
    )
    (root / "config.yaml").write_text("lr: 0.1\ndepth: 12\n")


def big_hash(root: Path) -> str:
    from ledger.store import hash_file

    return hash_file(root / "data" / "big.bin")


# ----- ledger -----------------------------------------------------------------


def run_ledger(root: Path, size: int) -> dict:
    led = Ledger.init(root)
    r: dict = {"tool": "ledger", "version": ledger.__version__}
    first_hash = big_hash(root)
    ids = {}

    def snap(tag: str) -> None:
        ids[tag] = led.snapshot(data="data", config="config.yaml", tags=[tag])

    r["v1_s"] = timed(snap, "v1")
    r["store_after_v1"] = dir_bytes(root / ".ledger")
    r["same_s"] = timed(snap, "same")
    mutate(root, size)
    r["v2_s"] = timed(snap, "v2")
    r["store_after_v2"] = dir_bytes(root / ".ledger")
    r["restore_s"] = timed(lambda: led.checkout(ids["v1"], force=True))
    r["restore_ok"] = big_hash(root) == first_hash
    led.close()
    return r


# ----- DVC --------------------------------------------------------------------


def run_dvc(root: Path, size: int, dvc: str) -> dict:
    env = _git_env()
    sh(["git", "init", "-q"], root, env)
    sh([dvc, "init", "-q"], root, env)
    sh(["git", "add", "-A"], root, env)
    sh(["git", "commit", "-q", "-m", "init"], root, env)
    r: dict = {"tool": "dvc", "version": sh([dvc, "--version"], root, env).strip()}
    first_hash = big_hash(root)

    def record(tag: str) -> None:
        sh([dvc, "add", "-q", "data", "config.yaml"], root, env)
        sh(["git", "add", "-A"], root, env)
        sh(["git", "commit", "-q", "--allow-empty", "-m", tag], root, env)
        sh(["git", "tag", tag], root, env)

    r["v1_s"] = timed(record, "v1")
    r["store_after_v1"] = dir_bytes(root / ".dvc" / "cache")
    r["same_s"] = timed(record, "same")
    mutate(root, size)
    r["v2_s"] = timed(record, "v2")
    r["store_after_v2"] = dir_bytes(root / ".dvc" / "cache")

    def restore() -> None:
        sh(["git", "checkout", "-q", "v1", "--", "data.dvc", "config.yaml.dvc"], root, env)
        sh([dvc, "checkout", "-q", "--force"], root, env)

    r["restore_s"] = timed(restore)
    r["restore_ok"] = big_hash(root) == first_hash
    return r


# ----- git-lfs ----------------------------------------------------------------


def run_git_lfs(root: Path, size: int) -> dict:
    env = _git_env()
    sh(["git", "init", "-q"], root, env)
    sh(["git", "lfs", "install", "--local"], root, env)
    sh(["git", "lfs", "track", "data/**"], root, env)
    r: dict = {"tool": "git-lfs", "version": sh(["git", "lfs", "version"], root, env).strip()}
    first_hash = big_hash(root)

    def record(tag: str) -> None:
        sh(["git", "add", "-A"], root, env)
        sh(["git", "commit", "-q", "--allow-empty", "-m", tag], root, env)
        sh(["git", "tag", tag], root, env)

    r["v1_s"] = timed(record, "v1")
    r["store_after_v1"] = dir_bytes(root / ".git" / "lfs") + dir_bytes(root / ".git" / "objects")
    r["same_s"] = timed(record, "same")
    mutate(root, size)
    r["v2_s"] = timed(record, "v2")
    r["store_after_v2"] = dir_bytes(root / ".git" / "lfs") + dir_bytes(root / ".git" / "objects")
    r["restore_s"] = timed(lambda: sh(["git", "checkout", "-q", "v1"], root, env))
    r["restore_ok"] = big_hash(root) == first_hash
    return r


def _git_env() -> dict:
    import os

    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "bench",
            "GIT_AUTHOR_EMAIL": "bench@example.invalid",
            "GIT_COMMITTER_NAME": "bench",
            "GIT_COMMITTER_EMAIL": "bench@example.invalid",
        }
    )
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-mib", type=int, default=1024)
    ap.add_argument("--out", default="results/compare.json")
    ap.add_argument("--dvc", default=shutil.which("dvc") or "dvc")
    ap.add_argument("--skip", nargs="*", default=[], choices=["ledger", "dvc", "git-lfs"])
    args = ap.parse_args()
    size = args.size_mib * MIB
    work = Path(tempfile.mkdtemp(prefix="ledger-compare-"))
    runners = {
        "ledger": lambda d: run_ledger(d, size),
        "dvc": lambda d: run_dvc(d, size, args.dvc),
        "git-lfs": lambda d: run_git_lfs(d, size),
    }
    results = []
    try:
        for name, runner in runners.items():
            if name in args.skip:
                continue
            d = work / name
            d.mkdir()
            print(f"preparing {name} ...", flush=True)
            write_content(d, size)
            try:
                r = runner(d)
            except Exception as exc:  # noqa: BLE001
                r = {"tool": name, "error": str(exc)[:2000]}
            r["growth_bytes"] = r.get("store_after_v2", 0) - r.get("store_after_v1", 0)
            r["growth_pct_of_big_file"] = round(100 * r["growth_bytes"] / size, 2)
            print(json.dumps(r), flush=True)
            results.append(r)
            shutil.rmtree(d, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "git": subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "content": {
            "big_file_bytes": size,
            "small_files": SMALL_FILES,
            "small_file_bytes": SMALL_SIZE,
            "change": "1% contiguous block of big.bin, one small file, one config key",
        },
        "command": " ".join(["python", *sys.argv]),
        "tools": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
