"""Compare time and storage with DVC and git-lfs on the same files.

    uv run python results/compare_bench.py [--size-mib 256] [--repeats 3]

Needs git, git-lfs and dvc (``uv tool install dvc``). Every tool gets a fresh git
repository with one large random file, 200 random files of 16 KiB and a YAML
config, and is driven through its command line, so process start-up counts for
all of them. "Record" ends with the state saved under a name: ``ledger snapshot``
here, ``dvc add`` plus a git commit and tag for DVC, a git commit and tag for
git-lfs. Restores are checked by hashing every file.

Tools take turns within each repeat, so other load on the machine falls on all of
them. The report keeps every sample; compare medians and look at the range.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import ledger
from ledger.store import hash_file

MIB = 1024 * 1024
SMALL_FILES = 200
SMALL_SIZE = 16 * 1024
STEPS = ("first_s", "unchanged_s", "changed_s", "restore_s")
STORES = {"ledger": [".ledger"], "dvc": [".dvc/cache"], "git-lfs": [".git/lfs", ".git/objects"]}

# A neutral git identity and no user or system git settings: Git for Windows turns on
# line-ending conversion system-wide, which would change config.yaml on restore.
ENV = os.environ | {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "benchmark",
    "GIT_AUTHOR_EMAIL": "benchmark@example.invalid",
    "GIT_COMMITTER_NAME": "benchmark",
    "GIT_COMMITTER_EMAIL": "benchmark@example.invalid",
    "DVC_NO_ANALYTICS": "1",
}


def random_bytes(seed: int, n: int) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


def write_content(root: Path, size: int) -> None:
    (root / "data" / "small").mkdir(parents=True)
    with open(root / "data" / "big.bin", "wb") as fh:
        for i, start in enumerate(range(0, size, 64 * MIB)):
            fh.write(random_bytes(1000 + i, min(64 * MIB, size - start)))
    for i in range(SMALL_FILES):
        (root / "data" / "small" / f"{i:03d}.bin").write_bytes(random_bytes(i, SMALL_SIZE))
    (root / "config.yaml").write_text("lr: 0.1\ndepth: 4\n", newline="\n")


def change_content(root: Path, size: int) -> None:
    with open(root / "data" / "big.bin", "r+b") as fh:
        fh.seek(size // 2)
        fh.write(random_bytes(5000, size // 100))
    (root / "data" / "small" / "007.bin").write_bytes(random_bytes(5001, SMALL_SIZE))
    (root / "config.yaml").write_text("lr: 0.1\ndepth: 12\n", newline="\n")


def content_hashes(root: Path) -> dict[str, str]:
    files = [root / "config.yaml", *(p for p in (root / "data").rglob("*") if p.is_file())]
    return {p.relative_to(root).as_posix(): hash_file(p) for p in files}


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def remove_tree(path: Path) -> None:
    def writable(func, name, _exc) -> None:  # git and dvc mark objects read-only
        os.chmod(name, stat.S_IWRITE)
        func(name)

    shutil.rmtree(path, onexc=writable)


class Tool:
    def __init__(self, name: str, root: Path, dvc: str) -> None:
        self.name, self.root, self.dvc = name, root, dvc

    def run(self, *cmd: str) -> str:
        proc = subprocess.run(cmd, cwd=self.root, env=ENV, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"{' '.join(cmd)}\n{proc.stdout}{proc.stderr}")
        return proc.stdout

    def ledger(self, *args: str) -> None:
        self.run(sys.executable, "-m", "ledger.cli", *args)

    def commit(self, tag: str) -> None:
        self.run("git", "add", "-A")
        self.run("git", "commit", "-q", "--allow-empty", "-m", tag)
        self.run("git", "tag", tag)

    def setup(self) -> None:
        self.run("git", "init", "-q")
        if self.name == "ledger":
            self.ledger("init")
        elif self.name == "dvc":
            self.run(self.dvc, "init", "-q")
        else:
            self.run("git", "lfs", "install", "--local")
            self.run("git", "lfs", "track", "data/**")

    def record(self, tag: str) -> None:
        if self.name == "ledger":
            self.ledger("snapshot", "--data", "data", "--config", "config.yaml", "-t", tag)
            return
        if self.name == "dvc":
            self.run(self.dvc, "add", "-q", "data", "config.yaml")
        self.commit(tag)

    def restore(self, tag: str) -> None:
        if self.name == "ledger":
            self.ledger("checkout", tag, "--force")
            return
        self.run("git", "checkout", "-q", tag)
        if self.name == "dvc":
            self.run(self.dvc, "checkout", "-q", "--force")

    def stored(self) -> int:
        return sum(dir_bytes(self.root / p) for p in STORES[self.name])


def timed(fn, *args) -> float:
    """Seconds for one step, started with nothing left to write from the step before.

    The files are also given time to age. DVC, git and ledger all read a file again if it
    was written moments before it was recorded, as its timestamp proves nothing then.
    """
    time.sleep(3)
    if hasattr(os, "sync"):
        os.sync()
    start = time.perf_counter()
    fn(*args)
    return round(time.perf_counter() - start, 2)


def run_once(name: str, root: Path, size: int, dvc: str) -> dict:
    root.mkdir()
    write_content(root, size)
    tool = Tool(name, root, dvc)
    tool.setup()
    original = content_hashes(root)
    row: dict = {"first_s": timed(tool.record, "v1")}
    row["stored_first_bytes"] = tool.stored()
    row["unchanged_s"] = timed(tool.record, "v1-again")
    before_change = tool.stored()
    change_content(root, size)
    row["changed_s"] = timed(tool.record, "v2")
    row["growth_bytes"] = tool.stored() - before_change
    row["restore_s"] = timed(tool.restore, "v1")
    row["restored_by_hash"] = content_hashes(root) == original
    return row


def version(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-mib", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/compare.json")
    ap.add_argument("--dvc", default=shutil.which("dvc") or str(Path.home() / ".local/bin/dvc"))
    ap.add_argument("--note", default="", help="Free text saved in the report.")
    args = ap.parse_args()
    size = args.size_mib * MIB
    versions = {
        "ledger": f"{ledger.__version__} ({version('git', 'rev-parse', '--short', 'HEAD')})",
        "dvc": version(args.dvc, "--version"),
        "git-lfs": version("git", "lfs", "version"),
        "git": version("git", "--version"),
        "python": platform.python_version(),
    }

    names = list(STORES)
    samples: dict[str, list[dict]] = {n: [] for n in names}
    work = Path(tempfile.mkdtemp(prefix="ledger-compare-"))
    try:
        for rep in range(args.repeats):
            shift = rep % len(names)
            for name in names[shift:] + names[:shift]:
                root = work / f"{name}-{rep}"
                row = run_once(name, root, size, args.dvc)
                remove_tree(root)
                samples[name].append(row)
                print(rep, name, json.dumps(row), flush=True)
    finally:
        if work.exists():
            remove_tree(work)

    summary = {
        name: {s: statistics.median(r[s] for r in rows) for s in STEPS}
        | {k: rows[-1][k] for k in ("stored_first_bytes", "growth_bytes")}
        | {"all_restored_by_hash": all(r["restored_by_hash"] for r in rows)}
        for name, rows in samples.items()
    }
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "versions": versions,
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "note": args.note,
        "content": f"{args.size_mib} MiB random file, {SMALL_FILES} x 16 KiB random, config.yaml",
        "change": "1% block of the large file, one small file, one config key",
        "command": "python " + " ".join(sys.argv),
        "median": summary,
        "samples": samples,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
