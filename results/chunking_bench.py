"""Measure how storage grows when a large file changes a little.

    uv run python results/chunking_bench.py [--size-mib 1024] [--out results/chunking.json]

Writes a synthetic random file, snapshots it, applies several kinds of change,
snapshots again and records storage growth and wall time. Random data is the
worst case for compression and neutral for chunking; real data would dedupe
no worse. Synthetic, single run, no warm-up: numbers are indicative.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import ledger
from ledger import chunking
from ledger.api import Ledger

MIB = 1024 * 1024


def write_random(path: Path, size: int) -> None:
    rng = np.random.default_rng(1)
    with open(path, "wb") as fh:
        left = size
        while left:
            n = min(64 * MIB, left)
            fh.write(rng.integers(0, 256, n, dtype=np.uint8).tobytes())
            left -= n


def patch_contiguous(path: Path, size: int, frac: float) -> None:
    n = int(size * frac)
    with open(path, "r+b") as fh:
        fh.seek(size // 2)
        fh.write(np.random.default_rng(2).integers(0, 256, n, dtype=np.uint8).tobytes())


def patch_scattered(path: Path, size: int, edits: int) -> None:
    rng = random.Random(3)
    with open(path, "r+b") as fh:
        for _ in range(edits):
            fh.seek(rng.randrange(size))
            fh.write(bytes([rng.randrange(256)]))


def append(path: Path, size: int, frac: float) -> None:
    with open(path, "ab") as fh:
        fh.write(
            np.random.default_rng(4).integers(0, 256, int(size * frac), dtype=np.uint8).tobytes()
        )


def prepend(path: Path, nbytes: int) -> None:
    data = path.read_bytes()
    path.write_bytes(b"H" * nbytes + data)


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t


def run_case(name: str, size: int, mutate, chunked: bool, work: Path) -> dict:
    case_dir = work / name
    case_dir.mkdir()
    f = case_dir / "data.bin"
    write_random(f, size)
    old_threshold = chunking.CHUNK_THRESHOLD
    chunking.CHUNK_THRESHOLD = old_threshold if chunked else 1 << 62
    try:
        led = Ledger.init(case_dir)
        first, t_first = timed(led.snapshot, "data.bin")
        bytes_first = led.storage_bytes()
        _, t_same = timed(led.snapshot, "data.bin")
        mutate(f, size)
        second, t_second = timed(led.snapshot, "data.bin")
        bytes_second = led.storage_bytes()
        out_dir = case_dir / "restore"
        _, t_checkout = timed(led.checkout, first, out_dir)
        restored_ok = (out_dir / "data.bin").stat().st_size == size
        chunks = led.db.chunk_count()
        led.close()
    finally:
        chunking.CHUNK_THRESHOLD = old_threshold
    shutil.rmtree(case_dir, ignore_errors=True)
    growth = bytes_second - bytes_first
    return {
        "case": name,
        "chunked": chunked,
        "file_bytes": size,
        "snapshot_first_s": round(t_first, 2),
        "snapshot_unchanged_s": round(t_same, 2),
        "snapshot_after_change_s": round(t_second, 2),
        "checkout_first_s": round(t_checkout, 2),
        "store_after_first": bytes_first,
        "store_after_second": bytes_second,
        "growth_bytes": growth,
        "growth_pct_of_file": round(100 * growth / size, 2),
        "chunk_rows": chunks,
        "restored_size_ok": restored_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-mib", type=int, default=1024)
    ap.add_argument("--out", default="results/chunking.json")
    args = ap.parse_args()
    size = args.size_mib * MIB
    work = Path(tempfile.mkdtemp(prefix="ledger-bench-"))
    cases = [
        ("whole_file_1pct_contiguous", lambda f, s: patch_contiguous(f, s, 0.01), False),
        ("chunked_1pct_contiguous", lambda f, s: patch_contiguous(f, s, 0.01), True),
        ("chunked_1pct_append", lambda f, s: append(f, s, 0.01), True),
        ("chunked_prepend_1KiB", lambda f, s: prepend(f, 1024), True),
        ("chunked_1000_scattered_bytes", lambda f, s: patch_scattered(f, s, 1000), True),
        ("chunked_100_scattered_bytes", lambda f, s: patch_scattered(f, s, 100), True),
    ]
    results = []
    try:
        for name, mutate, chunked in cases:
            print(f"running {name} ...", flush=True)
            r = run_case(name, size, mutate, chunked, work)
            print(json.dumps(r), flush=True)
            results.append(r)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "ledger_version": ledger.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "chunking": {
            "min": chunking.MIN_SIZE,
            "avg_bits": chunking.AVG_BITS,
            "max": chunking.MAX_SIZE,
            "threshold": chunking.CHUNK_THRESHOLD,
        },
        "command": " ".join(["python", *sys.argv]),
        "cases": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
