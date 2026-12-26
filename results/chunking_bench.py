"""Measure how much a store grows when a large file changes a little.

    uv run python results/chunking_bench.py [--size-mib 1024] [--out results/chunking.json]

One file of random bytes is snapshotted, then changed in five ways. Each changed
version is snapshotted and its growth is the size of the chunks that the base
version did not already have. The baseline is the same file in a store with
chunking off. Every version is restored and compared with its original by hash.

Growth is a property of the bytes, not of the machine, so one run is enough.
Timings are measured separately, in compare_bench.py.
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
from collections.abc import Callable
from pathlib import Path

import numpy as np

import ledger
from ledger import chunking
from ledger.api import Ledger
from ledger.store import hash_file

MIB = 1024 * 1024


def random_bytes(seed: int, n: int) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


def write_base(path: Path, size: int) -> None:
    with open(path, "wb") as fh:
        for i, start in enumerate(range(0, size, 64 * MIB)):
            fh.write(random_bytes(1000 + i, min(64 * MIB, size - start)))


def rewrite_block(path: Path, size: int) -> None:
    with open(path, "r+b") as fh:
        fh.seek(size // 2)
        fh.write(random_bytes(2, size // 100))


def append(path: Path, size: int) -> None:
    with open(path, "ab") as fh:
        fh.write(random_bytes(4, size // 100))


def prepend(path: Path, size: int) -> None:
    moved = path.with_suffix(".moved")
    path.replace(moved)
    with open(path, "wb") as out, open(moved, "rb") as src:
        out.write(b"H" * 1024)
        shutil.copyfileobj(src, out, 16 * MIB)
    moved.unlink()


def scatter(edits: int) -> Callable[[Path, int], None]:
    def change(path: Path, size: int) -> None:
        rng = random.Random(3)
        with open(path, "r+b") as fh:
            for _ in range(edits):
                pos = rng.randrange(size)
                fh.seek(pos)
                old = fh.read(1)[0]
                fh.seek(pos)
                fh.write(bytes([old ^ 0xFF]))

    return change


CASES: dict[str, Callable[[Path, int], None]] = {
    "1% contiguous block rewritten": rewrite_block,
    "1% appended": append,
    "1 KiB inserted at the front": prepend,
    "100 single bytes changed at random": scatter(100),
    "1000 single bytes changed at random": scatter(1000),
}


def file_recipe(led: Ledger, ref: str) -> dict[str, int]:
    return dict(led.db.recipe(led.entries(ref)[0].hash))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-mib", type=int, default=1024)
    ap.add_argument("--out", default="results/chunking.json")
    args = ap.parse_args()
    size = args.size_mib * MIB
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    work = Path(tempfile.mkdtemp(prefix="ledger-chunk-"))
    cases = []
    led = Ledger.init(work)
    whole = Ledger.init(work / "whole")
    try:
        data = work / "data.bin"
        write_base(data, size)
        base = led.snapshot(data=data)
        base_hash = hash_file(data)
        base_chunks = file_recipe(led, base)
        whole_base = whole.store.put_file(data)
        for name, change in CASES.items():
            change(data, size)
            new_size = data.stat().st_size
            chunks = file_recipe(led, led.snapshot(data=data))
            before = whole.storage_bytes()
            stored = whole.store.put_file(data)
            whole_growth = whole.storage_bytes() - before
            whole.store.path_for(stored.hash).unlink()
            growth = sum(n for h, n in chunks.items() if h not in base_chunks)
            changed_hash = hash_file(data)
            led.checkout("HEAD", into=work / "out", force=True)
            restored = hash_file(work / "out" / "data.bin") == changed_hash
            led.checkout(base, force=True)
            restored = restored and hash_file(data) == base_hash
            row = {
                "change": name,
                "file_bytes": new_size,
                "whole_file_growth_bytes": whole_growth,
                "chunked_growth_bytes": growth,
                "chunked_growth_pct": round(100 * growth / size, 2),
                "chunks_in_file": len(chunks),
                "new_chunks": len(chunks.keys() - base_chunks.keys()),
                "both_versions_restored_by_hash": restored,
            }
            print(json.dumps(row), flush=True)
            cases.append(row)
        base_row = {"file_bytes": size, "chunks": len(base_chunks), "whole": whole_base.size}
    finally:
        led.close()
        whole.close()
        shutil.rmtree(work, ignore_errors=True)

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "ledger": ledger.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "data": "random bytes from numpy default_rng",
        "chunk_min": chunking.MIN_SIZE,
        "chunk_avg_bits": chunking.AVG_BITS,
        "chunk_max": chunking.MAX_SIZE,
        "command": "python " + " ".join(sys.argv),
        "base": base_row,
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
