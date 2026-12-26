"""How do commands slow down as a ledger fills up?

A folder of many small files is recorded again and again, with a few files changed each
time. Commands are timed on the way and at the end.

    uv run python results/scale_bench.py --files 5000 --snapshots 200
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from ledger.api import Ledger


def timed(work: Callable[[], object], repeats: int = 5) -> float:
    """Median milliseconds."""
    took = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()
        took.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(took), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--files", type=int, default=5000)
    parser.add_argument("--snapshots", type=int, default=200)
    parser.add_argument("--changed", type=int, default=5, help="files changed each time")
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("scale.json"))
    args = parser.parse_args()
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = time.time() - 3600
        paths = [root / "data" / f"{i % 100:02d}" / f"{i:06d}.bin" for i in range(args.files)]

        def write(path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rng.randbytes(4096))
            os.utime(path, (old, old + rng.random() * 1000))

        for path in paths:
            write(path)
        led = Ledger.init(root)
        (root / "config.json").write_text('{"step": 0}')
        took = []
        for n in range(args.snapshots):
            for path in rng.sample(paths, args.changed) if n else []:
                write(path)
            (root / "config.json").write_text(json.dumps({"step": n}))
            start = time.perf_counter()
            led.snapshot(data="data", config="config.json", tags=[f"n{n}"])
            took.append(1000 * (time.perf_counter() - start))
        middle = f"n{args.snapshots // 2}"
        one = led.entries(middle, "data")[0]
        led.db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        report = {
            "command": f"python results/scale_bench.py --files {args.files} "
            f"--snapshots {args.snapshots}",
            "machine": {"os": platform.platform(), "cpus": os.cpu_count(), "note": args.note},
            "files": args.files,
            "snapshots": args.snapshots,
            "changed_each_time": args.changed,
            "ms": {
                "first snapshot": round(took[0], 1),
                "snapshots 2 to 11, median": round(statistics.median(took[1:11]), 1),
                "last 10 snapshots, median": round(statistics.median(took[-10:]), 1),
                "log": timed(led.log),
                "diff": timed(lambda: led.diff(middle, "HEAD")),
                "uses": timed(lambda: led.lineage(one.hash)),
                "history of one file": timed(lambda: led.history(one.path)),
                "schema": timed(led.schema),
                "gc, nothing to remove": timed(led.gc, 3),
                "check": timed(led.check, 1),
            },
            "database_mib": round((led.dir / "ledger.db").stat().st_size / 2**20, 1),
            "objects_mib": round(led.storage_bytes() / 2**20, 1),
        }
        led.close()
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
