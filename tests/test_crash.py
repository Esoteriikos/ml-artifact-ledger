"""Kill a real process before every single write it makes, then see what is left.

A child process performs one operation and is ended with ``os._exit`` just before its
n-th write: creating, renaming or deleting a file, making a folder, or any SQL statement
that changes the database. No cleanup code runs. This covers a killed or crashed process;
it does not cover a power cut, where the operating system also loses what it had not
yet written to disk.
"""

import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from ledger import chunking, environment
from ledger.api import PARTIAL, Ledger

FORK = "fork" in mp.get_all_start_methods()
KILLED = 77
SQL_WRITES = ("BEGIN", "INSERT", "UPDATE", "DELETE", "CREATE", "COMMIT")


def _content(seed: int, size: int) -> bytes:
    return random.Random(seed).randbytes(size)


def _small_chunks() -> None:
    chunking.MIN_SIZE, chunking.MAX_SIZE, chunking.CHUNK_THRESHOLD = 256, 2048, 3000
    chunking._SHIFT = np.uint64(64 - 9)


def _age(root: Path) -> None:
    """Old timestamps, so that unchanged files are recognised without reading them."""
    for path in (root / "data").rglob("*"):
        os.utime(path, (1_600_000_000, 1_600_000_000))


# ----- the operations that get killed --------------------------------------------


def _snapshot(led: Ledger) -> None:
    led.snapshot(data="data", tags=["new"])


def _checkout(led: Ledger) -> None:
    led.checkout("v1", force=True)


def _gc(led: Ledger) -> None:
    led.gc()


def _gc_objects_first(led: Ledger) -> None:
    """The wrong order: chunks go before the list that names them."""
    drop = led.db.drop_unused_recipes
    led.db.drop_unused_recipes = lambda dry_run=False: 0
    live = {h for e in led.log() for f in led.entries(e.id) for h, _ in led.db.recipe(f.hash)}
    led.db.live_objects = lambda: live | {f.hash for e in led.log() for f in led.entries(e.id)}
    led.gc()
    led.db.drop_unused_recipes = drop
    drop()


def _delete(led: Ledger) -> None:
    led.delete("v2")


OPERATIONS: dict[str, Callable[[Ledger], None]] = {
    "snapshot": _snapshot,
    "checkout": _checkout,
    "gc": _gc,
    "gc_objects_first": _gc_objects_first,
    "delete": _delete,
}


# ----- the child -------------------------------------------------------------------


def _child(root: str, operation: str, stop_at: int, count_file: str) -> None:
    _small_chunks()
    environment.capture = _no_git
    led = Ledger(root)
    lock, count = threading.Lock(), 0

    def step() -> None:
        nonlocal count
        with lock:
            count += 1
            if count == stop_at:
                os._exit(KILLED)

    def audit(event: str, args: tuple) -> None:
        if event == "open":
            flags = args[2] or 0
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and str(args[0]).startswith(root):
                step()
        elif event in ("os.rename", "os.remove", "os.mkdir", "os.rmdir"):
            step()

    def sql(statement: str) -> None:
        if statement.lstrip().upper().startswith(SQL_WRITES):
            step()

    led.db.conn.set_trace_callback(sql)
    sys.addaudithook(audit)
    OPERATIONS[operation](led)
    total = count
    stop_at = -1
    led.close()
    Path(count_file).write_text(str(total))
    os._exit(0)


_ENV = environment.capture(Path(__file__).parent)


def _no_git(_root: Path):
    return _ENV


def _run_child(root: Path, operation: str, stop_at: int) -> tuple[int, int]:
    """(exit code, steps taken when it ran to the end)."""
    count_file = root.with_suffix(".count")
    ctx = mp.get_context("fork" if FORK else "spawn")
    proc = ctx.Process(target=_child, args=(str(root), operation, stop_at, str(count_file)))
    proc.start()
    proc.join(60)
    assert proc.exitcode is not None, "the child hangs"
    return proc.exitcode, int(count_file.read_text()) if count_file.exists() else 0


# ----- before and after --------------------------------------------------------------

V1 = {"data/a.bin": (1, 9000), "data/b.txt": (2, 50), "data/sub/c.bin": (3, 5000)}
V2 = {"data/a.bin": (4, 9000), "data/b.txt": (5, 60)}
NOW = {"data/a.bin": (6, 9000), "data/b.txt": (2, 50), "data/d.txt": (7, 10)}


def _write(root: Path, version: dict[str, tuple[int, int]]) -> None:
    shutil.rmtree(root / "data", ignore_errors=True)
    for name, (seed, size) in version.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_content(seed, size))
    _age(root)


def _expected(version: dict[str, tuple[int, int]]) -> dict[str, bytes]:
    return {name: _content(*spec) for name, spec in version.items()}


def _stored(led: Ledger, ref: str) -> dict[str, bytes]:
    return {e.path: led.read_bytes(e.hash) for e in led.entries(ref)}


def _prepare(root: Path, operation: str) -> None:
    root.mkdir()
    led = Ledger.init(root)
    for tag, version in (("v1", V1), ("v2", V2)):
        _write(root, version)
        led.snapshot(data="data", tags=[tag])
    if operation.startswith("gc"):
        led.delete("v2")  # its files are on disk, unchanged, but unused in the store
    else:
        _write(root, NOW)
    led.close()


def _examine(root: Path, operation: str) -> None:
    """Everything that must hold whatever moment the process died."""
    led = Ledger(root)
    try:
        tags = {t for s in led.log() for t in s.tags}
        assert led.check().problems == []
        assert _stored(led, "v1") == _expected(V1)
        if operation == "snapshot":
            assert tags - {"new"} == {"v1", "v2"}
            if "new" in tags:
                assert _stored(led, "new") == _expected(NOW)
        if "v2" in tags:
            assert _stored(led, "v2") == _expected(V2)
        if operation == "checkout":  # each file is the old one or the new one, never a mix
            for name in V1.keys() | NOW.keys():
                path = root / name
                allowed = [_content(*v[name]) for v in (V1, NOW) if name in v]
                assert path.read_bytes() in allowed if path.exists() else name not in NOW

        # The ledger must be usable straight away, not only after a repair.
        on_disk = {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in (root / "data").rglob("*")
            if p.is_file() and not p.name.endswith(PARTIAL)
        }
        led.snapshot(data="data", tags=["after"])
        assert _stored(led, "after") == on_disk
        assert led.check().problems == []

        # And one collection leaves nothing behind.
        led.gc()
        assert not list(led.store.root.rglob(".tmp-*"))
        assert set(led.store.iter_digests()) <= led.db.live_objects()
        assert led.check().problems == []
        led.checkout("v1", force=True)
        assert not list(root.rglob("*" + PARTIAL))
    finally:
        led.close()


@pytest.fixture(autouse=True)
def _small(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MIN_SIZE", "MAX_SIZE", "CHUNK_THRESHOLD", "_SHIFT"):
        monkeypatch.setattr(chunking, name, getattr(chunking, name))
    _small_chunks()
    monkeypatch.setattr(environment, "capture", _no_git)


def _kill_everywhere(tmp_path: Path, operation: str) -> list[str]:
    """Run the operation once per write step, killed there. Returns what went wrong."""
    # Each run gets a project made in place. A copy would have new inodes, and the ledger
    # would then re-read every file instead of relying on what it recorded before.
    whole = tmp_path / "whole"
    _prepare(whole, operation)
    code, steps = _run_child(whole, operation, 0)
    assert code == 0 and steps > 3
    _examine(whole, operation)
    # Starting a process is slow without fork, so there only some of the steps are used.
    chosen = (
        range(1, steps + 1)
        if FORK
        else sorted(random.Random(0).sample(range(1, steps + 1), min(steps, 12)))
    )

    def one(n: int) -> str | None:
        root = tmp_path / f"at{n}"
        _prepare(root, operation)
        code, _ = _run_child(root, operation, n)
        if code != KILLED:
            return f"step {n}: exit code {code}"
        try:
            _examine(root, operation)
        except Exception as exc:  # noqa: BLE001  (collected and reported by the caller)
            return f"step {n} of {steps}: {exc!r}"
        shutil.rmtree(root)
        return None

    if FORK:
        return [r for n in chosen if (r := one(n))]
    with ThreadPoolExecutor(3) as pool:
        return [r for r in pool.map(one, chosen) if r]


@pytest.mark.parametrize("operation", ["snapshot", "checkout", "gc", "delete"])
def test_killed_at_any_write(tmp_path: Path, operation: str) -> None:
    assert _kill_everywhere(tmp_path, operation) == []


def test_unchanged_files_are_trusted_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the runs above would not reach the case that makes the order in gc matter."""
    _prepare(tmp_path / "p", "snapshot")
    led = Ledger(tmp_path / "p")
    led.snapshot(data="data")
    monkeypatch.setattr(led, "_ingest", lambda *a: pytest.fail("read again"))
    led.snapshot(data="data")
    led.close()


@pytest.mark.skipif(not FORK, reason="needs every step, which is slow without fork")
def test_the_wrong_order_in_gc_would_be_noticed(tmp_path: Path) -> None:
    """The test above can tell a safe collection from an unsafe one."""
    assert _kill_everywhere(tmp_path, "gc_objects_first") != []


LOOP = """
import random, sys
from pathlib import Path
from ledger.api import Ledger
led = Ledger(sys.argv[1])
rng = random.Random(int(sys.argv[2]))
path = Path(sys.argv[1]) / "data" / "big.bin"
print("ready", flush=True)
while True:
    path.write_bytes(rng.randbytes(9_000_000))
    led.snapshot(data="data")
    if rng.random() < 0.5:
        led.delete("HEAD")
        led.gc()
"""


def test_killed_at_random_moments(tmp_path: Path) -> None:
    """The real sizes and the real kill signal, at moments nobody chose."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "keep.bin").write_bytes(_content(1, 5000))
    led = Ledger.init(tmp_path)
    led.snapshot(data="data", tags=["keep"])
    led.close()
    rng = random.Random(5)
    for i in range(5):
        proc = subprocess.Popen(
            [sys.executable, "-c", LOOP, str(tmp_path), str(i)], stdout=subprocess.PIPE
        )
        assert proc.stdout
        proc.stdout.readline()
        time.sleep(rng.uniform(0.05, 1.5))
        proc.kill()
        proc.wait(30)
        proc.stdout.close()
        led = Ledger(tmp_path)
        assert led.check().problems == []
        assert _stored(led, "keep") == {"data/keep.bin": _content(1, 5000)}
        led.gc()
        assert led.check().problems == []
        led.close()
