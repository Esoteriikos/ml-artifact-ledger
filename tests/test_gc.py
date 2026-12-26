"""Deleting snapshots and reclaiming space without ever losing a file someone needs."""

import multiprocessing as mp
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from ledger import chunking, environment
from ledger.api import Ledger, LedgerError
from ledger.cli import main
from ledger.db import UnknownId
from ledger.locks import Busy


def small_chunks(patch: pytest.MonkeyPatch) -> None:
    """Cut files of a few hundred bytes the way large ones are cut."""
    patch.setattr(chunking, "MIN_SIZE", 32)
    patch.setattr(chunking, "MAX_SIZE", 256)
    patch.setattr(chunking, "CHUNK_THRESHOLD", 300)
    patch.setattr(chunking, "_SHIFT", np.uint64(64 - 6))


ENVIRONMENT = environment.capture(Path(__file__).parent)


class LedgerMachine(RuleBasedStateMachine):
    """Any order of edits, snapshots, deletions and collections keeps every live snapshot."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = pytest.MonkeyPatch()
        small_chunks(self.patch)
        self.patch.setattr(environment, "capture", lambda root: ENVIRONMENT)  # starts git

        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.folder.name)
        (self.root / "data").mkdir()
        self.led = Ledger.init(self.root)
        self.files: dict[str, bytes] = {}
        self.snapshots: dict[str, dict[str, bytes]] = {}

    @rule(
        name=st.sampled_from("abc"),
        seed=st.integers(0, 3),
        size=st.sampled_from([0, 10, 299, 300, 2000]),
        prefix=st.binary(max_size=5),
    )
    def write(self, name: str, seed: int, size: int, prefix: bytes) -> None:
        """Few seeds and an inserted prefix, so files often share chunks with older ones."""
        content = prefix + random.Random(seed).randbytes(size)
        (self.root / "data" / name).write_bytes(content)
        self.files[f"data/{name}"] = content

    @rule(name=st.sampled_from("abc"))
    def remove(self, name: str) -> None:
        (self.root / "data" / name).unlink(missing_ok=True)
        self.files.pop(f"data/{name}", None)

    @rule()
    def snapshot(self) -> None:
        self.snapshots[self.led.snapshot(data="data")] = dict(self.files)

    @precondition(lambda self: self.snapshots)
    @rule(pick=st.randoms(use_true_random=False))
    def delete(self, pick: random.Random) -> None:
        ref = pick.choice(sorted(self.snapshots))
        self.led.delete(ref)
        del self.snapshots[ref]

    @rule()
    def collect(self) -> None:
        planned = self.led.gc(dry_run=True)
        done = self.led.gc()
        assert (planned.objects, planned.bytes) == (done.objects, done.bytes)
        # Nothing needed was removed (below), and nothing unneeded was left.
        stored, live = set(self.led.store.iter_digests()), self.led.db.live_objects()
        assert stored <= live
        assert all(self.led.db.recipe(h) for h in live - stored)  # files kept as chunks
        assert self.led.gc().objects == 0

    @rule()
    def reopen(self) -> None:
        self.led.close()
        self.led = Ledger(self.root)

    @invariant()
    def every_live_snapshot_is_complete(self) -> None:
        assert {s.id for s in self.led.log()} == set(self.snapshots)
        for ref, files in self.snapshots.items():
            assert {e.path: self.led.read_bytes(e.hash) for e in self.led.entries(ref)} == files

    def teardown(self) -> None:
        assert self.led.check().problems == []
        self.led.close()
        self.patch.undo()
        self.folder.cleanup()


LedgerMachine.TestCase.settings = settings(
    max_examples=40,
    stateful_step_count=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
TestLedgerMachine = LedgerMachine.TestCase


# ----- deleting ---------------------------------------------------------------


@pytest.fixture
def led(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Ledger:
    small_chunks(monkeypatch)
    (tmp_path / "f.bin").write_bytes(random.Random(1).randbytes(3000))
    return Ledger.init(tmp_path)


def test_delete_keeps_later_snapshots_and_their_ids(led: Ledger) -> None:
    ids = [led.snapshot(data="f.bin", tags=[t]) for t in ("a", "b", "c")]
    led.delete("b")
    assert [s.id for s in led.log()] == [ids[2], ids[0]]
    assert led.get("c").parent == ids[1]
    assert led.check().ok  # ids still add up, although c names a deleted parent
    with pytest.raises(UnknownId):
        led.get("b")
    led.delete("HEAD")
    assert led.get("HEAD").id == ids[0]
    led.delete("a")
    with pytest.raises(UnknownId, match="no snapshots yet"):
        led.get("HEAD")
    assert led.gc().kept == 0 and led.storage_bytes() == 0
    led.snapshot(data="f.bin")
    assert led.check().ok


def test_gc_waits_for_no_one_but_refuses_while_a_snapshot_runs(led: Ledger) -> None:
    led.snapshot(data="f.bin")
    other = Ledger(led.root)
    with other.lock.shared(), led.lock.shared():
        pass  # snapshots do not get in each other's way
    with other.lock.shared():
        start = time.perf_counter()
        with pytest.raises(Busy), led.lock.exclusive(timeout=0.2):
            pass
        assert time.perf_counter() - start < 5


def test_check_finds_missing_damaged_and_altered(led: Ledger) -> None:
    led.snapshot(data="f.bin")
    first, second, *_ = [h for h, _ in led.db.recipe(led.entries("HEAD")[0].hash)]
    assert led.check().ok
    led.store.path_for(first).write_bytes(b"flipped")
    assert "is damaged" in led.check().problems[0]
    led.store.path_for(first).unlink()
    assert "is missing" in led.check().problems[0]
    led.snapshot(data="f.bin", rehash=True)  # recording the file again repairs the store
    assert led.check().ok
    with led.db.conn:
        led.db.conn.execute("UPDATE chunks SET chunk_hash = ? WHERE idx = 0", (second,))
        led.db.conn.execute("UPDATE snapshots SET message = 'edited' WHERE rowid = 1")
    problems = " ".join(led.check().problems)
    assert "wrong chunk list" in problems and "altered" in problems


def test_command_line(led: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(led.root)
    led.snapshot(data="f.bin", tags=["old"])
    (led.root / "f.bin").write_bytes(b"small")
    led.snapshot(data="f.bin", tags=["new"])
    run = lambda *a: CliRunner().invoke(main, list(a))  # noqa: E731
    assert "deleted" in run("delete", "old").output
    assert "would remove" in run("gc", "--dry-run").output
    assert "removed" in run("gc").output and "removed 0 object" in run("gc").output
    assert run("check").exit_code == 0
    led.store.path_for(led.entries("new")[0].hash).unlink()
    assert run("check").exit_code == 1


# ----- several processes at once ------------------------------------------------


def _writer(root: str, n: int) -> None:
    led = Ledger(root)
    for i in range(6):
        # Half the files repeat across writers and rounds, so writers race for one object
        # and collections race with a file that was unused a moment ago.
        path = Path(root) / f"w{n}.bin"
        path.write_bytes(random.Random(i % 3 if i % 2 else 100 * n + i).randbytes(9_000_000))
        led.delete(led.snapshot(data=path)) if i % 3 == 2 else led.snapshot(data=path)


def _collector(root: str, stop) -> None:
    led = Ledger(root)
    while not stop.is_set():
        try:
            led.gc()
        except LedgerError:
            continue


def test_writers_and_a_collector_share_one_ledger(tmp_path: Path) -> None:
    led = Ledger.init(tmp_path)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    collector = ctx.Process(target=_collector, args=(str(tmp_path), stop))
    writers = [ctx.Process(target=_writer, args=(str(tmp_path), n)) for n in range(3)]
    for p in [collector, *writers]:
        p.start()
    for p in writers:
        p.join(150)
    stop.set()
    collector.join(60)
    assert [p.exitcode for p in [collector, *writers]] == [0, 0, 0, 0]
    assert len(led.log()) == 3 * 4
    assert led.check().problems == []
    # Each snapshot follows the newest one that existed when it was saved, so anything
    # between a snapshot and its parent must have been deleted.
    rows = led.db.conn.execute("SELECT id, parent FROM snapshots ORDER BY rowid").fetchall()
    order = [r["id"] for r in rows]
    live = {s.id for s in led.log()}
    for i, row in enumerate(rows):
        start = order.index(row["parent"]) + 1 if row["parent"] else 0
        assert not live & set(order[start:i])


def test_same_files_again_after_a_delete_get_a_new_id(led: Ledger) -> None:
    ids = []
    for _ in range(5):
        ids.append(led.snapshot(data="f.bin"))
        led.delete(ids[-1])
    assert len(set(ids)) == 5
