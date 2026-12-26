"""A snapshot never records bytes under the wrong hash, and a checkout never writes them."""

import os
import random
from pathlib import Path

import pytest

from ledger.api import CheckoutConflict, Ledger, LedgerError
from ledger.store import ContentMismatch, ObjectStore, Stored

SMALL = 10_000
LARGE = 9 * 1024 * 1024  # above the chunking threshold


def _file(root: Path, size: int) -> Path:
    path = root / "data.bin"
    path.write_bytes(random.Random(1).randbytes(size))
    return path


@pytest.mark.parametrize("size", [SMALL, LARGE])
def test_file_changed_during_snapshot_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    path = _file(tmp_path, size)
    os.utime(path, (1_000_000_000, 1_000_000_000))
    led = Ledger.init(tmp_path)
    put_bytes = led.store.put_bytes

    def put_then_modify(data: bytes) -> Stored:
        stored = put_bytes(data)
        with open(path, "r+b") as fh:
            fh.write(b"changed")
        return stored

    monkeypatch.setattr(led.store, "put_bytes", put_then_modify)
    with pytest.raises(LedgerError, match="changed while"):
        led.snapshot(data=path)
    assert led.log() == []


def _reads(led: Ledger, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    seen: list[Path] = []
    ingest = led._ingest
    monkeypatch.setattr(led, "_ingest", lambda p, n: seen.append(p) or ingest(p, n))
    return seen


def test_unchanged_file_is_not_read_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _file(tmp_path, SMALL)
    os.utime(path, (1_000_000_000, 1_000_000_000))
    led = Ledger.init(tmp_path)
    first = led.snapshot(data=path)
    reads = _reads(led, monkeypatch)
    second = led.snapshot(data=path)
    assert reads == []
    assert led.get(first).axes["data"].hash == led.get(second).axes["data"].hash
    led.snapshot(data=path, rehash=True)
    assert reads == [path]


def test_freshly_written_file_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same size, same timestamp, new content: the case a timestamp check alone misses."""
    path = _file(tmp_path, SMALL)
    led = Ledger.init(tmp_path)
    first = led.snapshot(data=path)
    st = path.stat()
    path.write_bytes(b"x" * SMALL)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    second = led.snapshot(data=path)
    assert led.get(first).axes["data"].hash != led.get(second).axes["data"].hash


def test_unchanged_file_is_read_if_its_object_is_gone(tmp_path: Path) -> None:
    path = _file(tmp_path, SMALL)
    os.utime(path, (1_000_000_000, 1_000_000_000))
    led = Ledger.init(tmp_path)
    digest = led.entries(led.snapshot(data=path))[0].hash
    led.store.path_for(digest).unlink()
    led.snapshot(data=path)
    assert led.store.verify(digest)


def test_put_file_detects_change_between_hash_and_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(tmp_path, SMALL)
    store = ObjectStore(tmp_path / "objects")
    monkeypatch.setattr("ledger.store.hash_file", lambda _path: "0" * 64)
    with pytest.raises(ContentMismatch):
        store.put_file(path)
    assert list(store.iter_digests()) == []


@pytest.mark.parametrize("size", [SMALL, LARGE])
def test_corrupt_object_never_replaces_a_file(tmp_path: Path, size: int) -> None:
    path = _file(tmp_path, size)
    led = Ledger.init(tmp_path)
    sid = led.snapshot(data=path)
    victim = led.store.path_for(next(iter(led.store.iter_digests())))
    damaged = bytearray(victim.read_bytes())
    damaged[0] ^= 0xFF
    victim.write_bytes(damaged)

    path.write_bytes(b"work in progress")
    with pytest.raises(LedgerError, match="corrupt"):
        led.checkout(sid, force=True)
    assert path.read_bytes() == b"work in progress"
    assert list(tmp_path.glob("*.ledger-tmp")) == []


def test_checkout_does_not_read_files_it_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"one")
    os.utime(path, (1_600_000_000, 1_600_000_000))
    led = Ledger.init(tmp_path)
    led.snapshot(data="f.bin", tags=["v1"])
    with monkeypatch.context() as patch:
        patch.setattr("ledger.api.hash_file", lambda p: pytest.fail("read again"))
        assert led.checkout("v1").unchanged == ["f.bin"]
    path.write_bytes(b"two")  # same size, so only its timestamp gives it away
    with pytest.raises(CheckoutConflict):
        led.checkout("v1")
    assert led.checkout("v1", force=True).restored == ["f.bin"]
    assert path.read_bytes() == b"one"
