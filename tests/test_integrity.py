"""A snapshot never records bytes under the wrong hash, and a checkout never writes them."""

import random
from pathlib import Path

import pytest

import ledger.api as api
from ledger.api import Ledger, LedgerError
from ledger.store import ContentMismatch, ObjectStore, hash_file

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
    led = Ledger.init(tmp_path)

    def hash_then_modify(target: Path) -> str:
        digest = hash_file(target)
        with open(target, "r+b") as fh:
            fh.write(b"changed")
        return digest

    monkeypatch.setattr(api, "hash_file", hash_then_modify)
    with pytest.raises(LedgerError, match="changed while"):
        led.snapshot(data=path)
    assert led.log() == []
    assert led.db.chunk_count() == 0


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
