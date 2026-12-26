import hashlib
from pathlib import Path

import pytest

from ledger.store import ObjectStore, hash_bytes, hash_file


def test_put_bytes_roundtrip(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    stored = store.put_bytes(b"hello")
    assert stored.hash == hashlib.sha256(b"hello").hexdigest()
    assert stored.new is True
    assert stored.size == 5
    assert store.get_bytes(stored.hash) == b"hello"
    again = store.put_bytes(b"hello")
    assert again.new is False
    assert store.stats() == {"objects": 1, "bytes": 5}


def test_put_file_dedups_identical_content(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"x" * 10_000)
    b.write_bytes(b"x" * 10_000)
    sa = store.put_file(a)
    sb = store.put_file(b)
    assert sa.hash == sb.hash == hash_file(a)
    assert sa.new and not sb.new
    assert store.stats()["objects"] == 1


def test_get_to_restores_bytes(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    src = tmp_path / "src.bin"
    src.write_bytes(bytes(range(256)) * 100)
    stored = store.put_file(src)
    out = store.get_to(stored.hash, tmp_path / "deep" / "dir" / "out.bin")
    assert out.read_bytes() == src.read_bytes()
    assert store.verify(stored.hash)


def test_missing_object_raises_keyerror(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    with pytest.raises(KeyError):
        store.get_bytes(hash_bytes(b"nope"))


def test_bad_digest_rejected(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    with pytest.raises(ValueError):
        store.path_for("zz")


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "objects")
    for i in range(5):
        store.put_bytes(f"obj{i}".encode())
    leftovers = [p for p in (tmp_path / "objects").rglob(".tmp-*")]
    assert leftovers == []
    assert len(list(store.iter_digests())) == 5
