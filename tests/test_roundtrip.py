"""End-to-end checks: snapshot, change, snapshot, diff shows exactly the change,
checkout restores byte-identical files. Random binary content, nested dirs."""

import os
import random
from pathlib import Path

from ledger.api import Ledger, axis_hash
from ledger.models import Entry
from ledger.store import hash_file


def _write_tree(root: Path, seed: int) -> dict[str, bytes]:
    rng = random.Random(seed)
    files = {
        "data/raw/a.bin": rng.randbytes(50_000),
        "data/raw/b.bin": rng.randbytes(1),
        "data/processed/deep/nested/c.bin": rng.randbytes(0),
        "data/readme.txt": b"hello\r\nwindows\r\n",
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    return files


def test_byte_identical_restore_of_nested_binary_tree(tmp_path: Path) -> None:
    files = _write_tree(tmp_path, seed=1)
    led = Ledger.init(tmp_path)
    first = led.snapshot(data="data", tags=["first"])
    assert led.get(first).axes["data"].files == 4

    # change exactly one byte in one file and add nothing else
    target = tmp_path / "data" / "raw" / "a.bin"
    mutated = bytearray(files["data/raw/a.bin"])
    mutated[1234] ^= 0xFF
    target.write_bytes(bytes(mutated))
    second = led.snapshot(data="data")

    d = led.diff(first, second)["data"]
    assert [c["path"] for c in d["changed_files"]] == ["data/raw/a.bin"]
    assert d["added"] == [] and d["removed"] == [] and d["unchanged"] == 3
    # unchanged files were not stored twice
    assert led.store.stats()["objects"] == 5

    led.checkout("first", force=True)
    for rel, content in files.items():
        assert (tmp_path / rel).read_bytes() == content, rel
    by_path = {e.path: e for e in led.entries(first, "data")}
    assert hash_file(target) == by_path["data/raw/a.bin"].hash


def test_empty_directory_snapshot(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    led = Ledger.init(tmp_path)
    sid = led.snapshot(data="empty")
    rec = led.get(sid).axes["data"]
    assert rec.files == 0 and rec.hash == axis_hash([])


def test_axis_hash_ignores_entry_order() -> None:
    e1 = Entry("data", "a", "1" * 64, 1)
    e2 = Entry("data", "b", "2" * 64, 1)
    assert axis_hash([e1, e2]) == axis_hash([e2, e1])
    assert axis_hash([e1]) != axis_hash([e2])


def test_renamed_file_shows_as_remove_plus_add(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "old.csv").write_text("x")
    led = Ledger.init(tmp_path)
    a = led.snapshot(data="d")
    os.replace(tmp_path / "d" / "old.csv", tmp_path / "d" / "new.csv")
    b = led.snapshot(data="d")
    d = led.diff(a, b)["data"]
    assert [x["path"] for x in d["removed"]] == ["d/old.csv"]
    assert [x["path"] for x in d["added"]] == ["d/new.csv"]
    assert d["added"][0]["hash"] == d["removed"][0]["hash"]
    assert led.store.stats()["objects"] == 1


def test_checkout_into_fresh_dir_then_resnapshot_matches(tmp_path: Path) -> None:
    _write_tree(tmp_path, seed=7)
    led = Ledger.init(tmp_path)
    a = led.snapshot(data="data")
    led.checkout(a, into=tmp_path / "copy")
    led2 = Ledger.init(tmp_path / "copy")
    b = led2.snapshot(data="data")
    assert led.get(a).axes["data"].hash == led2.get(b).axes["data"].hash
