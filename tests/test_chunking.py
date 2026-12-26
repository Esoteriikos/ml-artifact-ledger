import os
import random
from pathlib import Path

import numpy as np
import pytest

from ledger import chunking
from ledger.api import Ledger
from ledger.chunking import (
    MAX_SIZE,
    MIN_SIZE,
    candidate_cuts,
    chunk_file,
    cut_points,
    iter_chunks,
    window_hash,
)

MIB = 1024 * 1024


def _random_bytes(n: int, seed: int) -> bytes:
    return random.Random(seed).randbytes(n)


def test_candidates_match_scalar_definition() -> None:
    data = _random_bytes(200_000, 5)
    fast = set(candidate_cuts(data).tolist())
    slow = set()
    for i in range(chunking.WINDOW - 1, len(data)):
        word = int.from_bytes(data[i - 7 : i + 1], "little")
        if window_hash(word) == 0:
            slow.add(i + 1)
    assert fast == slow
    assert len(slow) > 0  # 200k positions at 2^-20 each: ~0.2 expected, so seed-picked
    assert len(candidate_cuts(b"short")) == 0


def test_chunks_respect_bounds_and_cover_file(tmp_path: Path) -> None:
    data = _random_bytes(24 * MIB, 1)
    f = tmp_path / "big.bin"
    f.write_bytes(data)
    chunks = chunk_file(f)
    assert chunks[0].offset == 0
    assert sum(c.length for c in chunks) == len(data)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.offset == a.offset + a.length
    for c in chunks[:-1]:
        assert MIN_SIZE <= c.length <= MAX_SIZE
    assert chunks[-1].length <= MAX_SIZE
    mean = len(data) / len(chunks)
    assert 0.4 * MIB < mean < 2.5 * MIB, mean


def test_cut_points_deterministic_and_independent_of_block_size(tmp_path: Path) -> None:
    data = _random_bytes(10 * MIB, 5)
    f = tmp_path / "f.bin"
    f.write_bytes(data)
    whole = cut_points(data, final=True)
    assert whole == cut_points(data, final=True)
    assert whole[-1] == len(data)
    streamed = chunk_file(f)
    assert [c.offset + c.length for c in streamed] == whole
    with open(f, "rb") as fh:
        chunking_read = chunking.READ_BLOCK
        try:
            chunking.READ_BLOCK = 1 * MIB
            small_blocks = [off + len(d) for off, d in iter_chunks(fh)]
        finally:
            chunking.READ_BLOCK = chunking_read
    assert small_blocks == whole


def test_insert_at_front_keeps_most_chunk_hashes() -> None:
    import hashlib

    data = _random_bytes(16 * MIB, 9)
    shifted = b"inserted-prefix-" + data

    def hashes(d: bytes) -> set[str]:
        cuts = cut_points(d, True)
        return {hashlib.sha256(d[s:e]).hexdigest() for s, e in zip([0, *cuts], cuts, strict=False)}

    a, b = hashes(data), hashes(shifted)
    assert len(a & b) >= len(a) - 2


def test_zero_file_falls_back_to_max_size_chunks() -> None:
    data = bytes(9 * MIB)
    cuts = cut_points(data, final=True)
    sizes = np.diff([0, *cuts])
    assert all(s <= MAX_SIZE for s in sizes)
    assert len(cuts) >= 3


@pytest.mark.parametrize("change", ["contiguous_1pct", "append", "prefix"])
def test_ledger_stores_only_changed_chunks(tmp_path: Path, change: str) -> None:
    size = 32 * MIB
    data = bytearray(_random_bytes(size, 11))
    f = tmp_path / "data.bin"
    f.write_bytes(data)
    led = Ledger.init(tmp_path)
    first = led.snapshot(data="data.bin")
    before = led.storage_bytes()
    assert led.db.chunk_count() > 10
    assert not led.store.has(led.get(first).axes["data"].hash)  # stored as chunks, not whole

    if change == "contiguous_1pct":
        start = size // 2
        data[start : start + size // 100] = _random_bytes(size // 100, 12)
    elif change == "append":
        data += _random_bytes(100_000, 13)
    else:
        data = bytearray(b"HEADER" * 100) + data
    f.write_bytes(data)
    second = led.snapshot(data="data.bin")
    growth = led.storage_bytes() - before
    # the changed region plus at most two partial chunks on each side
    assert growth < size // 100 + 4 * MAX_SIZE, growth
    assert growth < 0.3 * size

    report = led.checkout(first, into=tmp_path / "out")
    assert (tmp_path / "out" / "data.bin").read_bytes() == _random_bytes(size, 11)
    assert report.restored == ["data.bin"]
    led.checkout(second, force=True)
    assert f.read_bytes() == bytes(data)


def test_unchanged_large_file_is_not_rechunked(tmp_path: Path, monkeypatch) -> None:
    f = tmp_path / "data.bin"
    f.write_bytes(_random_bytes(9 * MIB, 2))
    os.utime(f, (1_000_000_000, 1_000_000_000))
    led = Ledger.init(tmp_path)
    led.snapshot(data="data.bin")
    calls = []
    monkeypatch.setattr(chunking, "iter_chunks", lambda fh, pool=None: calls.append(1) or iter(()))
    led.snapshot(data="data.bin")
    assert calls == []


def test_missing_chunk_is_reported_and_target_kept(tmp_path: Path) -> None:
    f = tmp_path / "data.bin"
    f.write_bytes(_random_bytes(20 * MIB, 21))
    led = Ledger.init(tmp_path)
    sid = led.snapshot(data=f)
    recipe = led.db.recipe(led.entries(sid)[0].hash)
    assert len(recipe) > 8  # more than one read-ahead window
    led.store.path_for(recipe[-1][0]).unlink()
    f.write_bytes(b"work in progress")
    with pytest.raises(KeyError, match="not in the store"):
        led.checkout(sid, force=True)
    assert f.read_bytes() == b"work in progress"
