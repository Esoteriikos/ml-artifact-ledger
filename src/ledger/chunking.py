"""Content-defined chunking with a sliding 8-byte window and a multiplicative hash.

A file is cut after byte ``i`` when the top ``AVG_BITS`` bits of
``(word_i * K) mod 2**64`` are zero, where ``word_i`` is the little-endian
64-bit integer formed by bytes ``i-7..i``. Cuts are then thinned to respect a
minimum chunk size and forced at a maximum size. Because a cut depends only on
the 8 bytes before it, inserting or changing bytes in one place moves at most
the boundaries next to it; every other chunk keeps its hash.

The vectorised form views the byte buffer as 64-bit words at each of the 8
alignments (zero copies), hashes each view, and merges the candidate positions.
That touches every byte once, which is why a pure-numpy chunker keeps up with
disk speed instead of running at a few MB/s like a per-byte rolling hash.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

MIN_SIZE = 256 * 1024
AVG_BITS = 20  # mean chunk size about 1 MiB on random data
MAX_SIZE = 4 * 1024 * 1024
WINDOW = 8
CHUNK_THRESHOLD = 8 * 1024 * 1024  # files smaller than this are stored whole
READ_BLOCK = 16 * 1024 * 1024

K = 0x9E3779B97F4A7C15  # odd 64-bit constant (2**64 / golden ratio)
_K = np.uint64(K)
_SHIFT = np.uint64(64 - AVG_BITS)


@dataclass(frozen=True)
class Chunk:
    offset: int
    length: int


def window_hash(word: int) -> int:
    """Scalar definition: top ``AVG_BITS`` bits of the multiplicative hash."""
    return ((word * K) & 0xFFFFFFFFFFFFFFFF) >> (64 - AVG_BITS)


def candidate_cuts(
    buf: bytes | memoryview | np.ndarray, pool: Executor | None = None
) -> np.ndarray:
    """Sorted end offsets (exclusive) where the window hash is zero.

    The 8 alignments are independent and numpy releases the interpreter lock, so
    with a ``pool`` they are hashed at the same time.
    """
    arr = buf if isinstance(buf, np.ndarray) else np.frombuffer(buf, dtype=np.uint8)
    n = len(arr)
    if n < WINDOW:
        return np.empty(0, dtype=np.int64)

    def at_alignment(a: int) -> np.ndarray:
        usable = (n - a) // WINDOW * WINDOW
        hashed = arr[a : a + usable].view(np.uint64) * _K
        hashed >>= _SHIFT  # in place: one temporary per alignment, not two
        zero = np.flatnonzero(hashed == 0)
        # word j of this view covers bytes a+8j .. a+8j+7; the cut is after its last byte
        return zero.astype(np.int64) * WINDOW + (a + WINDOW)

    alignments = range(min(WINDOW, n - WINDOW + 1))
    out = np.concatenate(list((pool.map if pool else map)(at_alignment, alignments)))
    out.sort()
    return out


def cut_points(buf: bytes | memoryview, final: bool, pool: Executor | None = None) -> list[int]:
    """Chunk end offsets within ``buf`` (exclusive), left to right.

    With ``final`` False, the trailing bytes after the last cut are left for the
    caller to carry into the next buffer. With ``final`` True they form the last
    chunk.
    """
    n = len(buf)
    cuts: list[int] = []
    if n == 0:
        return cuts
    candidates = candidate_cuts(buf, pool)
    start = 0
    while True:
        lo = start + MIN_SIZE
        hi = start + MAX_SIZE
        idx = int(np.searchsorted(candidates, lo))
        if hi <= n:
            # a candidate inside [lo, hi) wins, else cut at the maximum size
            end = int(candidates[idx]) if idx < len(candidates) and candidates[idx] < hi else hi
        elif idx < len(candidates):
            end = int(candidates[idx])
        elif final:
            end = n
        else:
            break
        if end >= n and not final:
            break
        cuts.append(end)
        start = end
        if start >= n:
            break
    return cuts


def iter_chunks(fh: BinaryIO, pool: Executor | None = None) -> Iterator[tuple[int, bytes]]:
    """Yield (offset, chunk_bytes) for a binary stream."""
    offset = 0
    pending = b""
    while True:
        block = fh.read(READ_BLOCK)
        final = not block
        buf = pending + block
        if not buf:
            return
        cuts = cut_points(buf, final, pool)
        prev = 0
        for end in cuts:
            yield offset, buf[prev:end]
            offset += end - prev
            prev = end
        pending = buf[prev:]
        if final:
            return


def chunk_file(path: Path | str) -> list[Chunk]:
    with open(path, "rb") as fh:
        return [Chunk(off, len(data)) for off, data in iter_chunks(fh)]
