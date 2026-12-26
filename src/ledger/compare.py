"""Decide whether a rebuilt file is the recorded one, and how strong that claim is.

Training is often not repeatable bit for bit, so "do the hashes match" is the wrong
question for many models. Three stronger-to-weaker answers are kept apart:

``identical``     a rebuild produced exactly the recorded bytes.
``equivalent``    the bytes differ, but every number in the file is as close to the
                  recorded one as asked for: within a fixed tolerance, or no further
                  than ``FACTOR`` times the distance between reruns.
``inconclusive``  reruns differ so much from each other that a match would mean nothing.

Everything else is ``different``. Formats that hold numbers in the open are read here.
Pickles are never loaded, because loading one runs code from the file.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatch
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from ledger import configdiff
from ledger.store import hash_file

IDENTICAL, EQUIVALENT, INCONCLUSIVE, DIFFERENT = (
    "identical",
    "equivalent",
    "inconclusive",
    "different",
)
ORDER = (IDENTICAL, EQUIVALENT, INCONCLUSIVE, DIFFERENT)
FACTOR = 2.0  # how much further from the reruns than they are from each other is still fine
MAX_SPREAD = 0.5  # beyond this relative distance between reruns, nothing can be concluded


@dataclass
class Content:
    """The numbers in a file by name, and everything in it that is not a number."""

    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    other: dict[str, Any] = field(default_factory=dict)


@dataclass
class FileResult:
    path: str
    outcome: str
    detail: str = ""
    distance: float | None = None  # largest relative distance from the recorded numbers
    spread: float | None = None  # largest relative distance between reruns


# ----- reading ---------------------------------------------------------------


def _read_npz(path: Path) -> Content:
    with np.load(path, allow_pickle=False) as archive:
        return _split({name: archive[name] for name in archive.files})


def _read_npy(path: Path) -> Content:
    return _split({"array": np.load(path, allow_pickle=False)})


def _split(arrays: dict[str, np.ndarray]) -> Content:
    out = Content()
    for name, value in arrays.items():
        if value.dtype.kind in "iufcb":
            out.arrays[name] = value
        else:
            out.other[name] = value.tolist()
    return out


_SAFETENSORS_TYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2",
    "I8": "|i1", "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "|u1", "BOOL": "|b1",
}  # fmt: skip


def _read_safetensors(path: Path) -> Content:
    raw = path.read_bytes()
    (header_size,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + header_size])
    body = memoryview(raw)[8 + header_size :]
    out = Content()
    for name, info in header.items():
        if name == "__metadata__":
            out.other[name] = info
            continue
        start, end = info["data_offsets"]
        kind = info["dtype"]
        if kind == "BF16":  # the top half of a float32
            wide = np.frombuffer(body[start:end], "<u2").astype("<u4") << 16
            values = wide.view("<f4")
        elif kind in _SAFETENSORS_TYPES:
            values = np.frombuffer(body[start:end], _SAFETENSORS_TYPES[kind])
        else:
            raise ValueError(f"tensor {name} has unknown type {kind}")
        out.arrays[name] = values.reshape(info["shape"])
    return out


def _read_tree(path: Path) -> Content:
    out = Content()

    def walk(value: Any, name: str) -> None:
        if isinstance(value, list) and value:
            try:
                array = np.asarray(value)
            except ValueError:  # rows of different length
                array = np.empty(0, dtype=object)
            if array.dtype.kind in "iuf":
                out.arrays[name] = array
                return
            for i, item in enumerate(value):
                walk(item, f"{name}[{i}]")
        elif isinstance(value, dict) and value:
            for key, item in value.items():
                walk(item, f"{name}.{key}" if name else str(key))
        elif isinstance(value, int | float) and not isinstance(value, bool):
            out.arrays[name or "value"] = np.asarray(value)
        else:
            out.other[name or "value"] = value

    walk(configdiff.load_config(path.read_bytes(), path.suffix), "")
    return out


def _read_csv(path: Path) -> Content:
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    out = Content(other={"header": rows[0] if rows else []})
    for i, column in enumerate(zip(*rows[1:], strict=True)):
        name = f"{rows[0][i]}" if i < len(rows[0]) else f"column {i}"
        try:
            out.arrays[name] = np.asarray([float(v) for v in column])
        except ValueError:
            out.other[name] = list(column)
    return out


READERS: dict[str, Callable[[Path], Content]] = {
    ".npz": _read_npz,
    ".npy": _read_npy,
    ".safetensors": _read_safetensors,
    ".json": _read_tree,
    ".yaml": _read_tree,
    ".yml": _read_tree,
    ".toml": _read_tree,
    ".csv": _read_csv,
}


def read_content(path: Path) -> Content | None:
    """The numbers in a file, or None when its format is not one we can read safely."""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        return None
    try:
        return reader(path)
    except (ValueError, KeyError, struct.error, UnicodeDecodeError):
        return None


# ----- comparing -------------------------------------------------------------


def relative_distance(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b|| over the larger norm: 0 for equal arrays, about 1.4 for unrelated ones."""
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    kind = np.complex128 if "c" in (a.dtype.kind, b.dtype.kind) else np.float64
    x, y = np.ravel(a).astype(kind), np.ravel(b).astype(kind)
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.array_equal(x[~finite], y[~finite], equal_nan=True):
        return float("inf")
    x, y = x[finite], y[finite]
    scale = max(np.linalg.norm(x), np.linalg.norm(y)) if x.size else 0.0
    return float(np.linalg.norm(x - y) / scale) if scale else 0.0


def compare_file(
    path: str,
    recorded: Path,
    rebuilt: Sequence[Path],
    rtol: float | None = None,
    ignore: Sequence[str] = (),
) -> FileResult:
    """Compare one recorded file with the same file from one or more rebuilds."""
    if missing := sum(not p.is_file() for p in rebuilt):
        return FileResult(path, DIFFERENT, f"{missing} of {len(rebuilt)} rebuilds did not write it")
    want = hash_file(recorded)
    hashes = [hash_file(p) for p in rebuilt]
    if want in hashes:
        return FileResult(path, IDENTICAL, distance=0.0)
    repeatable = len(set(hashes)) == 1

    a = read_content(recorded)
    others = [read_content(p) for p in rebuilt]
    if a is None or any(o is None for o in others):
        if len(rebuilt) > 1 and not repeatable:
            return FileResult(
                path,
                INCONCLUSIVE,
                "its bytes differ on every rebuild and its format cannot be read; "
                "save weights or metrics in an open format as well (npz, safetensors, json)",
            )
        return FileResult(path, DIFFERENT, "bytes differ, and the format cannot be read")
    contents = [o for o in others if o is not None]

    def skipped(name: str) -> bool:
        return any(fnmatch(f"{path}:{name}", pattern) for pattern in ignore)

    names = {n for n in a.arrays if not skipped(n)}
    plain = {n for n in a.other if not skipped(n)}
    for c in contents:
        odd = names ^ {n for n in c.arrays if not skipped(n)}
        odd |= plain ^ {n for n in c.other if not skipped(n)}
        if odd:
            return FileResult(path, DIFFERENT, f"not in both files: {_some(odd)}")
    changed = {
        n
        for n in plain
        if all(c.other[n] != a.other[n] for c in contents)
        and (len(contents) == 1 or all(c.other[n] == contents[0].other[n] for c in contents))
    }
    if changed:
        return FileResult(path, DIFFERENT, f"values differ: {_some(changed)}")

    varying = {n for n in plain if any(c.other[n] != contents[0].other[n] for c in contents)}
    outcome, worst, worst_spread, far, wild = EQUIVALENT, 0.0, 0.0, [], []
    for name in sorted(names):
        x = a.arrays[name]
        ys = [c.arrays[name] for c in contents]
        spread = max((relative_distance(p, q) for p, q in combinations(ys, 2)), default=0.0)
        distance = statistics.median(relative_distance(x, y) for y in ys)
        worst, worst_spread = max(worst, distance), max(worst_spread, spread)
        if spread > MAX_SPREAD:
            wild.append(name)
            continue
        allowed = max(rtol or 0.0, FACTOR * spread)
        if distance > allowed:
            far.append((distance, name))
    if far:
        outcome = DIFFERENT
        far.sort(reverse=True)
        detail = (
            f"{len(far)} of {len(names)} values are too far off, most of all {far[0][1]} "
            f"(relative distance {far[0][0]:.2g})"
        )
    elif wild:
        outcome = INCONCLUSIVE
        detail = f"rebuilds disagree with each other about {_some(wild)}"
    elif len(contents) > 1 and worst_spread:
        detail = f"relative distance {worst:.2g}, while rebuilds differ by {worst_spread:.2g}"
    else:
        detail = f"largest relative distance {worst:.2g}"
    if varying:
        detail += f"; not compared, as they change on every rebuild: {_some(varying)}"
    return FileResult(path, outcome, detail, worst, worst_spread if len(contents) > 1 else None)


def _some(names: Sequence[str] | set[str]) -> str:
    ordered = sorted(names)
    return ", ".join(ordered[:3]) + (f" and {len(ordered) - 3} more" if len(ordered) > 3 else "")


def overall(results: Sequence[FileResult]) -> str:
    return max((r.outcome for r in results), key=ORDER.index, default=IDENTICAL)
