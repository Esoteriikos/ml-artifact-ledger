"""scikit-learn estimators.

An estimator is stored as three files. ``model.pkl`` is what gets loaded again.
``state.npz`` holds every number the fitted estimator contains and ``params.json`` its
settings and other values. A pickle can only be compared byte by byte; the other two can
be compared number by number, by `ledger verify` and `ledger diff`.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from ledger.adapters import record

SIMPLE = bool | int | float | np.number | np.bool_


def save(estimator: Any, path: Path | str) -> Path:
    """Write a fitted estimator to the folder ``path``."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    numbers, other = state(estimator)
    (path / "model.pkl").write_bytes(pickle.dumps(estimator, protocol=5))
    np.savez(path / "state.npz", **numbers)
    params = {
        "estimator": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "params": {k: _plain(v) for k, v in sorted(estimator.get_params(deep=True).items())},
        "other": other,
    }
    (path / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return path


def load(path: Path | str) -> Any:
    """Load an estimator. This unpickles, so only load models you trust."""
    return pickle.loads((Path(path) / "model.pkl").read_bytes())


def snapshot(
    estimator: Any,
    path: Path | str,
    data: Path | str | None = None,
    config: Path | str | None = None,
    tags: Iterable[str] | None = None,
    message: str | None = None,
) -> str:
    """Save an estimator and record it. Its parameters are the config unless one is given."""
    folder = save(estimator, path).resolve()
    return record(folder, folder, data, config or folder / "params.json", tags, message)


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    return getattr(value, "__qualname__", type(value).__qualname__)


def state(estimator: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Everything inside a fitted estimator by name: the numbers, and the rest."""
    numbers: dict[str, np.ndarray] = {}
    other: dict[str, Any] = {}
    open_objects: set[int] = set()

    def visit(name: str, value: Any) -> None:
        if isinstance(value, np.random.RandomState | np.random.Generator):
            return  # where the random stream has got to is not part of the model
        if isinstance(value, SIMPLE):
            numbers[name] = np.asarray(value)
        elif value is None or isinstance(value, str | bytes):
            other[name] = value if value is None or isinstance(value, str) else value.hex()
        elif isinstance(value, np.ndarray):
            if value.dtype.names:
                for column in value.dtype.names:
                    visit(f"{name}.{column}", value[column])
            elif value.dtype.kind in "iufcb":
                numbers[name] = value
            elif value.dtype.kind == "O":
                for i, item in enumerate(value.ravel()):
                    visit(f"{name}[{i}]", item)
            else:
                other[name] = value.astype(str).tolist()
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(f"{name}.{key}" if name else str(key), value[key])
        elif isinstance(value, list | tuple):
            for i, item in enumerate(value):
                visit(f"{name}[{i}]", item)
        elif isinstance(value, set | frozenset):
            other[name] = sorted(map(str, value))
        elif id(value) in open_objects:
            other[name] = "(contains itself)"
        else:
            inside = _inside(value)
            if inside is None:
                other[name] = getattr(value, "__qualname__", type(value).__qualname__)
                return
            open_objects.add(id(value))
            visit(name, inside)
            open_objects.discard(id(value))

    visit("", estimator)
    other.pop("_sklearn_version", None)
    return numbers, other


def _inside(value: Any) -> dict[str, Any] | None:
    """An object's own contents, or None if it keeps them to itself."""
    if isinstance(value, type) or callable(value) and hasattr(value, "__qualname__"):
        return None
    try:
        found = value.__getstate__()
    except Exception:  # noqa: BLE001  (some compiled classes refuse)
        found = getattr(value, "__dict__", None)
    if isinstance(found, tuple):  # (__dict__, slots)
        found = {k: v for part in found if isinstance(part, dict) for k, v in part.items()}
    return found if isinstance(found, dict) else None
