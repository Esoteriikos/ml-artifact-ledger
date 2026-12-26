"""Structured diff of configuration files.

Two configs are parsed and compared as trees, so the diff is a list of key
paths that were added, removed, changed in value or changed in type. Comment
edits, key reordering and whitespace produce no diff; ``1`` vs ``1.0`` vs
``"1"`` vs ``true`` do, because they are different types.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass
from typing import Any

import yaml

SUPPORTED_SUFFIXES = {".yaml", ".yml", ".json", ".toml"}


class ConfigParseError(ValueError):
    pass


@dataclass(frozen=True)
class KeyChange:
    op: str  # added | removed | changed | type_changed
    key: str  # dotted path, list items as name[i]
    old: Any = None
    new: Any = None
    old_type: str | None = None
    new_type: str | None = None
    file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(text: str | bytes, suffix: str) -> Any:
    """Parse by file extension. Returns the document root (usually a dict)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    suffix = suffix.lower()
    try:
        if suffix in (".yaml", ".yml"):
            return yaml.safe_load(text)
        if suffix == ".json":
            return json.loads(text)
        if suffix == ".toml":
            return tomllib.loads(text)
    except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigParseError(f"could not parse {suffix} config: {exc}") from exc
    raise ConfigParseError(
        f"unsupported config type {suffix!r}; supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):  # before int: bool is a subclass of int
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list | tuple):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Leaves of a config tree keyed by dotted path. Empty containers are leaves."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict) and obj:
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, key))
    elif isinstance(obj, list | tuple) and obj:
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix or "<root>"] = obj
    return out


def diff_trees(a: Any, b: Any, file: str | None = None) -> list[KeyChange]:
    fa, fb = flatten(a), flatten(b)
    changes: list[KeyChange] = []
    for key in sorted(set(fa) | set(fb)):
        in_a, in_b = key in fa, key in fb
        if in_a and not in_b:
            changes.append(
                KeyChange("removed", key, old=fa[key], old_type=type_name(fa[key]), file=file)
            )
        elif in_b and not in_a:
            changes.append(
                KeyChange("added", key, new=fb[key], new_type=type_name(fb[key]), file=file)
            )
        else:
            x, y = fa[key], fb[key]
            tx, ty = type_name(x), type_name(y)
            if tx != ty:
                changes.append(KeyChange("type_changed", key, x, y, tx, ty, file))
            elif x != y:
                changes.append(KeyChange("changed", key, x, y, tx, ty, file))
    return changes


def diff_config_text(
    a: str | bytes, b: str | bytes, suffix: str, file: str | None = None
) -> list[KeyChange]:
    return diff_trees(load_config(a, suffix), load_config(b, suffix), file)
