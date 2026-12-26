"""Structured diff of configuration files.

Two configs are parsed and compared as trees, so the diff is a list of key
paths that were added, removed, changed in value or changed in type. Comment
edits, key reordering and whitespace produce no diff; ``1`` vs ``1.0`` vs
``"1"`` vs ``true`` do, because they are different types.

A key that disappears while another appears with the same value and a related
name is reported as one rename. Given the program's defaults, a key that is not
set counts as set to its default, so writing a default out in full is no change.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

import yaml

SUPPORTED_SUFFIXES = {".yaml", ".yml", ".json", ".toml"}


class ConfigParseError(ValueError):
    pass


@dataclass(frozen=True)
class KeyChange:
    op: str  # added | removed | changed | type_changed | renamed
    key: str  # dotted path, list items as name[i]
    old: Any = None
    new: Any = None
    old_type: str | None = None
    new_type: str | None = None
    file: str | None = None
    old_key: str | None = None  # set for renamed
    old_is_default: bool = False  # the old side did not set the key
    new_is_default: bool = False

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
    if not prefix and (obj is None or obj == {}):
        return out  # an empty file sets nothing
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


def fill_defaults(leaves: dict[str, Any], defaults: dict[str, Any]) -> set[str]:
    """Add default leaves the config does not set. Returns the keys that were added.

    Lists are replaced as a whole, never merged, and a key set to a plain value
    (``optimizer: null``) hides every default below it.
    """
    filled = set()
    explicit = set(leaves)
    lists = {k[: k.index("[")] for k in explicit if "[" in k}
    for key, value in defaults.items():
        if key in explicit:
            continue
        parents = [key[: m.start()] for m in re.finditer(r"[.\[]", key)]
        if any(p in lists or (p in leaves and leaves[p] != {}) for p in parents):
            continue
        if any(k.startswith((key + ".", key + "[")) for k in explicit):
            continue
        for parent in parents:
            leaves.pop(parent, None)  # ``optimizer: {}`` now has members
        leaves[key] = value
        filled.add(key)
    return filled


def names_related(old: str, new: str) -> bool:
    """Whether one key name could be the other after a rename.

    Moved to another section, spelled similarly, qualified (seed, random_seed) or
    abbreviated (lr, learning_rate).
    """
    a, b = old.rsplit(".", 1)[-1].lower(), new.rsplit(".", 1)[-1].lower()
    if a == b:
        return True
    for short, long in ((a, b), (b, a)):
        words = [w for w in re.split(r"[_\-]", long) if w]
        if len(words) > 1 and short == "".join(w[0] for w in words):
            return True
        if set(re.split(r"[_\-]", short)) <= set(words):
            return True
    return SequenceMatcher(None, a, b).ratio() >= 0.6


def _pair_renames(changes: list[KeyChange]) -> list[KeyChange]:
    """Join a removed and an added key into one rename when the match is unambiguous."""
    removed = [c for c in changes if c.op == "removed" and "[" not in c.key]
    added = [c for c in changes if c.op == "added" and "[" not in c.key]

    def matches(r: KeyChange, a: KeyChange) -> bool:
        return r.old_type == a.new_type and r.old == a.new and names_related(r.key, a.key)

    out = list(changes)
    for r in removed:
        options = [a for a in added if matches(r, a)]
        if len(options) != 1 or sum(matches(x, options[0]) for x in removed) != 1:
            continue
        a = options[0]
        out.remove(r)
        out[out.index(a)] = KeyChange(
            "renamed", a.key, r.old, a.new, r.old_type, a.new_type, a.file, old_key=r.key
        )
    return out


def diff_trees(
    a: Any, b: Any, file: str | None = None, defaults: Any | None = None
) -> list[KeyChange]:
    fa, fb = flatten(a), flatten(b)
    filled_a: set[str] = set()
    filled_b: set[str] = set()
    if defaults is not None:
        fd = flatten(defaults)
        filled_a, filled_b = fill_defaults(fa, fd), fill_defaults(fb, fd)
    changes: list[KeyChange] = []
    for key in sorted(set(fa) | set(fb)):
        if key not in fb:
            changes.append(
                KeyChange("removed", key, old=fa[key], old_type=type_name(fa[key]), file=file)
            )
        elif key not in fa:
            changes.append(
                KeyChange("added", key, new=fb[key], new_type=type_name(fb[key]), file=file)
            )
        else:
            x, y = fa[key], fb[key]
            tx, ty = type_name(x), type_name(y)
            if tx == ty and x == y:
                continue
            op = "changed" if tx == ty else "type_changed"
            changes.append(
                KeyChange(
                    op,
                    key,
                    x,
                    y,
                    tx,
                    ty,
                    file,
                    old_is_default=key in filled_a,
                    new_is_default=key in filled_b,
                )
            )
    return _pair_renames(changes)


def diff_config_text(
    a: str | bytes,
    b: str | bytes,
    suffix: str,
    file: str | None = None,
    defaults: Any | None = None,
) -> list[KeyChange]:
    return diff_trees(load_config(a, suffix), load_config(b, suffix), file, defaults)
