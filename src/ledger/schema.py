"""Learn what a config file looks like from every version the ledger has recorded.

Nobody writes a schema for a training config, but the history already holds one: which
keys are always there, what type each has, which ones people tune and which have never
been touched. A new config can then be checked before a run is spent on it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from difflib import get_close_matches
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any

from ledger import configdiff

if TYPE_CHECKING:
    from ledger.api import Ledger

MAX_VALUES = 20


@dataclass
class KeyInfo:
    """What the history says about one key. List items share one entry, ``name[]``."""

    key: str
    types: dict[str, int]  # type -> number of config versions that used it
    present: int  # config versions that set the key
    values: list[Any]  # distinct values, oldest first, at most MAX_VALUES
    distinct: int
    low: float | None = None
    high: float | None = None


@dataclass
class ConfigSchema:
    file: str
    versions: int  # distinct contents of the file, not snapshots
    snapshots: int
    keys: dict[str, KeyInfo] = field(default_factory=dict)

    def required(self) -> list[str]:
        return [k for k, i in self.keys.items() if i.present == self.versions]

    def constant(self) -> list[str]:
        """Keys with the same value in every version. Needs at least two versions."""
        if self.versions < 2:
            return []
        return [k for k, i in self.keys.items() if i.distinct == 1 and i.present == self.versions]

    def tuned(self) -> list[str]:
        """Keys whose value has changed, most often changed first."""
        moved = [i for i in self.keys.values() if i.distinct > 1]
        return [i.key for i in sorted(moved, key=lambda i: (-i.distinct, i.key))]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "required": self.required(),
            "constant": self.constant(),
            "tuned": self.tuned(),
        }


@dataclass(frozen=True)
class Finding:
    level: str  # "error": very likely a mistake. "note": new, but plausible.
    key: str
    message: str


def _collapse(key: str) -> str:
    return re.sub(r"\[\d+\]", "[]", key)


def build(file: str, trees: Iterable[Any], snapshots: int = 0) -> ConfigSchema:
    """Schema from parsed versions of one file, oldest first."""
    types: dict[str, Counter[str]] = {}
    present: Counter[str] = Counter()
    values: dict[str, dict[str, Any]] = {}
    versions = 0
    for tree in trees:
        versions += 1
        in_this = set()
        for raw, value in configdiff.flatten(tree).items():
            key = _collapse(raw)
            kind = configdiff.type_name(value)
            if key not in in_this:
                present[key] += 1
                in_this.add(key)
            types.setdefault(key, Counter())[kind] += 1
            values.setdefault(key, {})[f"{kind}:{json.dumps(value, default=str)}"] = value
    schema = ConfigSchema(file, versions, snapshots)
    for key in sorted(present):
        seen = list(values[key].values())
        numbers = [v for v in seen if isinstance(v, int | float) and not isinstance(v, bool)]
        schema.keys[key] = KeyInfo(
            key=key,
            types=dict(types[key]),
            present=present[key],
            values=seen[:MAX_VALUES],
            distinct=len(seen),
            low=min(numbers) if numbers else None,
            high=max(numbers) if numbers else None,
        )
    return schema


def infer(led: Ledger, file: str | None = None) -> dict[str, ConfigSchema]:
    """Schemas of every recorded config file, or one for all that match ``file``."""
    hashes: dict[str, dict[str, None]] = {}
    snapshots: Counter[str] = Counter()
    suffixes: dict[str, str] = {}
    for snap in reversed(led.log()):
        for entry in led.entries(snap.id, "config"):
            suffix = entry.path[entry.path.rfind(".") :].lower()
            if suffix not in configdiff.SUPPORTED_SUFFIXES:
                continue
            if file is None or entry.path == file or fnmatch(entry.path, file):
                name = file or entry.path
                suffixes[name] = suffix
                hashes.setdefault(name, {})[entry.hash] = None
                snapshots[name] += 1
    out = {}
    for path, versions in hashes.items():
        trees = []
        for digest in versions:
            try:
                trees.append(configdiff.load_config(led.read_bytes(digest), suffixes[path]))
            except (configdiff.ConfigParseError, UnicodeDecodeError):
                continue
        if trees:
            out[path] = build(path, trees, snapshots[path])
    return out


def check(schema: ConfigSchema, tree: Any) -> list[Finding]:
    """Compare a new config with the history. Errors first."""
    leaves: dict[str, list[Any]] = {}
    for raw, value in configdiff.flatten(tree).items():
        leaves.setdefault(_collapse(raw), []).append(value)
    found: list[Finding] = []
    missing = [k for k in schema.required() if k not in leaves]
    constant = set(schema.constant())
    for key, values in leaves.items():
        info = schema.keys.get(key)
        if info is None:
            absent = [k for k in schema.keys if k not in leaves]
            close = [k for k in absent if configdiff.names_related(k, key)]
            close = close or get_close_matches(key, absent, n=1)
            if close:
                found.append(Finding("error", key, f"never used before; did you mean {close[0]}?"))
                missing = [k for k in missing if k != close[0]]
            else:
                found.append(Finding("note", key, "never used before"))
            continue
        for value in values:
            kind = configdiff.type_name(value)
            if kind not in info.types and not (kind == "int" and "float" in info.types):
                usual = " or ".join(sorted(info.types))
                found.append(Finding("error", key, f"{value!r} is {kind}, always {usual} so far"))
            elif key in constant and value != info.values[0]:
                found.append(
                    Finding(
                        "note", key, f"was {info.values[0]!r} in all {schema.versions} versions"
                    )
                )
            elif (
                info.low is not None
                and info.high is not None
                and info.distinct > 1
                and isinstance(value, int | float)
                and not isinstance(value, bool)
                and not info.low <= value <= info.high
            ):
                span = f"{info.low:g} to {info.high:g}"
                found.append(Finding("note", key, f"{value!r} is outside {span}, seen so far"))
    found += [Finding("error", k, "missing; every version so far sets it") for k in missing]
    return sorted(found, key=lambda f: (f.level != "error", f.key))
