"""Record types shared by the database, the API and the CLI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

AXES = ("data", "model", "config")


@dataclass(frozen=True)
class Entry:
    """One file inside a snapshot axis."""

    axis: str
    path: str  # posix path relative to the ledger root
    hash: str
    size: int


@dataclass(frozen=True)
class AxisRecord:
    """The user-supplied root for one axis and the hash over all its entries."""

    axis: str
    root: str  # posix path relative to the ledger root, as the user gave it
    kind: str  # "file" or "dir"
    hash: str  # sha256 over sorted "path\0hash\n" lines
    files: int
    bytes: int


@dataclass
class Environment:
    python_version: str
    packages: dict[str, str]
    os: str
    cpu: str
    hostname: str | None = None
    git_commit: str | None = None
    git_branch: str | None = None
    git_dirty: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Snapshot:
    id: str
    created_at: str
    parent: str | None
    message: str | None
    tags: list[str]
    environment: Environment
    axes: dict[str, AxisRecord] = field(default_factory=dict)

    @property
    def short_id(self) -> str:
        return self.id[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "parent": self.parent,
            "message": self.message,
            "tags": list(self.tags),
            "environment": self.environment.to_dict(),
            "axes": {k: asdict(v) for k, v in self.axes.items()},
        }
