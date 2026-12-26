"""Delete snapshots, reclaim space, and check that everything recorded is still there."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ledger.models import Entry
from ledger.store import TMP_PREFIX

if TYPE_CHECKING:
    from ledger.api import Ledger


@dataclass
class GCReport:
    objects: int = 0
    bytes: int = 0
    recipes: int = 0  # chunk lists of files no snapshot holds
    leftovers: int = 0  # partial files and folders of interrupted commands
    kept: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckReport:
    snapshots: int = 0
    files: int = 0
    objects: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def collect_garbage(led: Ledger, dry_run: bool = False) -> GCReport:
    """Remove every object that no snapshot needs.

    The caller holds the exclusive lock. Order matters if this is interrupted: chunk
    lists go first, in one transaction, and chunks after. The other way round, a crash
    would leave a list that promises chunks which are gone, and the next snapshot of
    that file would trust it.
    """
    report = GCReport(dry_run=dry_run)
    report.recipes = led.db.drop_unused_recipes(dry_run)
    live = led.db.live_objects()
    for folder in sorted(p for p in led.store.root.iterdir() if p.is_dir()):
        for path in sorted(folder.iterdir()):
            if path.name.startswith(TMP_PREFIX):
                report.leftovers += 1
            elif folder.name + path.name in live:
                report.kept += 1
                continue
            else:
                report.objects += 1
                report.bytes += path.stat().st_size
            if not dry_run:
                path.unlink()
    scratch = led.dir / "tmp"
    if scratch.is_dir():
        for path in scratch.iterdir():
            report.leftovers += 1
            if not dry_run:
                _remove(path)
    return report


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def check(led: Ledger) -> CheckReport:
    """Re-read every object any snapshot needs, and recompute every snapshot id."""
    report = CheckReport()
    state: dict[str, str | None] = {}  # object -> problem, or None when sound

    def problem(digest: str) -> str | None:
        if digest not in state:
            if not led.store.has(digest):
                state[digest] = "is missing"
            elif not led.store.verify(digest):
                state[digest] = "is damaged"
            else:
                state[digest] = None
        return state[digest]

    files: dict[str, str | None] = {}

    def file_problem(digest: str) -> str | None:
        """Chunks can all be sound and still not add up to the file, so join them."""
        if digest in files:
            return files[digest]
        if led.store.has(digest):
            files[digest] = problem(digest)
            return files[digest]
        recipe = led.db.recipe(digest)
        bad = [f"chunk {h[:12]} {why}" for h, _ in recipe if (why := problem(h))]
        if not recipe:
            files[digest] = "is missing"
        elif bad:
            files[digest] = bad[0]
        else:
            whole = hashlib.sha256()
            for chunk, _size in recipe:
                whole.update(led.store.get_bytes(chunk))
            files[digest] = None if whole.hexdigest() == digest else "has a wrong chunk list"
        return files[digest]

    for snap in led.log():
        report.snapshots += 1
        if manifest_id(snap.to_dict()) != snap.id:
            report.problems.append(f"snapshot {snap.short_id}: its record was altered")
        for entry in led.entries(snap.id):
            if why := file_problem(entry.hash):
                report.problems.append(f"snapshot {snap.short_id}: {entry.path} {why}")
    report.files, report.objects = len(files), len(state)
    return report


def manifest_id(record: dict[str, Any]) -> str:
    """The id a snapshot must have: a hash over everything it records."""
    manifest = {k: record[k] for k in ("created_at", "parent", "message", "tags", "environment")}
    manifest["axes"] = {k: v["hash"] for k, v in record["axes"].items()}
    if record.get("run"):
        manifest["run"] = record["run"]
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def axis_hash(entries: list[Entry]) -> str:
    """One hash for a whole axis: sorted (path, hash) pairs, so order on disk is irrelevant."""
    lines = sorted(f"{e.path}\0{e.hash}\n" for e in entries)
    return hashlib.sha256("".join(lines).encode()).hexdigest()
