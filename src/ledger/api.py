"""Public API: ``Ledger`` plus module-level shortcuts that open the ledger in cwd."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ledger import chunking, configdiff, environment
from ledger.db import LedgerDB
from ledger.models import AXES, AxisRecord, Entry, Snapshot
from ledger.store import ObjectStore, Stored, hash_file

LEDGER_DIR = ".ledger"
READ_AHEAD = 8
WORKERS = min(8, os.cpu_count() or 1)
SETTLED_NS = 2_000_000_000  # coarsest common file timestamp (FAT) is 2 seconds
_SKIP_DIRS = {".ledger", ".git", "__pycache__"}


class LedgerError(Exception):
    """Base class; the message always says what to do next."""


class NotInitialized(LedgerError):
    pass


class CheckoutConflict(LedgerError):
    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = conflicts
        shown = "\n".join(f"  {p}" for p in conflicts[:10])
        more = f"\n  ... and {len(conflicts) - 10} more" if len(conflicts) > 10 else ""
        super().__init__(
            f"{len(conflicts)} file(s) differ from the snapshot and would be overwritten:\n"
            f"{shown}{more}\n"
            "Pass force=True (CLI: --force) to overwrite, or into=<dir> (CLI: --into) "
            "to restore somewhere else."
        )


@dataclass
class CheckoutReport:
    snapshot: str
    into: Path
    restored: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)  # present on disk, not in the snapshot

    @property
    def files(self) -> list[Path]:
        return [self.into / p for p in self.restored + self.unchanged]


class Ledger:
    """A ledger rooted at a directory that contains ``.ledger/``."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self.dir = self.root / LEDGER_DIR
        if not self.dir.is_dir():
            raise NotInitialized(
                f"no {LEDGER_DIR}/ in {self.root}; run `ledger init` there or "
                "call ledger.init(root)"
            )
        self.store = ObjectStore(self.dir / "objects")
        self.db = LedgerDB(self.dir / "ledger.db")

    # ----- construction ----------------------------------------------------

    @classmethod
    def init(cls, root: Path | str | None = None) -> Ledger:
        root = Path(root or os.getcwd()).resolve()
        (root / LEDGER_DIR).mkdir(parents=True, exist_ok=True)
        return cls(root)

    @classmethod
    def find(cls, start: Path | str | None = None) -> Ledger:
        """Open the ledger whose ``.ledger/`` is in ``start`` or a parent of it."""
        here = Path(start or os.getcwd()).resolve()
        for candidate in (here, *here.parents):
            if (candidate / LEDGER_DIR).is_dir():
                return cls(candidate)
        raise NotInitialized(
            f"no {LEDGER_DIR}/ found in {here} or its parents; run `ledger init` first"
        )

    def close(self) -> None:
        self.db.close()

    # ----- snapshot --------------------------------------------------------

    def snapshot(
        self,
        data: Path | str | None = None,
        model: Path | str | None = None,
        config: Path | str | None = None,
        tags: Iterable[str] | None = None,
        message: str | None = None,
        rehash: bool = False,
    ) -> str:
        """Record data, model and config files plus code commit and environment.

        Returns the new snapshot id. The user's files are only read, never moved.
        A file whose size and times match its last snapshot is not read again;
        ``rehash`` reads every file regardless.
        """
        given = {"data": data, "model": model, "config": config}
        given = {k: v for k, v in given.items() if v is not None}
        if not given:
            raise LedgerError("nothing to snapshot: pass at least one of data=, model=, config=")

        entries: list[Entry] = []
        axes: dict[str, AxisRecord] = {}
        seen: list[tuple[str, str, str]] = []
        for axis, raw in given.items():
            rel_root, kind, files = self._collect(axis, Path(raw))
            axis_entries = [self._record_file(axis, f, seen, rehash) for f in files]
            entries.extend(axis_entries)
            axes[axis] = AxisRecord(
                axis=axis,
                root=rel_root,
                kind=kind,
                hash=axis_hash(axis_entries),
                files=len(axis_entries),
                bytes=sum(e.size for e in axis_entries),
            )

        env = environment.capture(self.root)
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        parent = self.db.head()
        tag_list = sorted(set(tags or []))
        manifest = {
            "created_at": created_at,
            "parent": parent,
            "message": message,
            "tags": tag_list,
            "axes": {k: v.hash for k, v in axes.items()},
            "environment": env.to_dict(),
        }
        snap_id = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        snap = Snapshot(
            id=snap_id,
            created_at=created_at,
            parent=parent,
            message=message,
            tags=tag_list,
            environment=env,
            axes=axes,
        )
        self.db.insert(snap, entries)
        self.db.remember_files(seen)
        return snap_id

    def _collect(self, axis: str, path: Path) -> tuple[str, str, list[Path]]:
        abs_path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        if not abs_path.exists():
            raise LedgerError(f"{axis}: {path} does not exist")
        try:
            rel_root = abs_path.relative_to(self.root).as_posix()
        except ValueError:
            raise LedgerError(
                f"{axis}: {abs_path} is outside the ledger root {self.root}; "
                "move it inside, or run `ledger init` in a directory that contains it"
            ) from None
        if abs_path.is_file():
            return rel_root, "file", [abs_path]
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(abs_path):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            files.extend(Path(dirpath) / name for name in sorted(filenames))
        return rel_root, "dir", files

    # ----- object storage --------------------------------------------------

    def _has_content(self, digest: str) -> bool:
        return self.store.has(digest) or self.db.has_recipe(digest)

    def _record_file(
        self, axis: str, abs_file: Path, seen: list[tuple[str, str, str]], rehash: bool
    ) -> Entry:
        """Store one file and describe it. Unchanged files are recognised without reading."""
        rel = abs_file.relative_to(self.root).as_posix()
        started = time.time_ns()
        before = abs_file.stat()
        signature = file_signature(before)
        digest = None if rehash else self.db.seen_hash(rel, signature)
        if digest is None or not self._has_content(digest):
            digest, size = self._ingest(abs_file, before.st_size)
            if size != before.st_size or file_signature(abs_file.stat()) != signature:
                raise LedgerError(
                    f"{abs_file} changed while it was being snapshotted; nothing was recorded. "
                    "Run the snapshot again once the file is no longer being written"
                )
            # A file written moments ago could change again without its timestamp moving,
            # so its signature is only trusted once the clock has moved on.
            if started - before.st_mtime_ns > SETTLED_NS:
                seen.append((rel, signature, digest))
        return Entry(axis=axis, path=rel, hash=digest, size=before.st_size)

    def _ingest(self, abs_file: Path, size: int) -> tuple[str, int]:
        """Read a file once, storing it whole or as chunks. Returns its hash and length.

        The hash is taken over the same bytes that are stored, so the two always agree.
        """
        if size < chunking.CHUNK_THRESHOLD:
            stored = self.store.put_bytes(abs_file.read_bytes())
            return stored.hash, stored.size
        hasher = hashlib.sha256()
        recipe: list[tuple[str, int]] = []
        pending: deque[Future[Stored]] = deque()

        def finish_one() -> None:
            chunk = pending.popleft().result()
            recipe.append((chunk.hash, chunk.size))

        with ThreadPoolExecutor(max_workers=WORKERS) as pool, open(abs_file, "rb") as fh:
            for _offset, data in chunking.iter_chunks(fh, pool):
                pending.append(pool.submit(self.store.put_bytes, data))
                hasher.update(data)
                if len(pending) >= READ_AHEAD:
                    finish_one()
            while pending:
                finish_one()
        digest = hasher.hexdigest()
        self.db.put_recipe(digest, recipe)
        return digest, sum(n for _, n in recipe)

    def _iter_content(self, digest: str) -> Iterator[bytes]:
        """Blocks of a stored file, whole or reassembled from its chunks."""
        if self.store.has(digest):
            with self.store.open(digest) as src:
                while block := src.read(1 << 20):
                    yield block
            return
        recipe = self.db.recipe(digest)
        if not recipe:
            raise LedgerError(
                f"object {digest[:12]} is missing from {self.store.root} and has no chunk "
                "recipe; the store may have been deleted or copied without .ledger/ledger.db"
            )
        # Opening a file is the slow part of reading a 1 MiB chunk when a virus scanner
        # checks each open. Read ahead in threads, holding at most READ_AHEAD chunks.
        pending: deque[Future[bytes]] = deque()
        with ThreadPoolExecutor(max_workers=READ_AHEAD) as pool:
            try:
                for chunk_hash, _size in recipe:
                    pending.append(pool.submit(self.store.get_bytes, chunk_hash))
                    if len(pending) >= READ_AHEAD:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()
            finally:
                for future in pending:
                    future.cancel()

    def _restore_file(self, digest: str, target: Path) -> None:
        """Write a stored file to ``target``, replacing it only once the hash checks out."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".ledger-tmp")
        hasher = hashlib.sha256()
        try:
            with open(tmp, "wb") as out:
                for block in self._iter_content(digest):
                    hasher.update(block)
                    out.write(block)
            if hasher.hexdigest() != digest:
                raise LedgerError(
                    f"stored content for {target.name} ({digest[:12]}) is corrupt; {target} was "
                    "left as it was. Restore .ledger/objects/ from a backup"
                )
            os.replace(tmp, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    def read_bytes(self, digest: str) -> bytes:
        """Content of a stored file, whole or reassembled from chunks."""
        return b"".join(self._iter_content(digest))

    def storage_bytes(self) -> int:
        return self.store.stats()["bytes"]

    # ----- read ------------------------------------------------------------

    def get(self, ref: str) -> Snapshot:
        return self.db.get(ref)

    def log(self, limit: int | None = None) -> list[Snapshot]:
        return self.db.list(limit)

    def entries(self, ref: str, axis: str | None = None) -> list[Entry]:
        return self.db.entries(self.db.resolve(ref), axis)

    def lineage(self, hash_prefix: str) -> list[tuple[str, str, str]]:
        """Snapshots whose data, model or config used a content hash.

        The prefix may name a single file's hash or a whole axis hash (the
        value shown by ``ledger log``), so both "which runs used this exact
        dataset directory" and "which runs used this one config file" work.
        """
        return self.db.snapshots_using(hash_prefix)

    def history(self, path: Path | str) -> list[tuple[str, str, str, int]]:
        """Every version of one file: (snapshot id, created_at, hash, size), newest first."""
        rel = self._relative(Path(path))
        return self.db.history(rel)

    def _relative(self, path: Path) -> str:
        abs_path = (self.root / path) if not path.is_absolute() else path
        try:
            return abs_path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    # ----- diff ------------------------------------------------------------

    def diff(self, a: str, b: str, defaults: Path | str | None = None) -> dict[str, Any]:
        """Structured difference between two snapshots on every axis.

        ``defaults`` names a config file holding the program's default values. Keys
        a snapshot's config does not set are then compared as if set to them.
        """
        tree = None
        if defaults is not None:
            path = Path(defaults)
            tree = configdiff.load_config(path.read_bytes(), path.suffix)
        sa, sb = self.db.get(a), self.db.get(b)
        out: dict[str, Any] = {"a": sa.id, "b": sb.id}
        for axis in AXES:
            out[axis] = self._diff_axis(axis, sa, sb, tree)
        out["environment"] = diff_environment(sa.environment.to_dict(), sb.environment.to_dict())
        out["tags"] = {
            "added": sorted(set(sb.tags) - set(sa.tags)),
            "removed": sorted(set(sa.tags) - set(sb.tags)),
        }
        return out

    def _diff_axis(
        self, axis: str, sa: Snapshot, sb: Snapshot, defaults: Any | None = None
    ) -> dict[str, Any]:
        ra, rb = sa.axes.get(axis), sb.axes.get(axis)
        result: dict[str, Any] = {
            "root": {"a": ra.root if ra else None, "b": rb.root if rb else None},
            "hash": {"a": ra.hash if ra else None, "b": rb.hash if rb else None},
            "changed_files": [],
            "added": [],
            "removed": [],
            "unchanged": 0,
        }
        ea = {e.path: e for e in self.db.entries(sa.id, axis)}
        eb = {e.path: e for e in self.db.entries(sb.id, axis)}
        for path in sorted(set(ea) | set(eb)):
            x, y = ea.get(path), eb.get(path)
            if x and not y:
                result["removed"].append({"path": path, "hash": x.hash, "size": x.size})
            elif y and not x:
                result["added"].append({"path": path, "hash": y.hash, "size": y.size})
            elif x.hash != y.hash:
                result["changed_files"].append(
                    {
                        "path": path,
                        "a": {"hash": x.hash, "size": x.size},
                        "b": {"hash": y.hash, "size": y.size},
                    }
                )
            else:
                result["unchanged"] += 1
        result["same"] = (
            not result["added"] and not result["removed"] and not result["changed_files"]
        )
        if axis == "config":
            result["keys"], result["parse_errors"] = self._diff_config_keys(
                result["changed_files"], defaults
            )
        return result

    def _diff_config_keys(
        self, changed: list[dict[str, Any]], defaults: Any | None
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Key-level changes for every changed config file we can parse."""
        keys: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for c in changed:
            path = c["path"]
            suffix = Path(path).suffix.lower()
            if suffix not in configdiff.SUPPORTED_SUFFIXES:
                continue
            try:
                changes = configdiff.diff_config_text(
                    self.read_bytes(c["a"]["hash"]),
                    self.read_bytes(c["b"]["hash"]),
                    suffix,
                    file=path,
                    defaults=defaults,
                )
            except (configdiff.ConfigParseError, UnicodeDecodeError) as exc:
                errors.append({"file": path, "error": str(exc)})
                continue
            keys.extend(k.to_dict() for k in changes)
        return keys, errors

    # ----- checkout --------------------------------------------------------

    def checkout(
        self,
        ref: str,
        into: Path | str | None = None,
        axes: Iterable[str] | None = None,
        force: bool = False,
    ) -> CheckoutReport:
        """Restore a snapshot's files.

        With ``into`` unset, files go back to the paths they were snapshotted
        from under the ledger root. Files on disk that differ from the snapshot
        are never overwritten unless ``force`` is set. Files on disk that the
        snapshot does not contain are left alone and listed in ``extra``.
        """
        snap = self.db.get(ref)
        dest = Path(into).resolve() if into else self.root
        wanted = set(axes) if axes else set(AXES)
        for axis in wanted:
            if axis not in AXES:
                raise LedgerError(f"unknown axis {axis!r}; choose from {', '.join(AXES)}")
        entries = [e for e in self.db.entries(snap.id) if e.axis in wanted]

        conflicts: list[str] = []
        plan: list[tuple[Entry, Path, bool]] = []
        for e in entries:
            target = dest / e.path
            if target.is_file():
                same = target.stat().st_size == e.size and hash_file(target) == e.hash
                if not same and not force:
                    conflicts.append(e.path)
                plan.append((e, target, same))
            else:
                plan.append((e, target, False))
        if conflicts:
            raise CheckoutConflict(conflicts)

        report = CheckoutReport(snapshot=snap.id, into=dest)
        for e, target, same in plan:
            if same:
                report.unchanged.append(e.path)
                continue
            self._restore_file(e.hash, target)
            report.restored.append(e.path)

        snapshot_paths = {e.path for e in entries}
        for axis, rec in snap.axes.items():
            if axis not in wanted or rec.kind != "dir":
                continue
            root_dir = dest / rec.root
            if not root_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for name in filenames:
                    rel = (Path(dirpath) / name).relative_to(dest).as_posix()
                    if rel not in snapshot_paths:
                        report.extra.append(rel)
        report.extra.sort()
        return report


# ----- pure helpers ----------------------------------------------------------


def file_signature(st: os.stat_result) -> str:
    """Changes whenever a file is written: size, inode, modification and change time.

    On Windows the change time is the creation time, which does no harm here.
    """
    return f"{st.st_size}:{st.st_ino}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def axis_hash(entries: list[Entry]) -> str:
    """One hash for a whole axis: sorted (path, hash) pairs, so order on disk is irrelevant."""
    lines = sorted(f"{e.path}\0{e.hash}\n" for e in entries)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def diff_environment(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("python_version", "os", "cpu", "hostname", "git_commit", "git_branch", "git_dirty"):
        if a.get(key) != b.get(key):
            out[key] = {"a": a.get(key), "b": b.get(key)}
    pa, pb = a.get("packages", {}), b.get("packages", {})
    pkgs = {
        "added": {k: pb[k] for k in sorted(set(pb) - set(pa))},
        "removed": {k: pa[k] for k in sorted(set(pa) - set(pb))},
        "changed": {
            k: {"a": pa[k], "b": pb[k]} for k in sorted(set(pa) & set(pb)) if pa[k] != pb[k]
        },
    }
    out["packages"] = pkgs
    out["same"] = not any(pkgs.values()) and len(out) == 1
    return out


# ----- module-level shortcuts (ledger in the current directory) ---------------


def init(root: Path | str | None = None) -> Ledger:
    return Ledger.init(root)


def snapshot(
    data: Path | str | None = None,
    model: Path | str | None = None,
    config: Path | str | None = None,
    tags: Iterable[str] | None = None,
    message: str | None = None,
    root: Path | str | None = None,
    rehash: bool = False,
) -> str:
    return Ledger.find(root).snapshot(data, model, config, tags, message, rehash)


def diff(
    a: str, b: str, root: Path | str | None = None, defaults: Path | str | None = None
) -> dict[str, Any]:
    return Ledger.find(root).diff(a, b, defaults)


def checkout(
    ref: str,
    into: Path | str | None = None,
    axes: Iterable[str] | None = None,
    force: bool = False,
    root: Path | str | None = None,
) -> CheckoutReport:
    return Ledger.find(root).checkout(ref, into, axes, force)


def log(limit: int | None = None, root: Path | str | None = None) -> list[Snapshot]:
    return Ledger.find(root).log(limit)


def uses(hash_prefix: str, root: Path | str | None = None) -> list[tuple[str, str, str]]:
    return Ledger.find(root).lineage(hash_prefix)


def history(path: Path | str, root: Path | str | None = None) -> list[tuple[str, str, str, int]]:
    return Ledger.find(root).history(path)
