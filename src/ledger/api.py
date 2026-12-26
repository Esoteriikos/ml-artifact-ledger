"""Public API: ``Ledger`` plus module-level shortcuts that open the ledger in cwd."""

from __future__ import annotations

import contextlib
import hashlib
import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ledger import chunking, configdiff, drift, environment, maintenance, schema, verify
from ledger.db import LedgerDB
from ledger.drift import DriftReport
from ledger.locks import Busy, LedgerLock
from ledger.maintenance import CheckReport, GCReport, axis_hash
from ledger.models import AXES, AxisRecord, Entry, Environment, Run, Snapshot
from ledger.remote import Remote, TransferReport
from ledger.schema import ConfigSchema
from ledger.store import ObjectStore, Stored, hash_file
from ledger.verify import VerifyReport

LEDGER_DIR = ".ledger"
READ_AHEAD = 8
WORKERS = min(8, os.cpu_count() or 1)
SMALL_FILE_WORKERS = 16  # they wait for the disk, not for the processor
SETTLED_NS = 2_000_000_000  # coarsest common file timestamp (FAT) is 2 seconds
_SKIP_DIRS = {".ledger", ".git", "__pycache__"}
# A file being restored has this ending until it is complete. An interrupted checkout can
# leave one behind; it is never recorded, and the next checkout replaces it.
PARTIAL = ".ledger-tmp"
_SKIP_CODE_DIRS = {".venv", "venv", "node_modules", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
# Settings that change numeric results. Recorded with every run when they are set.
RUN_ENV = (
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "CUBLAS_WORKSPACE_CONFIG",
)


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
        self.lock = LedgerLock(self.dir / "lock.db")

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
        code: Path | str | None = None,
    ) -> str:
        """Record data, model, config and code files plus the git commit and environment.

        Returns the new snapshot id. The user's files are only read, never moved.
        A file whose size and times match its last snapshot is not read again;
        ``rehash`` reads every file regardless.
        """
        given = {"data": data, "model": model, "config": config, "code": code}
        given = {k: v for k, v in given.items() if v is not None}
        if not given:
            raise LedgerError(
                "nothing to snapshot: pass at least one of data=, model=, config=, code="
            )
        with self.lock.shared():
            axes, entries = self._record_axes(given, given, rehash)
            return self._save(axes, entries, tags, message, environment.capture(self.root))

    def run(
        self,
        command: Sequence[str],
        model: Path | str,
        data: Path | str | None = None,
        config: Path | str | None = None,
        code: Path | str | None = None,
        tags: Iterable[str] | None = None,
        message: str | None = None,
        env: Iterable[str] = (),
    ) -> str:
        """Run ``command`` from the ledger root and record it with its inputs and output.

        Inputs are recorded before the command starts, so the snapshot holds what the
        command read even if it changes them. ``env`` names extra environment variables
        the run depends on; their values are stored, so never name a secret.
        ``python`` means the interpreter running this library, whose packages are the
        ones recorded. Nothing is recorded if the command fails.
        """
        command = list(command)
        if not command:
            raise LedgerError("no command given; put it after `--`, as in `-- python train.py`")
        if Path(command[0]).stem.lower() in ("python", "python3") or command[0] == sys.executable:
            command[0] = "python"
        given = {"data": data, "config": config, "code": code}
        inputs = {k: v for k, v in given.items() if v is not None}
        # Held for the whole run: until the snapshot is saved, nothing refers to its inputs.
        with self.lock.shared():
            return self._run(command, model, given, inputs, tags, message, env)

    def _run(
        self,
        command: list[str],
        model: Path | str,
        given: dict[str, Path | str | None],
        inputs: dict[str, Path | str],
        tags: Iterable[str] | None,
        message: str | None,
        env: Iterable[str],
    ) -> str:
        state = environment.capture(self.root)
        axes, entries = self._record_axes(inputs, given | {"model": model})

        started = time.perf_counter()
        argv = [sys.executable, *command[1:]] if command[0] == "python" else command
        try:
            code_returned = subprocess.run(argv, cwd=self.root, check=False).returncode
        except OSError as exc:
            raise LedgerError(f"could not start {command[0]!r}: {exc}") from None
        duration = time.perf_counter() - started
        if code_returned:
            raise LedgerError(f"the command exited with code {code_returned}; nothing was recorded")

        after, _ = self._record_axes(inputs, given | {"model": model})
        out_axes, out_entries = self._record_axes({"model": model}, given | {"model": model})
        run = Run(
            command=command,
            env={k: os.environ[k] for k in sorted({*RUN_ENV, *env}) if k in os.environ},
            duration_s=round(duration, 3),
            local_packages=environment.local_packages(),
            changed_inputs=[k for k in axes if after[k].hash != axes[k].hash],
        )
        return self._save(axes | out_axes, entries + out_entries, tags, message, state, run)

    def _record_axes(
        self,
        wanted: Mapping[str, Path | str],
        all_axes: Mapping[str, Path | str | None],
        rehash: bool = False,
    ) -> tuple[dict[str, AxisRecord], list[Entry]]:
        """Store the files of each axis in ``wanted``.

        A code folder often contains the other axes, so their paths are left out of it.
        """
        entries: list[Entry] = []
        axes: dict[str, AxisRecord] = {}
        seen: list[tuple[str, str, str]] = []
        others = {(self.root / p).resolve() for k, p in all_axes.items() if p and k != "code"}
        for axis, raw in wanted.items():
            rel_root, kind, files = self._collect(axis, Path(raw))
            if axis == "code":
                files = [f for f in files if not others & {f, *f.parents}]
            axis_entries = self._record_files(axis, files, seen, rehash)
            entries.extend(axis_entries)
            axes[axis] = AxisRecord(
                axis=axis,
                root=rel_root,
                kind=kind,
                hash=axis_hash(axis_entries),
                files=len(axis_entries),
                bytes=sum(e.size for e in axis_entries),
            )
        self.db.remember_files(seen)
        return axes, entries

    def _save(
        self,
        axes: dict[str, AxisRecord],
        entries: list[Entry],
        tags: Iterable[str] | None,
        message: str | None,
        env: Environment,
        run: Run | None = None,
    ) -> str:
        tag_list = sorted(set(tags or []))
        self.store.sync()
        with self.db.writing():  # the parent must still be the newest when we insert
            parent = self.db.head()
            while True:
                created_at = datetime.now(UTC).isoformat(timespec="microseconds")
                snap = Snapshot("", created_at, parent, message, tag_list, env, axes, run)
                snap.id = maintenance.manifest_id(snap.to_dict())
                # Recording the same files again right after deleting them would give the
                # same id if the clock had not moved.
                if not self.db.id_taken(snap.id):
                    break
                time.sleep(0.001)
            self.db.insert(snap, entries)
        return snap.id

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
            skip = _SKIP_DIRS | _SKIP_CODE_DIRS if axis == "code" else _SKIP_DIRS
            dirnames[:] = sorted(d for d in dirnames if d not in skip)
            files.extend(
                Path(dirpath) / name for name in sorted(filenames) if not name.endswith(PARTIAL)
            )
        return rel_root, "dir", files

    def verify(self, ref: str, **options: Any) -> VerifyReport:
        """Rebuild a snapshot's model from its recorded inputs and compare the two.

        See :func:`ledger.verify.verify` for the options.
        """
        with self.lock.shared():
            return verify.verify(self, ref, **options)

    # ----- deleting --------------------------------------------------------

    def delete(self, ref: str) -> str:
        """Delete a snapshot. Its files stay in the store until :meth:`gc`."""
        with self._exclusive():
            snap_id = self.db.resolve(ref)
            self.db.delete(snap_id, datetime.now(UTC).isoformat(timespec="seconds"))
        return snap_id

    def gc(self, dry_run: bool = False) -> GCReport:
        """Remove every stored object that no snapshot needs."""
        with self._exclusive():
            return maintenance.collect_garbage(self, dry_run)

    def check(self) -> CheckReport:
        """Re-read everything the ledger refers to and report what is missing or damaged."""
        with self.lock.shared():
            return maintenance.check(self)

    # ----- sharing ---------------------------------------------------------

    def push(self, remote: str | Remote, refs: Iterable[str] = ()) -> TransferReport:
        """Upload snapshots to ``s3://bucket/prefix``: all of them, or those named."""
        return (Remote(remote) if isinstance(remote, str) else remote).push(self, refs)

    def pull(self, remote: str | Remote, refs: Iterable[str] = ()) -> TransferReport:
        """Download snapshots from ``s3://bucket/prefix``: all of them, or those named."""
        return (Remote(remote) if isinstance(remote, str) else remote).pull(self, refs)

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[None]:
        try:
            with self.lock.exclusive():
                yield
        except Busy as exc:
            raise LedgerError(
                f"{exc}. A snapshot, run or checkout is in progress; try again when it is done"
            ) from None

    # ----- object storage --------------------------------------------------

    def _has_content(self, digest: str) -> bool:
        return self.store.has(digest) or self.db.has_recipe(digest)

    def _record_files(
        self, axis: str, files: list[Path], seen: list[tuple[str, str, str]], rehash: bool
    ) -> list[Entry]:
        """Store files and describe them. Unchanged ones are recognised without reading.

        Small files are stored several at a time: each new object is flushed to disk, and
        waiting for those flushes one after the other would take most of the time.
        """
        entries: list[Entry] = []
        pending: deque[tuple[int, str, int, Path, Future[tuple[str, int]]]] = deque()

        def finish_one() -> None:
            index, signature, started, path, result = pending.popleft()
            digest, size = result.result()
            entry = entries[index] = replace(entries[index], hash=digest)
            after = path.stat()
            if size != entry.size or file_signature(after) != signature:
                raise LedgerError(
                    f"{path} changed while it was being snapshotted; nothing was recorded. "
                    "Run the snapshot again once the file is no longer being written"
                )
            # A file written moments ago could change again without its timestamp moving,
            # so its signature is only trusted once the clock has moved on.
            if started - after.st_mtime_ns > SETTLED_NS:
                seen.append((entry.path, signature, entry.hash))

        with ThreadPoolExecutor(max_workers=SMALL_FILE_WORKERS) as pool:
            for path in files:
                started = time.time_ns()
                before = path.stat()
                signature = file_signature(before)
                rel = path.relative_to(self.root).as_posix()
                known = None if rehash else self.db.seen_hash(rel, signature)
                entries.append(Entry(axis, rel, known or "", before.st_size))
                if known and self._has_content(known):
                    continue
                if before.st_size < chunking.CHUNK_THRESHOLD:
                    result = pool.submit(self._ingest, path, before.st_size)
                else:  # uses threads of its own, and the database, which stays on this one
                    result = Future()
                    result.set_result(self._ingest(path, before.st_size))
                pending.append((len(entries) - 1, signature, started, path, result))
                if len(pending) >= 2 * SMALL_FILE_WORKERS:
                    finish_one()
            while pending:
                finish_one()
        return entries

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
        tmp = target.with_name(target.name + PARTIAL)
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

    def schema(self, file: str | None = None) -> dict[str, ConfigSchema]:
        """What each config file looks like, learned from every recorded version of it.

        ``file`` may be a pattern such as ``runs/*/config.yaml``, to learn from all the
        files it matches together.
        """
        return schema.infer(self, file)

    def drift(
        self,
        ref: str,
        service: str | dict[str, Any],
        defaults: Path | str | None = None,
        packages: bool = True,
    ) -> DriftReport:
        """Compare a running service with a snapshot.

        ``service`` is the address of its ``/ledger`` report, or the report itself.
        """
        live = drift.fetch(service) if isinstance(service, str) else service
        return drift.compare(self, ref, live, defaults, packages)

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
        # Runs that each write to a folder of their own are compared file by file inside it.
        moved = bool(ra and rb and ra.root != rb.root and ra.kind == rb.kind)
        ea = {_below(e.path, ra if moved else None): e for e in self.db.entries(sa.id, axis)}
        eb = {_below(e.path, rb if moved else None): e for e in self.db.entries(sb.id, axis)}
        for name in sorted(set(ea) | set(eb)):
            x, y = ea.get(name), eb.get(name)
            path = (y or x).path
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

    def _is_on_disk(self, entry: Entry, path: Path) -> bool:
        """Whether a file has the recorded content, read only if the ledger cannot tell."""
        st = path.stat()
        if st.st_size != entry.size:
            return False
        known = None
        if path.is_relative_to(self.root):
            rel = path.relative_to(self.root).as_posix()
            known = self.db.seen_hash(rel, file_signature(st))
        return (known or hash_file(path)) == entry.hash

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
        with self.lock.shared():
            return self._checkout(ref, into, axes, force)

    def _checkout(
        self, ref: str, into: Path | str | None, axes: Iterable[str] | None, force: bool
    ) -> CheckoutReport:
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
                same = self._is_on_disk(e, target)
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
            if axis not in wanted or rec.kind != "dir" or axis == "code":
                continue
            root_dir = dest / rec.root
            if not root_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for name in filenames:
                    if name.endswith(PARTIAL):
                        continue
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


def _below(path: str, root: AxisRecord | None) -> str:
    """A file's place inside the folder that was recorded, or its full path without one."""
    if root is None:
        return path
    return "" if root.kind == "file" else path.removeprefix(root.root.rstrip("/") + "/")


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
    code: Path | str | None = None,
) -> str:
    return Ledger.find(root).snapshot(data, model, config, tags, message, rehash, code)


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
