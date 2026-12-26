"""SQLite ledger: one row per snapshot, one row per file per axis."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

from ledger.models import AxisRecord, Entry, Environment, Run, Snapshot

SCHEMA_VERSION = 3
MIN_PREFIX = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    id             TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL,
    parent         TEXT REFERENCES snapshots(id),
    message        TEXT,
    tags           TEXT NOT NULL DEFAULT '[]',
    git_commit     TEXT,
    git_branch     TEXT,
    git_dirty      INTEGER,
    python_version TEXT NOT NULL,
    packages       TEXT NOT NULL,
    os             TEXT NOT NULL,
    cpu            TEXT NOT NULL,
    hostname       TEXT
);
CREATE TABLE IF NOT EXISTS axes (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    axis        TEXT NOT NULL CHECK (axis IN ('data', 'model', 'config', 'code')),
    root        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('file', 'dir')),
    hash        TEXT NOT NULL,
    files       INTEGER NOT NULL,
    bytes       INTEGER NOT NULL,
    PRIMARY KEY (snapshot_id, axis)
);
CREATE INDEX IF NOT EXISTS axes_hash ON axes(hash);
CREATE TABLE IF NOT EXISTS entries (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    axis        TEXT NOT NULL,
    path        TEXT NOT NULL,
    hash        TEXT NOT NULL,
    size        INTEGER NOT NULL,
    PRIMARY KEY (snapshot_id, axis, path)
);
CREATE INDEX IF NOT EXISTS entries_hash ON entries(hash);
CREATE TABLE IF NOT EXISTS chunks (
    file_hash  TEXT NOT NULL,
    idx        INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    size       INTEGER NOT NULL,
    PRIMARY KEY (file_hash, idx)
);
CREATE INDEX IF NOT EXISTS chunks_chunk ON chunks(chunk_hash);
CREATE TABLE IF NOT EXISTS runs (
    snapshot_id TEXT PRIMARY KEY REFERENCES snapshots(id),
    record      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verifications (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
    at          TEXT NOT NULL,
    verdict     TEXT NOT NULL,
    report      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS verifications_snapshot ON verifications(snapshot_id);
CREATE TABLE IF NOT EXISTS deleted (
    snapshot_id TEXT PRIMARY KEY REFERENCES snapshots(id),
    at          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS seen_files (
    path      TEXT PRIMARY KEY,
    signature TEXT NOT NULL,
    hash      TEXT NOT NULL
);
"""


class AmbiguousId(LookupError):
    pass


class UnknownId(LookupError):
    pass


def _connect(path: Path, patience: float = 5.0) -> sqlite3.Connection:
    """Open the database, waiting for a process that is still being ended.

    On Windows, killing Python in a virtual environment ends its launcher first. For some
    milliseconds the interpreter still has the write-ahead log mapped, and SQLite cannot
    shorten it.
    """
    deadline = time.monotonic() + patience
    while True:
        conn = sqlite3.connect(path, timeout=60)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            return conn
        except sqlite3.OperationalError as exc:
            conn.close()
            in_use = exc.sqlite_errorcode == sqlite3.SQLITE_IOERR_TRUNCATE
            if not in_use or time.monotonic() > deadline:
                raise
            time.sleep(0.02)


class LedgerDB:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.conn = _connect(self.path)
        self._migrate()
        with self.conn:
            self.conn.executescript(_SCHEMA)
            self.conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def _migrate(self) -> None:
        """Bring a ledger written by an older version up to date, or refuse a newer one."""
        if not self.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone():
            return
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        version = int(row["value"]) if row else SCHEMA_VERSION
        if version > SCHEMA_VERSION:
            self.conn.close()
            raise RuntimeError(
                f"{self.path} was written by a newer version of ml-artifact-ledger "
                f"(schema {version}, this one reads {SCHEMA_VERSION}); upgrade the package"
            )
        if version < 3:  # the axes table did not allow a code axis
            self.conn.executescript(
                """BEGIN IMMEDIATE;
                   ALTER TABLE axes RENAME TO axes_old;
                   DROP INDEX IF EXISTS axes_hash;
                   CREATE TABLE axes (
                       snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
                       axis        TEXT NOT NULL
                                   CHECK (axis IN ('data', 'model', 'config', 'code')),
                       root        TEXT NOT NULL,
                       kind        TEXT NOT NULL CHECK (kind IN ('file', 'dir')),
                       hash        TEXT NOT NULL,
                       files       INTEGER NOT NULL,
                       bytes       INTEGER NOT NULL,
                       PRIMARY KEY (snapshot_id, axis)
                   );
                   INSERT INTO axes SELECT * FROM axes_old;
                   DROP TABLE axes_old;
                   UPDATE meta SET value = '3' WHERE key = 'schema_version';
                   COMMIT;"""
            )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> LedgerDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ----- meta ------------------------------------------------------------

    def head(self) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'head'").fetchone()
        return row["value"] if row else None

    # ----- write -----------------------------------------------------------

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        """Hold the write lock from the first read on, so nothing changes in between."""
        if self.conn.in_transaction:  # already inside one
            yield
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.conn.rollback()
            raise
        self.conn.commit()

    def insert(self, snap: Snapshot, entries: list[Entry]) -> None:
        env = snap.environment
        with self.writing():
            self.conn.execute(
                """INSERT INTO snapshots
                   (id, created_at, parent, message, tags, git_commit, git_branch, git_dirty,
                    python_version, packages, os, cpu, hostname)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    snap.id,
                    snap.created_at,
                    snap.parent,
                    snap.message,
                    json.dumps(snap.tags),
                    env.git_commit,
                    env.git_branch,
                    None if env.git_dirty is None else int(env.git_dirty),
                    env.python_version,
                    json.dumps(env.packages, sort_keys=True),
                    env.os,
                    env.cpu,
                    env.hostname,
                ),
            )
            self.conn.executemany(
                "INSERT INTO axes VALUES (?,?,?,?,?,?,?)",
                [
                    (snap.id, a.axis, a.root, a.kind, a.hash, a.files, a.bytes)
                    for a in snap.axes.values()
                ],
            )
            self.conn.executemany(
                "INSERT INTO entries VALUES (?,?,?,?,?)",
                [(snap.id, e.axis, e.path, e.hash, e.size) for e in entries],
            )
            if snap.run:
                self.conn.execute(
                    "INSERT INTO runs VALUES (?,?)", (snap.id, json.dumps(snap.run.to_dict()))
                )
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES ('head', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (snap.id,),
            )

    def insert_pulled(self, snap: Snapshot, entries: list[Entry]) -> None:
        """Add a snapshot made elsewhere. HEAD keeps pointing at local work, if any."""
        with self.writing():
            head = self.head()
            # A bare record may stand in for this snapshot, and others may name it as parent.
            self.conn.execute("PRAGMA defer_foreign_keys = ON")
            self.conn.execute("DELETE FROM deleted WHERE snapshot_id = ?", (snap.id,))
            self.conn.execute("DELETE FROM snapshots WHERE id = ?", (snap.id,))
            self.insert(snap, entries)
            if snap.parent and not self.id_taken(snap.parent):
                self.conn.execute(
                    "INSERT INTO snapshots (id, created_at, tags, python_version, packages, os, "
                    "cpu, hostname) VALUES (?, ?, '[]', '', '{}', '', '', '')",
                    (snap.parent, snap.created_at),
                )
                self.conn.execute(
                    "INSERT INTO deleted VALUES (?,?)", (snap.parent, snap.created_at)
                )
            if head:
                self.conn.execute("UPDATE meta SET value = ? WHERE key = 'head'", (head,))

    # ----- verifications ---------------------------------------------------

    def add_verification(self, snapshot_id: str, at: str, verdict: str, report: dict) -> None:
        with self.writing():
            self.conn.execute(
                "INSERT INTO verifications VALUES (?,?,?,?)",
                (snapshot_id, at, verdict, json.dumps(report)),
            )

    def verifications(self, snapshot_id: str) -> list[dict]:
        """Reports of every attempt to rebuild a snapshot, newest first."""
        rows = self.conn.execute(
            "SELECT report FROM verifications WHERE snapshot_id = ? ORDER BY rowid DESC",
            (snapshot_id,),
        )
        return [json.loads(r["report"]) for r in rows]

    # ----- unchanged files -------------------------------------------------

    def seen_hash(self, path: str, signature: str) -> str | None:
        """Hash of ``path`` when last recorded, if its size and times are still the same."""
        row = self.conn.execute(
            "SELECT hash FROM seen_files WHERE path = ? AND signature = ?", (path, signature)
        ).fetchone()
        return row["hash"] if row else None

    def remember_files(self, seen: list[tuple[str, str, str]]) -> None:
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO seen_files VALUES (?,?,?)", seen)

    # ----- chunk recipes ---------------------------------------------------

    def has_recipe(self, file_hash: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM chunks WHERE file_hash = ? LIMIT 1", (file_hash,)
        ).fetchone()
        return row is not None

    def put_recipe(self, file_hash: str, chunks: list[tuple[str, int]]) -> None:
        with self.writing():
            self.conn.executemany(
                "INSERT OR IGNORE INTO chunks VALUES (?,?,?,?)",
                [(file_hash, i, h, size) for i, (h, size) in enumerate(chunks)],
            )

    def recipe(self, file_hash: str) -> list[tuple[str, int]]:
        rows = self.conn.execute(
            "SELECT chunk_hash, size FROM chunks WHERE file_hash = ? ORDER BY idx", (file_hash,)
        ).fetchall()
        return [(r["chunk_hash"], r["size"]) for r in rows]

    def chunk_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    # ----- read ------------------------------------------------------------

    def id_taken(self, snapshot_id: str) -> bool:
        """Whether a snapshot has this id, deleted ones included."""
        row = self.conn.execute("SELECT 1 FROM snapshots WHERE id = ?", (snapshot_id,)).fetchone()
        return row is not None

    def resolve(self, ref: str) -> str:
        """Turn HEAD, a tag, a full id or a unique start of one into a full id."""
        if ref.upper() == "HEAD":
            head = self.head()
            if head is None:
                raise UnknownId("the ledger has no snapshots yet; run `ledger snapshot`")
            return head
        # Tags come before prefixes: a tag such as "beta1" or "2024" is also a valid start
        # of an id, and picking a random snapshot for it would be silent and wrong.
        tagged = self.conn.execute(
            "SELECT snapshots.id FROM snapshots, json_each(snapshots.tags) "
            "WHERE json_each.value = ? AND snapshots.id NOT IN (SELECT snapshot_id FROM deleted) "
            "ORDER BY created_at DESC, snapshots.rowid DESC LIMIT 1",
            (ref,),
        ).fetchone()
        if tagged:
            return tagged["id"]
        if len(ref) >= MIN_PREFIX and set(ref) <= set("0123456789abcdef"):
            rows = self.conn.execute(
                "SELECT id FROM snapshots WHERE id LIKE ? "
                "AND id NOT IN (SELECT snapshot_id FROM deleted) LIMIT 2",
                (ref + "%",),
            ).fetchall()
            if len(rows) == 1:
                return rows[0]["id"]
            if rows:
                raise AmbiguousId(
                    f"{ref!r} matches several snapshots; give more characters of the id"
                )
        raise UnknownId(f"no snapshot with id or tag {ref!r}; run `ledger log` to list them")

    def get(self, ref: str) -> Snapshot:
        full = self.resolve(ref)
        row = self.conn.execute("SELECT * FROM snapshots WHERE id = ?", (full,)).fetchone()
        return self._snapshot_from_row(row)

    def entries(self, snapshot_id: str, axis: str | None = None) -> list[Entry]:
        sql = "SELECT axis, path, hash, size FROM entries WHERE snapshot_id = ?"
        params: tuple = (snapshot_id,)
        if axis:
            sql += " AND axis = ?"
            params += (axis,)
        sql += " ORDER BY axis, path"
        return [Entry(**dict(r)) for r in self.conn.execute(sql, params)]

    def list(self, limit: int | None = None) -> list[Snapshot]:
        sql = (
            "SELECT * FROM snapshots WHERE id NOT IN (SELECT snapshot_id FROM deleted) "
            "ORDER BY created_at DESC, rowid DESC"
        )
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._snapshot_from_row(r) for r in self.conn.execute(sql)]

    def count(self) -> int:
        return self.conn.execute(
            "SELECT (SELECT COUNT(*) FROM snapshots) - (SELECT COUNT(*) FROM deleted)"
        ).fetchone()[0]

    def snapshots_using(self, digest_prefix: str) -> list[tuple[str, str, str]]:
        """(snapshot_id, axis, path_or_root) for every use of a hash prefix.

        Matches both whole-axis hashes and single-file hashes, so a user can
        ask which snapshots used a given dataset or a given config file.
        """
        like = digest_prefix + "%"
        rows = self.conn.execute(
            """SELECT snapshot_id, axis, root AS path FROM axes WHERE hash LIKE ?
               UNION
               SELECT snapshot_id, axis, path FROM entries WHERE hash LIKE ?
               ORDER BY snapshot_id, axis, path""",
            (like, like),
        ).fetchall()
        return [(r["snapshot_id"], r["axis"], r["path"]) for r in rows]

    def history(self, path: str) -> list[tuple[str, str, str, int]]:
        """(snapshot_id, created_at, hash, size) per snapshot holding ``path``, newest first."""
        rows = self.conn.execute(
            """SELECT e.snapshot_id, s.created_at, e.hash, e.size
               FROM entries e JOIN snapshots s ON s.id = e.snapshot_id
               WHERE e.path = ? ORDER BY s.created_at DESC, s.rowid DESC""",
            (path,),
        ).fetchall()
        return [(r["snapshot_id"], r["created_at"], r["hash"], r["size"]) for r in rows]

    # ----- deleting --------------------------------------------------------

    def delete(self, snapshot_id: str, at: str) -> None:
        """Forget a snapshot's contents.

        Its bare record stays, unlisted, because the ids of later snapshots include it.
        """
        with self.writing():
            for table in ("entries", "axes", "runs", "verifications"):
                self.conn.execute(f"DELETE FROM {table} WHERE snapshot_id = ?", (snapshot_id,))
            self.conn.execute("INSERT INTO deleted VALUES (?,?)", (snapshot_id, at))
            if self.head() == snapshot_id:
                newest = self.list(limit=1)
                if newest:
                    self.conn.execute(
                        "UPDATE meta SET value = ? WHERE key = 'head'", (newest[0].id,)
                    )
                else:
                    self.conn.execute("DELETE FROM meta WHERE key = 'head'")

    def drop_unused_recipes(self, dry_run: bool = False) -> int:
        """Delete the chunk lists of files no snapshot holds. Returns how many files."""
        unused = "file_hash NOT IN (SELECT hash FROM entries)"
        count = self.conn.execute(
            f"SELECT COUNT(DISTINCT file_hash) FROM chunks WHERE {unused}"
        ).fetchone()[0]
        if not dry_run:
            with self.writing():
                self.conn.execute(f"DELETE FROM chunks WHERE {unused}")
                self.conn.execute(
                    "DELETE FROM seen_files WHERE hash NOT IN (SELECT hash FROM entries)"
                )
        return count

    def live_objects(self) -> set[str]:
        """Names of every object some snapshot needs, as a whole file or as a chunk."""
        rows = self.conn.execute(
            "SELECT hash FROM entries UNION SELECT chunk_hash FROM chunks "
            "WHERE file_hash IN (SELECT hash FROM entries)"
        )
        return {r["hash"] for r in rows}

    # ----- helpers ---------------------------------------------------------

    def _snapshot_from_row(self, row: sqlite3.Row) -> Snapshot:
        env = Environment(
            python_version=row["python_version"],
            packages=json.loads(row["packages"]),
            os=row["os"],
            cpu=row["cpu"],
            hostname=row["hostname"],
            git_commit=row["git_commit"],
            git_branch=row["git_branch"],
            git_dirty=None if row["git_dirty"] is None else bool(row["git_dirty"]),
        )
        axes = {
            r["axis"]: AxisRecord(
                axis=r["axis"],
                root=r["root"],
                kind=r["kind"],
                hash=r["hash"],
                files=r["files"],
                bytes=r["bytes"],
            )
            for r in self.conn.execute(
                "SELECT * FROM axes WHERE snapshot_id = ? ORDER BY axis", (row["id"],)
            )
        }
        run = self.conn.execute(
            "SELECT record FROM runs WHERE snapshot_id = ?", (row["id"],)
        ).fetchone()
        return Snapshot(
            id=row["id"],
            created_at=row["created_at"],
            parent=row["parent"],
            message=row["message"],
            tags=json.loads(row["tags"]),
            environment=env,
            axes=axes,
            run=Run(**json.loads(run["record"])) if run else None,
        )
