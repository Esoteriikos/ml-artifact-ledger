"""One lock per ledger, shared by readers and writers and exclusive for deletion.

Snapshots may overlap each other freely, since objects are only ever added. Deleting is
different: an object can look unused a moment before a snapshot that needs it is saved.

The lock is an SQLite file lock. The operating system drops it when its process ends,
however it ends, so a crash can never leave a ledger locked.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path


class Busy(Exception):
    """The lock is held by another process and did not become free in time."""


class LedgerLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._depth = 0  # a second request inside the same call must not wait for itself

    @contextlib.contextmanager
    def shared(self, timeout: float = 60.0) -> Iterator[None]:
        if self._depth:
            yield
            return
        with self._hold(timeout, "BEGIN", "SELECT COUNT(*) FROM sqlite_master"):
            yield

    @contextlib.contextmanager
    def exclusive(self, timeout: float = 10.0) -> Iterator[None]:
        if self._depth:
            raise Busy("this process is using the ledger itself")
        with self._hold(timeout, "BEGIN EXCLUSIVE"):
            yield

    @contextlib.contextmanager
    def _hold(self, timeout: float, *statements: str) -> Iterator[None]:
        conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        try:
            try:
                for statement in statements:
                    conn.execute(statement).fetchall()
            except sqlite3.OperationalError as exc:
                raise Busy(f"the ledger stayed in use for {timeout:g} seconds") from exc
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
        finally:
            conn.close()
