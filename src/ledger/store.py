"""Content-addressed object store on local disk.

Every file is hashed with SHA-256 and stored once under
``.ledger/objects/<first two hex>/<rest>``. Writing is atomic: bytes go to a
temporary file in the same directory and are renamed into place, so a crash
mid-write never leaves a half object under a valid name.

Level 1 stores whole files. Level 2 adds content-defined chunking on top of the
same store, so chunks and whole files share one namespace.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

ALGORITHM = "sha256"
_BUF = 1 << 20
TMP_PREFIX = ".tmp-"


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path | str) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, ALGORITHM).hexdigest()


class ContentMismatch(Exception):
    """Bytes read do not hash to the digest they were expected to have."""


@dataclass(frozen=True)
class Stored:
    """Result of putting content in the store."""

    hash: str
    size: int
    new: bool  # False when the object was already present


class ObjectStore:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._touched: set[Path] = set()

    # ----- paths -----------------------------------------------------------

    def path_for(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"not a sha256 hex digest: {digest!r}")
        return self.root / digest[:2] / digest[2:]

    def has(self, digest: str) -> bool:
        return self.path_for(digest).is_file()

    # ----- write -----------------------------------------------------------

    def put_bytes(self, data: bytes) -> Stored:
        digest = hash_bytes(data)
        if self.has(digest):
            return Stored(digest, len(data), new=False)
        self._write_atomic(digest, lambda out: out.write(data))
        return Stored(digest, len(data), new=True)

    def put_file(self, path: Path | str) -> Stored:
        """Hash a file and copy it into the store if it is not already there."""
        path = Path(path)
        digest = hash_file(path)
        size = path.stat().st_size
        if self.has(digest):
            return Stored(digest, size, new=False)

        def copy_checked(out: BinaryIO) -> None:
            # The file is read twice (hash, then copy); it may change in between.
            hasher = hashlib.sha256()
            with open(path, "rb") as src:
                while block := src.read(_BUF):
                    hasher.update(block)
                    out.write(block)
            if hasher.hexdigest() != digest:
                raise ContentMismatch(f"{path} changed while it was being stored")

        self._write_atomic(digest, copy_checked)
        return Stored(digest, size, new=True)

    def _write_atomic(self, digest: str, writer) -> None:
        target = self.path_for(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._touched.add(target.parent)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=TMP_PREFIX)
        try:
            with os.fdopen(fd, "wb") as out:
                writer(out)
                out.flush()
                os.fsync(out.fileno())  # or a power cut could leave the name without the bytes
            os.replace(tmp, target)
        except BaseException as exc:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            # Windows refuses to replace a file someone has open. If that file is this
            # very object, another writer got there first and there is nothing to do.
            if isinstance(exc, PermissionError) and target.is_file():
                return
            raise

    def sync(self) -> None:
        """Make the names of new objects durable. Call before recording a use of them."""
        touched, self._touched = self._touched, set()
        if os.name == "nt":  # NTFS journals names; folders cannot be opened there
            return
        for folder in (*touched, self.root):
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    # ----- read ------------------------------------------------------------

    def open(self, digest: str) -> BinaryIO:
        path = self.path_for(digest)
        if not path.is_file():
            raise KeyError(f"object {digest[:12]} is not in the store at {self.root}")
        return open(path, "rb")

    def get_bytes(self, digest: str) -> bytes:
        with self.open(digest) as fh:
            return fh.read()

    def get_to(self, digest: str, dest: Path | str) -> Path:
        """Copy an object out to ``dest``, creating parent directories."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.open(digest) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out, _BUF)
        return dest

    def verify(self, digest: str) -> bool:
        """Re-hash a stored object and compare with its name."""
        return self.has(digest) and hash_file(self.path_for(digest)) == digest

    # ----- introspection ---------------------------------------------------

    def iter_digests(self) -> Iterator[str]:
        for prefix in sorted(p for p in self.root.iterdir() if p.is_dir()):
            for obj in sorted(prefix.iterdir()):
                if obj.is_file() and not obj.name.startswith(TMP_PREFIX):
                    yield prefix.name + obj.name

    def stats(self) -> dict[str, int]:
        count = 0
        total = 0
        for digest in self.iter_digests():
            count += 1
            total += self.path_for(digest).stat().st_size
        return {"objects": count, "bytes": total}
