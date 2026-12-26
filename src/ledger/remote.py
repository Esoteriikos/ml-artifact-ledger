"""Share snapshots through an S3 bucket that many people and jobs write to at once.

Layout under the chosen prefix::

    objects/ab/cdef...      file contents and chunks, named by their SHA-256
    snapshots/<id>.json     one manifest per snapshot, written after everything it names
    leases/<kind>-<ttl>-<id>   who is pushing or collecting right now

Objects and manifests never change once written, and there is no shared index. Writers
therefore cannot overwrite each other, and a snapshot is either completely there or not
listed at all.

Only collection needs care: an object can look unused just before someone's manifest
names it. Pushers and collectors each write a flag under ``leases/`` and then list that
folder. S3 listings include every write that finished before them, so of two that
overlap at least one sees the other and steps back. Flags expire, so a crashed job
blocks nobody for long. A holder renews its flag, and stops using it well before anyone
else would call it expired. That rests on one assumption: a request reaches S3 within
0.4 times the lease time of being sent, which the client's timeouts make sure of.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

from ledger.maintenance import axis_hash, manifest_id
from ledger.models import AxisRecord, Entry, Environment, Run, Snapshot

if TYPE_CHECKING:
    from ledger.api import Ledger

FORMAT = 1
LEASE_TTL = 900
USABLE = 0.6  # share of its lifetime for which a holder relies on its own flag
WORKERS = 16
DELETE_BATCH = 1000
HEX64 = re.compile(r"[0-9a-f]{64}")


class RemoteError(Exception):
    """The message says what to do next."""


class NotThere(RemoteError):
    pass


class _FlagLost(Exception):
    """Our flag may have expired, so others may have stopped respecting it."""


@dataclass(frozen=True)
class Item:
    key: str
    size: int
    modified: float


class Bucket(Protocol):
    def put(
        self, key: str, data: bytes, sha256: str | None = None, only_new: bool = False
    ) -> None: ...
    def get(self, key: str) -> bytes: ...
    def list(self, prefix: str) -> tuple[float, list[Item]]:
        """The server's time when listing began, and everything below ``prefix``."""
        ...

    def delete(self, keys: list[str]) -> None: ...


class Clock:
    """Elapsed time that also counts a suspended laptop and ignores clock changes."""

    def mark(self) -> tuple[float, float]:
        return time.monotonic(), time.time()

    def since(self, mark: tuple[float, float]) -> float:
        return max(time.monotonic() - mark[0], time.time() - mark[1])

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


# ----- S3 ---------------------------------------------------------------------


class S3Bucket:
    """Credentials, region and endpoint come from the usual AWS settings.

    For another S3 service set ``AWS_ENDPOINT_URL_S3``.
    """

    def __init__(self, url: str) -> None:
        match = re.fullmatch(r"s3://([^/]+)(?:/(.*))?", url)
        if not match:
            raise RemoteError(f"{url!r} is not an address like s3://bucket/prefix")
        try:
            import boto3
            from botocore.config import Config
            from botocore.exceptions import BotoCoreError, ClientError
        except ImportError:
            raise RemoteError(
                "S3 needs boto3; install it with `pip install 'ml-artifact-ledger[s3]'`"
            ) from None
        self.url = url
        self.name = match[1]
        self.prefix = f"{match[2].strip('/')}/" if match[2] and match[2].strip("/") else ""
        self._client_error, self._other_error = ClientError, BotoCoreError
        # Four tries of at most 10 + 60 seconds stay inside 0.4 of LEASE_TTL.
        self._s3 = boto3.client(
            "s3",
            config=Config(
                connect_timeout=10,
                read_timeout=60,
                retries={"total_max_attempts": 4, "mode": "standard"},
                max_pool_connections=WORKERS,
            ),
        )

    @contextlib.contextmanager
    def _explained(self, key: str = "") -> Iterator[None]:
        try:
            yield
        except self._client_error as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404"):
                raise NotThere(f"{self.url} has no {key}") from None
            if code == "NoSuchBucket":
                raise RemoteError(f"there is no bucket {self.name}; create it first") from None
            raise RemoteError(f"{self.url}: {exc}") from None
        except self._other_error as exc:
            raise RemoteError(f"{self.url}: {exc}") from None

    def put(self, key: str, data: bytes, sha256: str | None = None, only_new: bool = False) -> None:
        extra: dict[str, Any] = {}
        if sha256:  # S3 refuses the upload if what arrives has another hash
            extra["ChecksumSHA256"] = base64.b64encode(bytes.fromhex(sha256)).decode()
        if only_new:
            extra["IfNoneMatch"] = "*"
        with self._explained(key):
            try:
                self._s3.put_object(Bucket=self.name, Key=self.prefix + key, Body=data, **extra)
            except self._client_error as exc:
                if not (only_new and exc.response["Error"]["Code"] == "PreconditionFailed"):
                    raise

    def get(self, key: str) -> bytes:
        with self._explained(key):
            answer = self._s3.get_object(Bucket=self.name, Key=self.prefix + key)
            return answer["Body"].read()

    def list(self, prefix: str) -> tuple[float, list[Item]]:
        items: list[Item] = []
        now = None
        with self._explained(prefix):
            pages = self._s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.name, Prefix=self.prefix + prefix
            )
            for page in pages:
                if now is None:
                    date = page["ResponseMetadata"]["HTTPHeaders"]["date"]
                    now = parsedate_to_datetime(date).timestamp()
                for o in page.get("Contents", []):
                    key = o["Key"].removeprefix(self.prefix)
                    items.append(Item(key, o["Size"], o["LastModified"].timestamp()))
        assert now is not None
        return now, items

    def delete(self, keys: list[str]) -> None:
        if not keys:
            return
        with self._explained():
            answer = self._s3.delete_objects(
                Bucket=self.name,
                Delete={"Objects": [{"Key": self.prefix + k} for k in keys], "Quiet": True},
            )
        if answer.get("Errors"):
            first = answer["Errors"][0]
            raise RemoteError(f"could not delete {first.get('Key')}: {first.get('Message')}")


# ----- flags --------------------------------------------------------------------


class _Flag:
    def __init__(self, bucket: Bucket, clock: Clock, kind: str, ttl: float) -> None:
        self.key = f"leases/{kind}-{ttl:g}-{uuid.uuid4().hex}"
        self._bucket, self._clock, self._ttl = bucket, clock, ttl
        self._renewed: Any = None

    def renew(self) -> None:
        started = self._clock.mark()
        self._bucket.put(self.key, b"")
        if self._renewed is not None:
            self.check()  # it may have run out before this renewal arrived
        self._renewed = started

    def check(self) -> None:
        if self._clock.since(self._renewed) > USABLE * self._ttl:
            raise _FlagLost

    def keep(self) -> None:
        """Call before anything that relies on the flag."""
        self.check()
        if self._clock.since(self._renewed) > self._ttl / 5:
            self.renew()

    def others(self) -> list[str]:
        """Flags of others that have not expired."""
        now, items = self._bucket.list("leases/")
        return [i.key for i in items if i.key != self.key and not _expired(i, now)]

    def drop(self) -> None:
        with contextlib.suppress(RemoteError):  # it expires by itself otherwise
            self._bucket.delete([self.key])


def _expired(item: Item, now: float) -> bool:
    try:
        ttl = float(item.key.split("-")[1])
    except (IndexError, ValueError):
        ttl = LEASE_TTL
    return now - item.modified > ttl


# ----- manifests ------------------------------------------------------------------


@dataclass
class Manifest:
    snapshot: Snapshot
    entries: list[Entry]
    chunks: dict[str, list[tuple[str, int]]]  # file hash -> its chunks

    def objects(self) -> set[str]:
        out = set()
        for e in self.entries:
            out |= {h for h, _ in self.chunks[e.hash]} if e.hash in self.chunks else {e.hash}
        return out

    def dump(self) -> bytes:
        doc = {
            "format": FORMAT,
            "snapshot": self.snapshot.to_dict(),
            "entries": [[e.axis, e.path, e.hash, e.size] for e in self.entries],
            "chunks": self.chunks,
        }
        return json.dumps(doc, sort_keys=True).encode()

    @classmethod
    def load(cls, snapshot_id: str, data: bytes) -> Manifest:
        """Parse a manifest and refuse it unless it adds up to the id it is stored under."""
        try:
            doc = json.loads(data)
            if doc["format"] > FORMAT:
                raise RemoteError(
                    f"snapshot {snapshot_id[:12]} was pushed by a newer version of ledger; upgrade"
                )
            s = doc["snapshot"]
            snap = Snapshot(
                id=s["id"],
                created_at=s["created_at"],
                parent=s["parent"],
                message=s["message"],
                tags=s["tags"],
                environment=Environment(**s["environment"]),
                axes={k: AxisRecord(**v) for k, v in s["axes"].items()},
                run=Run(**s["run"]) if s["run"] else None,
            )
            entries = [Entry(axis=a, path=p, hash=h, size=n) for a, p, h, n in doc["entries"]]
            chunks = {k: [(h, n) for h, n in v] for k, v in doc["chunks"].items()}
            sound = (
                snap.id == snapshot_id == manifest_id(snap.to_dict())
                and all(
                    axis_hash([e for e in entries if e.axis == name]) == axis.hash
                    for name, axis in snap.axes.items()
                )
                and all(e.axis in snap.axes for e in entries)
                and all(HEX64.fullmatch(e.hash) for e in entries)
                and all(HEX64.fullmatch(h) for c in chunks.values() for h, _ in c)
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            sound = False
        if not sound:
            raise RemoteError(f"the manifest of snapshot {snapshot_id[:12]} is damaged or altered")
        for path in [e.path for e in entries] + [a.root for a in snap.axes.values()]:
            if not safe_path(path):
                raise RemoteError(f"snapshot {snapshot_id[:12]} names an unsafe path: {path!r}")
        return cls(snap, entries, chunks)


def safe_path(path: str) -> bool:
    """Whether a path from someone else's snapshot stays inside the project."""
    parts = PurePosixPath(path).parts
    if path.startswith("/") or ".." in parts or "\0" in path:
        return False
    if os.name == "nt" and ("\\" in path or ":" in path):
        return False
    return not {p.lower().rstrip(". ") for p in parts} & {".ledger", ".git"}


def _object_key(digest: str) -> str:
    return f"objects/{digest[:2]}/{digest[2:]}"


def _manifest_key(snapshot_id: str) -> str:
    return f"snapshots/{snapshot_id}.json"


# ----- the remote -------------------------------------------------------------------


@dataclass
class TransferReport:
    snapshots: list[str] = field(default_factory=list)
    already_there: int = 0
    objects: int = 0
    bytes: int = 0


@dataclass
class RemoteGCReport:
    objects: int = 0
    bytes: int = 0
    kept: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Remote:
    def __init__(
        self,
        bucket: Bucket | str,
        lease_ttl: float = LEASE_TTL,
        workers: int = WORKERS,
        clock: Clock | None = None,
    ) -> None:
        self.bucket: Bucket = S3Bucket(bucket) if isinstance(bucket, str) else bucket
        self.lease_ttl = lease_ttl
        self.workers = workers
        self.clock = clock or Clock()

    # ----- reading -----------------------------------------------------------

    def ids(self) -> list[str]:
        """Ids of every complete snapshot."""
        _, items = self.bucket.list("snapshots/")
        return [i.key.removeprefix("snapshots/").removesuffix(".json") for i in items]

    def manifest(self, snapshot_id: str) -> Manifest:
        return Manifest.load(snapshot_id, self.bucket.get(_manifest_key(snapshot_id)))

    def manifests(self, ids: Iterable[str] | None = None) -> list[Manifest]:
        """Newest first. Snapshots deleted while this runs are left out."""
        found = self._map(self._manifest_or_none, self.ids() if ids is None else ids)
        return sorted(
            (m for m in found if m), key=lambda m: (m.snapshot.created_at, m.snapshot.id)
        )[::-1]

    def _manifest_or_none(self, snapshot_id: str) -> Manifest | None:
        try:
            return self.manifest(snapshot_id)
        except NotThere:
            return None

    def _map(self, work: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
        if self.workers == 1:
            return [work(i) for i in items]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(work, items))

    def resolve(self, ref: str) -> str:
        """A tag, a full id or a unique start of one, looked up among the pushed snapshots."""
        ids = self.ids()
        if ref in ids:
            return ref
        for m in self.manifests(ids):
            if ref in m.snapshot.tags:
                return m.snapshot.id
        close = [i for i in ids if len(ref) >= 4 and i.startswith(ref)]
        if len(close) != 1:
            what = "several snapshots" if close else "no snapshot"
            raise RemoteError(f"{ref!r} matches {what} in the remote")
        return close[0]

    # ----- writing -----------------------------------------------------------

    def push(self, led: Ledger, refs: Iterable[str] = (), wait: float = 600.0) -> TransferReport:
        """Upload snapshots, all of them unless some are named.

        Safe to interrupt and to repeat. Waits up to ``wait`` seconds for a collection
        that is running.
        """
        with led.lock.shared():
            wanted = [led.db.resolve(r) for r in refs] or [s.id for s in reversed(led.log())]
            report = TransferReport()
            while True:
                flag = self._acquire_for_push(wait)
                try:
                    self._push(led, wanted, flag, report)
                    return report
                except _FlagLost:
                    continue  # a long pause: what we saw in the bucket may be gone again
                finally:
                    flag.drop()

    def _acquire_for_push(self, wait: float) -> _Flag:
        start, pause = self.clock.mark(), 0.2
        while True:
            flag = _Flag(self.bucket, self.clock, "push", self.lease_ttl)
            try:
                flag.renew()
                if not any(k.startswith("leases/gc-") for k in flag.others()):
                    flag.check()
                    return flag
            except _FlagLost:
                pass
            except BaseException:
                flag.drop()
                raise
            flag.drop()
            if self.clock.since(start) > wait:
                raise RemoteError("the remote is being collected; push again when that is done")
            self.clock.sleep(pause)
            pause = min(pause * 2, 10)

    def _push(self, led: Ledger, wanted: list[str], flag: _Flag, report: TransferReport) -> None:
        there = set(self.ids())
        todo = []
        for snapshot_id in dict.fromkeys(wanted):
            if snapshot_id in report.snapshots:
                continue
            if snapshot_id in there:
                report.already_there += 1
                continue
            entries = led.entries(snapshot_id)
            chunks = {e.hash: led.db.recipe(e.hash) for e in entries if not led.store.has(e.hash)}
            todo.append(Manifest(led.get(snapshot_id), entries, chunks))
        needed = sorted(set().union(*(m.objects() for m in todo)))
        folders = sorted({h[:2] for h in needed})
        listed = self._map(lambda f: self.bucket.list(f"objects/{f}/")[1], folders)
        present = {i.key for items in listed for i in items}
        missing = [h for h in needed if _object_key(h) not in present]

        def upload(digest: str) -> int:
            data = led.store.get_bytes(digest)
            self.bucket.put(_object_key(digest), data, sha256=digest)
            return len(data)

        for i in range(0, len(missing), self.workers * 4):
            flag.keep()
            sizes = self._map(upload, missing[i : i + self.workers * 4])
            report.objects += len(sizes)
            report.bytes += sum(sizes)
        for m in todo:
            flag.keep()
            self.bucket.put(_manifest_key(m.snapshot.id), m.dump(), only_new=True)
            report.snapshots.append(m.snapshot.id)

    def delete(self, ref: str) -> str:
        """Remove a snapshot from the remote. Its objects stay until :meth:`gc`."""
        snapshot_id = self.resolve(ref)
        self.bucket.delete([_manifest_key(snapshot_id)])
        return snapshot_id

    def gc(self, dry_run: bool = False) -> RemoteGCReport:
        """Delete every object no pushed snapshot names. Refuses while anyone pushes."""
        report = RemoteGCReport(dry_run=dry_run)
        flag = _Flag(self.bucket, self.clock, "gc", self.lease_ttl)
        try:
            flag.renew()
            if flag.others():
                raise RemoteError("someone is pushing or collecting; try again when that is done")
            flag.check()
            live: set[str] = set()
            ids = self.ids()
            for i in range(0, len(ids), self.workers * 4):
                flag.keep()
                for m in self.manifests(ids[i : i + self.workers * 4]):
                    live |= {_object_key(h) for h in m.objects()}
            flag.keep()
            _, items = self.bucket.list("objects/")
            dead = [i for i in items if i.key not in live]
            report.kept = len(items) - len(dead)
            for i in range(0, len(dead), DELETE_BATCH):
                batch = dead[i : i + DELETE_BATCH]
                if not dry_run:
                    flag.keep()
                    self.bucket.delete([b.key for b in batch])
                report.objects += len(batch)
                report.bytes += sum(b.size for b in batch)
            if not dry_run:
                now, flags = self.bucket.list("leases/")
                self.bucket.delete([f.key for f in flags if _expired(f, now)])
            return report
        except _FlagLost:
            raise RemoteError(
                "the collection was paused for too long and stopped to be safe; run it again"
            ) from None
        finally:
            flag.drop()

    def pull(self, led: Ledger, refs: Iterable[str] = ()) -> TransferReport:
        """Download snapshots, all of them unless some are named.

        Everything is checked against its hash before the snapshot is recorded.
        """
        ids = [self.resolve(r) for r in refs] or self.ids()
        report = TransferReport()
        with led.lock.shared():
            have = {s.id for s in led.log()}
            new = [i for i in ids if i not in have]
            report.already_there = len(ids) - len(new)
            for m in reversed(self.manifests(new)):
                self._pull_one(led, m, report)
        return report

    def _pull_one(self, led: Ledger, m: Manifest, report: TransferReport) -> None:
        def download(digest: str) -> int:
            data = self.bucket.get(_object_key(digest))
            if hashlib.sha256(data).hexdigest() != digest:
                raise RemoteError(f"object {digest[:12]} in the remote is damaged")
            led.store.put_bytes(data)
            return len(data)

        missing = sorted(h for h in m.objects() if not led.store.has(h))
        sizes = self._map(download, missing)
        for file_hash, chunks in m.chunks.items():
            whole = hashlib.sha256()
            for chunk, _size in chunks:
                whole.update(led.store.get_bytes(chunk))
            if whole.hexdigest() != file_hash:
                raise RemoteError(
                    f"the chunks of file {file_hash[:12]} in snapshot {m.snapshot.short_id} "
                    "do not add up to it"
                )
        led.store.sync()
        with led.db.writing():
            for file_hash, chunks in m.chunks.items():
                if not led.db.has_recipe(file_hash):
                    led.db.put_recipe(file_hash, chunks)
            led.db.insert_pulled(m.snapshot, m.entries)
        report.snapshots.append(m.snapshot.id)
        report.objects += len(sizes)
        report.bytes += sum(sizes)
