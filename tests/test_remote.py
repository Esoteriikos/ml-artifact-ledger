"""Pushing, pulling and collecting through a shared bucket."""

import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import random
import uuid
from pathlib import Path

import pytest
from click.testing import CliRunner

from fake_bucket import FakeBucket, Schedule
from ledger import environment
from ledger.api import Ledger
from ledger.cli import main
from ledger.remote import Manifest, Remote, RemoteError, S3Bucket, _Flag, safe_path


def _project(root: Path, *files: tuple[str, bytes], tag: str = "t") -> Ledger:
    root.mkdir(parents=True, exist_ok=True)
    led = Ledger.init(root)
    (root / "data").mkdir(exist_ok=True)
    for name, content in files:
        (root / "data" / name).write_bytes(content)
    led.snapshot(data="data", tags=[tag])
    return led


BIG = random.Random(1).randbytes(9_000_000)  # large enough to be stored as chunks


def test_push_pull_round_trip(tmp_path: Path) -> None:
    remote = Remote(FakeBucket())
    a = _project(tmp_path / "a", ("x", b"one"), ("big", BIG), tag="v1")
    first = a.push(remote)
    assert len(first.snapshots) == 1 and first.bytes == 3 + len(BIG)
    again = a.push(remote)
    assert (again.snapshots, again.objects, again.already_there) == ([], 0, 1)

    b = _project(tmp_path / "b", ("mine", b"local"))
    mine = b.get("HEAD").id
    report = b.pull(remote, ["v1"])
    assert report.snapshots == first.snapshots
    assert b.get("HEAD").id == mine  # someone else's snapshot is not where I am
    assert b.get("v1").to_dict() == a.get("v1").to_dict()
    b.checkout("v1", into=tmp_path / "out")
    assert (tmp_path / "out" / "data" / "big").read_bytes() == BIG
    assert b.check().ok
    assert b.pull(remote).already_there == 1
    assert not [k for k in remote.bucket.data if k.startswith("leases/")]


def test_only_new_chunks_travel(tmp_path: Path) -> None:
    remote = Remote(FakeBucket())
    a = _project(tmp_path / "a", ("big", BIG))
    a.push(remote)
    (a.root / "data" / "big").write_bytes(b"inserted" + BIG)
    a.snapshot(data="data")
    assert a.push(remote).bytes < len(BIG) / 2


def test_a_deleted_snapshot_can_be_pulled_back(tmp_path: Path) -> None:
    remote = Remote(FakeBucket())
    a = _project(tmp_path / "a", ("x", b"one"), tag="v1")
    a.push(remote)
    a.delete("v1")
    a.gc()
    a.pull(remote)
    assert a.read_bytes(a.entries("v1")[0].hash) == b"one" and a.check().ok


def test_history_with_gaps_can_be_pulled_and_filled_in_later(tmp_path: Path) -> None:
    remote = Remote(FakeBucket())
    a = _project(tmp_path / "a", ("x", b"1"), tag="v1")
    for n in (2, 3):
        (a.root / "data" / "x").write_bytes(b"%d" % n)
        a.snapshot(data="data", tags=[f"v{n}"])
    a.push(remote)
    b = Ledger.init(_mkdir(tmp_path / "b"))
    for tag, listed in (("v3", ["v3"]), ("v1", ["v3", "v1"]), ("v2", ["v3", "v2", "v1"])):
        b.pull(remote, [tag])
        assert [s.tags[0] for s in b.log()] == listed
        assert b.check().ok
    assert b.get("v3").parent == a.get("v2").id


def test_interrupted_push_shows_no_snapshot_and_can_be_repeated(tmp_path: Path) -> None:
    bucket = FakeBucket()
    remote = Remote(bucket, workers=1)
    a = _project(tmp_path / "a", *((f"f{i}", bytes([i]) * 9) for i in range(5)))
    put, left = bucket.put, [4]

    def failing(key: str, *args, **kwargs) -> None:
        left[0] -= 1
        if left[0] == 0:
            raise RemoteError("connection lost")
        put(key, *args, **kwargs)

    bucket.put = failing
    with pytest.raises(RemoteError, match="connection lost"):
        a.push(remote)
    assert remote.ids() == []
    bucket.put = put
    assert a.push(remote).objects == 3  # two had arrived
    assert Ledger.init(_mkdir(tmp_path / "b")).pull(remote).objects == 5


def _mkdir(path: Path) -> Path:
    path.mkdir()
    return path


@pytest.mark.parametrize("damage", ["object", "manifest", "chunks", "path"])
def test_pull_refuses_what_does_not_add_up(tmp_path: Path, damage: str) -> None:
    bucket = FakeBucket()
    remote = Remote(bucket)
    a = _project(tmp_path / "a", ("x", b"one"), ("big", BIG))
    (sid,) = a.push(remote).snapshots
    name = f"snapshots/{sid}.json"
    doc = json.loads(bucket.data[name][0])
    if damage == "object":
        digest = hashlib.sha256(b"one").hexdigest()
        bucket.data[f"objects/{digest[:2]}/{digest[2:]}"] = (b"two", 0.0)
    elif damage == "manifest":
        doc["snapshot"]["message"] = "edited"
    elif damage == "chunks":
        ((_, chunks),) = doc["chunks"].items()
        chunks.reverse()
    else:  # consistent, but written by someone who wants to leave the project folder
        evil = Manifest.load(sid, bucket.data[name][0])
        evil.entries[0] = type(evil.entries[0])("data", "../evil", evil.entries[0].hash, 3)
        doc = json.loads(evil.dump())
        from ledger.maintenance import axis_hash, manifest_id

        doc["snapshot"]["axes"]["data"]["hash"] = axis_hash(evil.entries)
        sid = doc["snapshot"]["id"] = manifest_id(doc["snapshot"])
        bucket.data.clear()
        name = f"snapshots/{sid}.json"
    bucket.data[name] = (json.dumps(doc).encode(), 0.0)
    b = Ledger.init(_mkdir(tmp_path / "b"))
    with pytest.raises(RemoteError, match="unsafe" if damage == "path" else "damaged|add up"):
        b.pull(remote)
    assert b.log() == []


def test_paths_that_leave_the_project() -> None:
    assert safe_path("data/a b/ü.bin") and safe_path(".")
    for bad in ("../x", "/etc/x", "a/../../x", ".ledger/ledger.db", "a/.GIT/hooks/x"):
        assert not safe_path(bad), bad


def test_remote_gc_keeps_what_is_named_and_removes_the_rest(tmp_path: Path) -> None:
    remote = Remote(FakeBucket())
    a = _project(tmp_path / "a", ("x", b"shared"), ("y", b"old"), tag="old")
    (a.root / "data" / "y").write_bytes(b"new")
    a.snapshot(data="data", tags=["new"])
    a.push(remote)
    remote.delete("old")
    assert remote.gc(dry_run=True).objects == 1
    done = remote.gc()
    assert (done.objects, done.bytes, done.kept) == (1, 3, 2)
    assert Ledger.init(_mkdir(tmp_path / "b")).pull(remote).objects == 2


def test_flags_of_the_living_block_and_of_the_dead_do_not(tmp_path: Path) -> None:
    schedule = Schedule(0, ttl=100, pauses=False)
    bucket = FakeBucket()
    bucket._now = lambda: schedule.now
    remote = Remote(bucket, lease_ttl=100, workers=1, clock=schedule)
    schedule.step = lambda: None
    a = _project(tmp_path / "a", ("x", b"one"))
    _Flag(bucket, schedule, "push", 100).renew()  # a pusher that then died
    with pytest.raises(RemoteError, match="someone is pushing"):
        remote.gc()
    schedule.now += 101
    remote.gc()
    assert not [k for k in bucket.data if k.startswith("leases/")]
    _Flag(bucket, schedule, "gc", 100).renew()
    with pytest.raises(RemoteError, match="being collected"):
        remote.push(a, wait=30)
    assert remote.push(a, wait=300).objects == 1


# ----- every kind of interleaving -----------------------------------------------------


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Three ledgers with two snapshots each and many files in common."""
    out = []
    for n in range(3):
        root = tmp_path_factory.mktemp("p")
        led = _project(root, ("common", b"common"), ("own", bytes([n])), tag="a")
        (root / "data" / "late").write_bytes(b"late")
        (root / "data" / "own").unlink()
        led.snapshot(data="data", tags=["b"])
        led.close()
        out.append(root)
    return out


def _interleave(projects: list[Path], seed: int, pauses: bool, careless: bool = False) -> int:
    """Pushers, deletions and collections in one random order. Returns collections done.

    Fails the moment any manifest in the bucket names an object that is not there.
    """
    ttl = 100.0
    schedule = Schedule(seed, ttl, pauses)
    bucket = FakeBucket(schedule)
    remote = Remote(bucket, lease_ttl=ttl, workers=1, clock=schedule)
    needs: dict[str, set[str]] = {}

    def watch() -> None:
        for key, (data, _) in list(bucket.data.items()):
            if key.startswith("snapshots/"):
                if key not in needs:
                    names = Manifest.load(key[10:-5], data).objects()
                    needs[key] = {f"objects/{h[:2]}/{h[2:]}" for h in names}
                missing = needs[key] - bucket.data.keys()
                assert not missing, f"seed {seed}: {key} lost {missing}"

    bucket.watch = watch
    if careless:
        remote._acquire_for_push = lambda wait: _Ignored()
    collected, pushing = 0, len(projects)

    def pusher(root: Path):
        def act() -> None:
            nonlocal pushing
            led = Ledger(root)
            try:
                for ref in ("a", "b", "a", "b"):  # again, as someone may have deleted it
                    remote.push(led, [ref], wait=float("inf"))
            finally:
                pushing -= 1
                led.close()

        return act

    def cleaner() -> None:
        nonlocal collected
        rng = random.Random(seed)
        while pushing:
            ids = remote.ids()
            if ids and rng.random() < 0.7:
                bucket.delete([f"snapshots/{rng.choice(sorted(ids))}.json"])
            with contextlib.suppress(RemoteError):
                remote.gc()
                collected += 1

    schedule.run([*(pusher(p) for p in projects), cleaner])
    return collected


class _Ignored:
    """A pusher that takes no flag."""

    def keep(self) -> None: ...
    def drop(self) -> None: ...


@pytest.mark.parametrize("pauses", [False, True])
@pytest.mark.parametrize("block", range(8))
def test_no_interleaving_loses_an_object(projects: list[Path], block: int, pauses: bool) -> None:
    done = sum(_interleave(projects, seed, pauses) for seed in range(block * 100, block * 100 + 20))
    assert done > 20  # collections really ran in between


def test_without_flags_the_same_schedules_do_lose_objects(projects: list[Path]) -> None:
    """The test above can tell the difference."""
    lost = 0
    for seed in range(30):
        try:
            _interleave(projects, seed, pauses=False, careless=True)
        except AssertionError as exc:
            assert "lost" in str(exc)
            lost += 1
    assert lost > 0


# ----- a real S3 server -----------------------------------------------------------------


@pytest.fixture
def address() -> str:
    """A new bucket on the server at LEDGER_TEST_S3_ENDPOINT."""
    name = f"ledger-{uuid.uuid4().hex[:12]}"
    S3Bucket(f"s3://{name}")._s3.create_bucket(Bucket=name)
    return f"s3://{name}/team/models"


@pytest.mark.s3
def test_s3_round_trip_and_command_line(tmp_path: Path, address: str) -> None:
    a = _project(tmp_path / "a", ("x", b"one"), ("big", BIG), tag="v1")
    run = lambda *args: CliRunner().invoke(main, list(args))  # noqa: E731
    result = run("-C", str(a.root), "push", address)
    assert result.exit_code == 0 and "pushed 1 snapshot" in result.output, result.output
    b = Ledger.init(_mkdir(tmp_path / "b"))
    result = run("-C", str(b.root), "pull", address, "v1")
    assert result.exit_code == 0 and "pulled 1 snapshot" in result.output, result.output
    assert b.check().ok and b.get("v1").to_dict() == a.get("v1").to_dict()
    assert "[v1]" in run("remote", "log", address).output
    assert "deleted" in run("remote", "delete", address, "v1").output
    assert "removed" in run("remote", "gc", address).output
    assert Remote(address).bucket.list("")[1] == []
    assert run("remote", "log", "s3://no-such-bucket-here/x").exit_code == 1


@pytest.mark.s3
def test_s3_refuses_a_damaged_upload(tmp_path: Path, address: str) -> None:
    a = _project(tmp_path / "a", ("x", b"one"))
    a.store.path_for(a.entries("HEAD")[0].hash).write_bytes(b"two")
    with pytest.raises(RemoteError):
        a.push(address)
    assert Remote(address).ids() == []


@pytest.mark.s3
def test_s3_only_new_does_not_replace(address: str) -> None:
    bucket = S3Bucket(address)
    bucket.put("snapshots/x.json", b"first", only_new=True)
    bucket.put("snapshots/x.json", b"second", only_new=True)
    assert bucket.get("snapshots/x.json") == b"first"


@pytest.mark.s3
def test_s3_lists_and_deletes_more_than_one_page(address: str) -> None:
    remote = Remote(address)
    remote._map(lambda i: remote.bucket.put(f"objects/aa/{i:062x}", b"x"), range(1100))
    assert remote.gc().objects == 1100
    assert remote.bucket.list("")[1] == []


def _push_many(root: str, address: str, n: int, rounds: int) -> None:
    led = Ledger.init(root)
    remote = Remote(address)
    data = Path(root) / "data"
    data.mkdir()
    for i in range(rounds):
        (data / "common").write_bytes(random.Random(i).randbytes(100_000))  # same everywhere
        (data / "own").write_bytes(random.Random(1000 * n + i).randbytes(50_000))
        if i % 4 == 0:
            (data / "big").write_bytes(random.Random(i % 8).randbytes(8_500_000))
        led.snapshot(data="data", tags=[f"w{n}-{i}"])
        led.push(remote)


def _collect_many(address: str, stop, done) -> None:
    remote = Remote(address)
    rng = random.Random(0)
    while not stop.is_set():
        old = [m.snapshot for m in remote.manifests() if m.snapshot.tags[0].endswith("-1")]
        if old:
            remote.delete(rng.choice(old).id)
        try:
            remote.gc()
            with done.get_lock():
                done.value += 1
        except RemoteError as exc:
            if "try again" not in str(exc):
                raise


@pytest.mark.s3
def test_s3_eight_writers_and_a_collector(tmp_path: Path, address: str) -> None:
    writers, rounds = 8, 6
    ctx = mp.get_context("spawn")
    stop, done = ctx.Event(), ctx.Value("i", 0)
    collector = ctx.Process(target=_collect_many, args=(address, stop, done))
    procs = [
        ctx.Process(target=_push_many, args=(str(_mkdir(tmp_path / f"w{n}")), address, n, rounds))
        for n in range(writers)
    ]
    for p in [collector, *procs]:
        p.start()
    for p in procs:
        p.join(200)
    stop.set()
    collector.join(100)
    assert [p.exitcode for p in [collector, *procs]] == [0] * (writers + 1)

    reader = Ledger.init(_mkdir(tmp_path / "reader"))
    reader.pull(address)
    tags = {t for s in reader.log() for t in s.tags}
    kept = {f"w{n}-{i}" for n in range(writers) for i in range(rounds) if i != 1}
    assert kept <= tags
    assert reader.check().problems == []
    Remote(address).gc()  # nobody is left, so this one always runs
    needed = {h for m in Remote(address).manifests() for h in m.objects()}
    _, items = Remote(address).bucket.list("objects/")
    assert {i.key.replace("objects/", "").replace("/", "") for i in items} == needed
    print(f"collections while pushing: {done.value}")


os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
_ENV = environment.capture(Path(__file__).parent)


@pytest.fixture(autouse=True)
def _quick_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(environment, "capture", lambda root: _ENV)
