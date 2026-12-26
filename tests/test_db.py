import sqlite3
from pathlib import Path

import pytest

from ledger.db import AmbiguousId, LedgerDB, UnknownId, _connect
from ledger.environment import capture, installed_packages
from ledger.models import AxisRecord, Entry, Environment, Snapshot

H = "0" * 64


def _env() -> Environment:
    return Environment(python_version="3.13.0", packages={"numpy": "2.0"}, os="x", cpu="y")


def _snap(sid: str, parent: str | None = None, tags: list[str] | None = None) -> Snapshot:
    return Snapshot(
        id=sid,
        created_at=f"2026-01-01T00:00:0{sid[0]}+00:00",
        parent=parent,
        message=None,
        tags=tags or [],
        environment=_env(),
        axes={"data": AxisRecord("data", "data", "dir", ("d" + sid)[:64], 1, 3)},
    )


def test_insert_get_and_head(tmp_path: Path) -> None:
    with LedgerDB(tmp_path / "ledger.db") as db:
        assert db.head() is None
        a = _snap("a" + "1" * 63)
        db.insert(a, [Entry("data", "data/x.csv", H, 3)])
        assert db.head() == a.id
        got = db.get(a.id)
        assert got.axes["data"].root == "data"
        assert got.environment.packages == {"numpy": "2.0"}
        assert db.entries(a.id) == [Entry("data", "data/x.csv", H, 3)]
        assert db.count() == 1


def test_resolve_prefix_tag_and_head(tmp_path: Path) -> None:
    with LedgerDB(tmp_path / "ledger.db") as db:
        a = _snap("1" + "a" * 63, tags=["baseline"])
        b = _snap("2" + "a" * 63, parent=a.id)
        c = _snap("2" + "a" * 62 + "b", parent=b.id)
        for snap in (a, b, c):
            db.insert(snap, [])
        assert db.resolve("1aaa") == a.id
        assert db.resolve(b.id) == b.id
        assert db.resolve("baseline") == a.id
        assert db.resolve("HEAD") == c.id
        with pytest.raises(AmbiguousId):
            db.resolve("2aaa")
        for unknown in ("zzz", "", "1", "%", "1a%a", "beef"):
            with pytest.raises(UnknownId):
                db.resolve(unknown)


def test_tag_wins_over_an_id_that_starts_the_same(tmp_path: Path) -> None:
    with LedgerDB(tmp_path / "ledger.db") as db:
        tagged, other = _snap("1" + "a" * 63, tags=["2aaa"]), _snap("2" + "a" * 63)
        db.insert(tagged, [])
        db.insert(other, [])
        assert db.resolve("2aaa") == tagged.id
        assert db.resolve("2aaaa") == other.id


def test_list_is_newest_first(tmp_path: Path) -> None:
    with LedgerDB(tmp_path / "ledger.db") as db:
        for i in "123":
            db.insert(_snap(i + "b" * 63), [])
        ids = [s.id[0] for s in db.list()]
        assert ids == ["3", "2", "1"]
        assert len(db.list(limit=2)) == 2


def test_snapshots_using_hash(tmp_path: Path) -> None:
    with LedgerDB(tmp_path / "ledger.db") as db:
        a = _snap("1" + "c" * 63)
        b = _snap("2" + "c" * 63, parent=a.id)
        shared = "f" * 64
        db.insert(a, [Entry("config", "cfg.yaml", shared, 1)])
        db.insert(b, [Entry("config", "cfg.yaml", shared, 1)])
        uses = db.snapshots_using("ffff")
        assert {u[0] for u in uses} == {a.id, b.id}
        assert db.snapshots_using(a.axes["data"].hash[:10]) == [(a.id, "data", "data")]


def test_capture_environment_in_git_repo(tmp_path: Path) -> None:
    env = capture(Path(__file__).resolve().parent.parent)
    assert env.python_version.count(".") == 2
    assert "pytest" in env.packages
    assert env.git_commit is not None and len(env.git_commit) == 40
    assert env.os and env.cpu


def test_capture_environment_outside_git(tmp_path: Path) -> None:
    env = capture(tmp_path)
    assert env.git_commit is None and env.git_dirty is None
    assert installed_packages() == env.packages


@pytest.mark.parametrize("failures", [3, 10**9])
def test_opening_waits_a_moment_for_a_dying_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    real, left = sqlite3.connect, [failures]

    class Connection(sqlite3.Connection):
        def execute(self, sql: str, *args):
            if "journal_mode" in sql and left[0] > 0:
                left[0] -= 1
                error = sqlite3.OperationalError("disk I/O error")
                error.sqlite_errorcode = sqlite3.SQLITE_IOERR_TRUNCATE
                raise error
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **k, factory=Connection))
    if failures == 3:
        _connect(tmp_path / "x.db").close()
        assert left == [0]
    else:
        with pytest.raises(sqlite3.OperationalError):
            _connect(tmp_path / "x.db", patience=0.1)
