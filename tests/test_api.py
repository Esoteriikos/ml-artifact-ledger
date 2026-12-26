import json
from pathlib import Path

import pytest

from ledger.api import CheckoutConflict, Ledger, LedgerError, NotInitialized


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.csv").write_text("a,b\n1,2\n")
    (tmp_path / "data" / "test.csv").write_text("a,b\n3,4\n")
    (tmp_path / "model.bin").write_bytes(b"\x00" * 1024)
    (tmp_path / "config.json").write_text(json.dumps({"lr": 0.1, "depth": 3}))
    return tmp_path


def test_find_without_init_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(NotInitialized, match="ledger init"):
        Ledger.find(tmp_path)


def test_snapshot_records_all_axes(project: Path) -> None:
    led = Ledger.init(project)
    sid = led.snapshot(data="data", model="model.bin", config="config.json", tags=["v1"])
    snap = led.get(sid)
    assert snap.axes["data"].kind == "dir" and snap.axes["data"].files == 2
    assert snap.axes["model"].kind == "file" and snap.axes["model"].bytes == 1024
    assert snap.tags == ["v1"]
    assert snap.parent is None
    assert snap.environment.python_version
    assert led.store.stats()["objects"] == 4
    assert led.get("v1").id == sid
    assert led.get(sid[:8]).id == sid


def test_snapshot_requires_an_axis(project: Path) -> None:
    led = Ledger.init(project)
    with pytest.raises(LedgerError, match="at least one"):
        led.snapshot()


def test_snapshot_rejects_paths_outside_root(project: Path, tmp_path: Path) -> None:
    led = Ledger.init(project / "data")
    with pytest.raises(LedgerError, match="outside the ledger root"):
        led.snapshot(model=project / "model.bin")


def test_round_trip_snapshot_change_diff_checkout(project: Path) -> None:
    led = Ledger.init(project)
    first = led.snapshot(data="data", model="model.bin", config="config.json")
    original_model = (project / "model.bin").read_bytes()
    original_train = (project / "data" / "train.csv").read_bytes()

    (project / "model.bin").write_bytes(b"\x01" * 1024)
    (project / "data" / "train.csv").write_text("a,b\n9,9\n")
    second = led.snapshot(data="data", model="model.bin", config="config.json")
    assert led.get(second).parent == first

    d = led.diff(first, second)
    assert d["config"]["same"]
    assert d["model"]["same"] is False
    assert [c["path"] for c in d["model"]["changed_files"]] == ["model.bin"]
    assert [c["path"] for c in d["data"]["changed_files"]] == ["data/train.csv"]
    assert d["data"]["unchanged"] == 1
    assert d["data"]["added"] == [] and d["data"]["removed"] == []
    assert d["environment"]["same"]

    with pytest.raises(CheckoutConflict, match="--force"):
        led.checkout(first)

    report = led.checkout(first, force=True)
    assert sorted(report.restored) == ["data/train.csv", "model.bin"]
    assert report.unchanged == ["config.json", "data/test.csv"]
    assert (project / "model.bin").read_bytes() == original_model
    assert (project / "data" / "train.csv").read_bytes() == original_train

    out = led.checkout(second, into=project / "restore")
    assert (project / "restore" / "model.bin").read_bytes() == b"\x01" * 1024
    assert len(out.restored) == 4


def test_checkout_lists_extra_files_without_deleting(project: Path) -> None:
    led = Ledger.init(project)
    sid = led.snapshot(data="data")
    (project / "data" / "extra.csv").write_text("x\n")
    report = led.checkout(sid)
    assert report.extra == ["data/extra.csv"]
    assert (project / "data" / "extra.csv").exists()


def test_diff_reports_added_and_removed_axis(project: Path) -> None:
    led = Ledger.init(project)
    a = led.snapshot(data="data")
    b = led.snapshot(data="data", config="config.json")
    d = led.diff(a, b)
    assert d["config"]["root"] == {"a": None, "b": "config.json"}
    assert [x["path"] for x in d["config"]["added"]] == ["config.json"]
    assert d["data"]["same"]


def test_log_newest_first(project: Path) -> None:
    led = Ledger.init(project)
    a = led.snapshot(data="data")
    b = led.snapshot(config="config.json")
    assert [s.id for s in led.log()] == [b, a]


def test_module_level_shortcuts(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ledger

    ledger.init(project)
    monkeypatch.chdir(project / "data")
    sid = ledger.snapshot(data="data", root=project)
    assert ledger.log(root=project)[0].id == sid
    # find() walks up from cwd
    assert ledger.snapshot(config="config.json") != sid
