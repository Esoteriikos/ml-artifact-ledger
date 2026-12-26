"""Recording a command together with what it read and what it wrote."""

import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from ledger.api import Ledger, LedgerError
from ledger.cli import main

TRAIN = """
import json, pathlib
rows = pathlib.Path("data/x.csv").read_text().split()
cfg = json.loads(pathlib.Path("cfg.json").read_text())
pathlib.Path("out").mkdir(exist_ok=True)
pathlib.Path("out/model.json").write_text(json.dumps({"w": len(rows) * cfg["lr"]}))
"""


@pytest.fixture
def led(tmp_path: Path) -> Ledger:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.csv").write_text("1\n2\n3\n")
    (tmp_path / "cfg.json").write_text('{"lr": 0.5}')
    (tmp_path / "train.py").write_text(TRAIN)
    return Ledger.init(tmp_path)


def test_run_records_command_inputs_and_output(led: Ledger) -> None:
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json", code="train.py")
    snap = led.get(sid)
    assert snap.run is not None and snap.run.command == ["python", "train.py"]
    assert set(snap.axes) == {"data", "config", "code", "model"}
    assert snap.run.changed_inputs == []
    assert (led.root / "out" / "model.json").read_text() == '{"w": 1.5}'


def test_failed_command_records_nothing(led: Ledger) -> None:
    with pytest.raises(LedgerError, match="exited with code 3"):
        led.run(["python", "-c", "raise SystemExit(3)"], "out", data="data")
    with pytest.raises(LedgerError, match="could not start"):
        led.run(["no-such-program"], "out", data="data")
    assert led.log() == []


def test_inputs_are_recorded_as_they_were_before_the_run(led: Ledger) -> None:
    (led.root / "train.py").write_text(TRAIN + 'pathlib.Path("data/x.csv").write_text("gone")\n')
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json")
    snap = led.get(sid)
    assert snap.run is not None and snap.run.changed_inputs == ["data"]
    assert led.read_bytes(led.entries(sid, "data")[0].hash).split() == [b"1", b"2", b"3"]


def test_code_folder_leaves_out_the_other_axes(led: Ledger) -> None:
    (led.root / ".venv").mkdir()
    (led.root / ".venv" / "big.py").write_text("x")
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json", code=".")
    assert [e.path for e in led.entries(sid, "code")] == ["train.py"]


def test_named_environment_variables_are_recorded(
    led: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("MY_FLAG", "on")
    monkeypatch.setenv("API_TOKEN", "secret")
    sid = led.run(["python", "train.py"], "out", data="data", env=["MY_FLAG"])
    snap = led.get(sid)
    assert snap.run is not None
    assert snap.run.env["PYTHONHASHSEED"] == "0" and snap.run.env["MY_FLAG"] == "on"
    assert "API_TOKEN" not in snap.run.env


def test_run_from_the_command_line(led: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(led.root)
    args = ["run", "--data", "data", "--config", "cfg.json", "--model", "out", "-t", "v1"]
    result = CliRunner().invoke(main, [*args, "--", "python", "train.py"])
    assert result.exit_code == 0, result.output
    assert "command python train.py" in result.output
    assert led.get("v1").run is not None


def test_ledger_from_before_the_code_axis_is_upgraded(led: Ledger) -> None:
    sid = led.snapshot(data="data", tags=["old"])
    led.close()
    db = sqlite3.connect(led.dir / "ledger.db")
    db.executescript(
        """DROP TABLE runs;
           CREATE TABLE old AS SELECT * FROM axes;
           DROP TABLE axes;
           CREATE TABLE axes (snapshot_id TEXT NOT NULL REFERENCES snapshots(id),
             axis TEXT NOT NULL CHECK (axis IN ('data', 'model', 'config')), root TEXT NOT NULL,
             kind TEXT NOT NULL, hash TEXT NOT NULL, files INTEGER NOT NULL, bytes INTEGER NOT NULL,
             PRIMARY KEY (snapshot_id, axis));
           INSERT INTO axes SELECT * FROM old; DROP TABLE old;
           UPDATE meta SET value = '2' WHERE key = 'schema_version';"""
    )
    db.close()
    again = Ledger(led.root)
    assert again.get("old").id == sid and again.get("old").axes["data"].files == 1
    again.snapshot(code="train.py")


def test_ledger_from_a_newer_version_is_refused(led: Ledger) -> None:
    with led.db.conn:
        led.db.conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    led.close()
    with pytest.raises(RuntimeError, match="newer version"):
        Ledger(led.root)
