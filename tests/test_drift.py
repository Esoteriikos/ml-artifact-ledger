"""Drift checks against a service running in its own process."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from ledger.api import Ledger
from ledger.cli import main
from ledger.drift import DriftError, Loaded

SERVICE = """
import sys
from ledger.drift import Loaded
loaded = Loaded()
loaded.model("deployed/m.bin").read_bytes()
settings = loaded.config("deployed/c.yaml")
print(loaded.serve(port=0), flush=True)
for line in sys.stdin:  # change a setting in memory when told to
    key, value = line.split()
    settings[key] = float(value)
    print("ok", flush=True)
"""


@pytest.fixture
def project(tmp_path: Path) -> Ledger:
    (tmp_path / "model.bin").write_bytes(b"weights")
    (tmp_path / "c.yaml").write_text("lr: 0.1\nname: x\ndb_password: hunter2\n")
    led = Ledger.init(tmp_path)
    led.snapshot(model="model.bin", config="c.yaml", tags=["live"])
    (tmp_path / "deployed").mkdir()
    (tmp_path / "deployed" / "m.bin").write_bytes(b"weights")
    (tmp_path / "deployed" / "c.yaml").write_text((tmp_path / "c.yaml").read_text())
    return led


@pytest.fixture
def service(project: Ledger) -> Iterator[tuple[str, subprocess.Popen[str]]]:
    proc = subprocess.Popen(
        [sys.executable, "-c", SERVICE],
        cwd=project.root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    yield f"http://127.0.0.1:{proc.stdout.readline().strip()}/ledger", proc
    proc.stdin.close()
    proc.terminate()
    proc.wait(10)
    proc.stdout.close()


def test_running_service_in_sync_then_drifting_in_memory(project: Ledger, service) -> None:
    url, proc = service
    report = project.drift("live", url)
    assert report.in_sync and report.matches == ["model", "config", "packages"]
    assert any("db_password" in line for line in report.unchecked)

    # New files on disk are not what the process is using, so they are not drift.
    (project.root / "deployed" / "m.bin").write_bytes(b"next release")
    assert project.drift("live", url).in_sync

    # A setting changed in memory is drift, although every file still matches.
    proc.stdin.write("lr 0.5\n")
    proc.stdin.flush()
    assert proc.stdout.readline().strip() == "ok"
    assert project.drift("live", url).differences == ["config: lr is 0.5, recorded 0.1"]


def test_planted_model_data_and_package_drift(project: Ledger) -> None:
    led = project
    (led.root / "data").mkdir()
    (led.root / "data" / "a.csv").write_text("1")
    (led.root / "data" / "b.csv").write_text("2")
    led.snapshot(data="data", model="model.bin", config="c.yaml", tags=["full"])
    loaded = Loaded()
    loaded.model(led.root / "model.bin")
    loaded.config(led.root / "c.yaml")
    loaded.data(led.root / "data")
    assert led.drift("full", loaded.report()).in_sync

    (led.root / "data" / "b.csv").write_text("3")
    (led.root / "data" / "c.csv").write_text("4")
    (led.root / "model.bin").write_bytes(b"other weights")
    loaded.data(led.root / "data")
    loaded.model(led.root / "model.bin")
    live = json.loads(json.dumps(loaded.report()))
    live["packages"]["numpy"] = "0.1"
    found = led.drift("full", live).differences
    assert [line.split(" is ")[0] for line in found[:3]] == [
        "model: model.bin",
        "data: c.csv",
        "data: b.csv",
    ]
    assert found[3].startswith("package: numpy 0.1, recorded")
    assert len(led.drift("full", live, packages=False).differences) == 3


def test_secret_values_never_leave_the_service(project: Ledger) -> None:
    loaded = Loaded()
    loaded.config(project.root / "c.yaml")
    assert "hunter2" not in json.dumps(loaded.report())


def test_config_types_and_defaults(project: Ledger) -> None:
    loaded = Loaded(hide=())
    loaded.config({"lr": "0.1", "name": "x", "db_password": "hunter2", "batch": 8})
    lines = project.drift("live", loaded.report(), packages=False).differences
    assert lines == [
        "config: batch = 8 is set but not recorded",
        "config: lr is '0.1', recorded 0.1",
    ]
    (project.root / "defaults.yaml").write_text("batch: 8\n")
    lines = project.drift(
        "live", loaded.report(), project.root / "defaults.yaml", packages=False
    ).differences
    assert lines == ["config: lr is '0.1', recorded 0.1"]


def test_command_line_exit_codes(project: Ledger, service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project.root)
    url, _ = service
    result = CliRunner().invoke(main, ["drift", "live", url])
    assert result.exit_code == 0 and "in sync" in result.output
    (project.root / "c.yaml").write_text("lr: 0.2\nname: x\ndb_password: a\n")
    project.snapshot(model="model.bin", config="c.yaml", tags=["next"])
    result = CliRunner().invoke(main, ["drift", "next", url])
    assert result.exit_code == 1 and "lr is 0.1, recorded 0.2" in result.output
    assert CliRunner().invoke(main, ["drift", "live", url + "x"]).exit_code == 2


def test_addresses_that_cannot_be_asked(project: Ledger) -> None:
    for url in ("ftp://x/ledger", "http://127.0.0.1:9/ledger"):
        with pytest.raises(DriftError):
            project.drift("live", url)
