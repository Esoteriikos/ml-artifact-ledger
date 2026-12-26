"""Rebuilding a model from its snapshot, and catching the ways that can go wrong."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from ledger.api import Ledger
from ledger.cli import main
from ledger.verify import VerifyError

TRAIN = """
import json, pathlib, random
cfg = json.loads(pathlib.Path("cfg.json").read_text())
rows = [float(r) for r in pathlib.Path("data/x.csv").read_text().split()]
rng = random.Random(cfg["seed"])
weights = [r * cfg["lr"] + cfg["noise"] * rng.gauss(0, 1) for r in rows * 50]
out = pathlib.Path("out"); out.mkdir(exist_ok=True)
(out / "model.json").write_text(json.dumps({"w": weights}))
"""
INPUTS = {"data": "data", "config": "cfg.json", "code": "train.py"}


def _config(led: Ledger, **values: object) -> None:
    cfg = {"seed": 1, "lr": 0.5, "noise": 0.0} | values
    (led.root / "cfg.json").write_text(json.dumps(cfg))


@pytest.fixture
def led(tmp_path: Path) -> Ledger:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.csv").write_text("1\n2\n3\n")
    (tmp_path / "train.py").write_text(TRAIN)
    led = Ledger.init(tmp_path)
    _config(led)
    return led


def _run(led: Ledger, **options: object) -> str:
    return led.run(["python", "train.py"], "out", **(INPUTS | options))


def test_repeatable_training_is_identical_and_leaves_the_project_alone(led: Ledger) -> None:
    sid = _run(led)
    (led.root / "out" / "model.json").write_text("work in progress")
    (led.root / "data" / "x.csv").write_text("9\n")
    report = led.verify(sid, container=False)
    assert report.verdict == "identical" and report.verified
    assert (led.root / "out" / "model.json").read_text() == "work in progress"
    assert list((led.dir / "tmp").iterdir()) == []
    assert led.db.verifications(sid)[0]["verdict"] == "identical"


@pytest.mark.parametrize("axis", ["config", "data", "code", "model"])
def test_planted_mismatch_is_caught(led: Ledger, axis: str) -> None:
    """Pair a model with one input it was not made from: the lie `verify` exists to catch."""
    _run(led)
    if axis == "config":
        _config(led, lr=0.500001)
    elif axis == "data":
        (led.root / "data" / "x.csv").write_text("1\n2\n3.00001\n")
    elif axis == "code":
        (led.root / "train.py").write_text(TRAIN.replace('* cfg["lr"]', '* cfg["lr"] + 1e-6'))
    else:
        path = led.root / "out" / "model.json"
        weights = json.loads(path.read_text())
        weights["w"][7] += 1e-6
        path.write_text(json.dumps(weights))
    honest = led.log()[0]
    axes, entries = led._record_axes(INPUTS | {"model": "out"}, INPUTS | {"model": "out"})
    lie = led._save(axes, entries, None, None, honest.environment, honest.run)
    assert led.verify(lie, container=False).verdict == "different"


def test_unseeded_training_needs_repeats(led: Ledger) -> None:
    _config(led, seed=None, noise=0.01)
    sid = _run(led)
    assert led.verify(sid, container=False).verdict == "different"
    report = led.verify(sid, container=False, repeats=3)
    assert report.verdict == "equivalent"
    assert report.files[0].spread and report.files[0].spread > 0


def test_stale_output_in_git_does_not_count_as_a_rebuild(led: Ledger) -> None:
    """The model is committed and the command writes nothing: nothing was rebuilt."""
    (led.root / "out").mkdir()
    (led.root / "out" / "model.json").write_text('{"w": [1.0]}')
    (led.root / "train.py").write_text("print('done')\n")
    _commit(led.root)
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json")
    report = led.verify(sid, container=False)
    assert report.verdict == "different"
    assert "did not write" in report.files[0].detail


def _commit(root: Path) -> None:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    (root / ".gitignore").write_text(".ledger/\n")
    for args in (["init", "-q"], ["add", "-A"], [*who, "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *args], cwd=root, check=True)


def test_code_comes_from_the_recorded_commit(led: Ledger) -> None:
    _commit(led.root)
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json")
    (led.root / "train.py").write_text("raise SystemExit('newer code')\n")
    assert led.verify(sid, container=False).verdict == "identical"
    dirty = led.snapshot(data="data")
    assert led.get(dirty).environment.git_dirty


def test_uncommitted_code_without_a_code_axis_is_refused(led: Ledger) -> None:
    _commit(led.root)
    (led.root / "train.py").write_text(TRAIN + "\n# edited\n")
    sid = led.run(["python", "train.py"], "out", data="data", config="cfg.json")
    with pytest.raises(VerifyError, match="uncommitted changes"):
        led.verify(sid, container=False)


def test_unrecorded_input_makes_the_rebuild_fail(led: Ledger) -> None:
    (led.root / "secret.txt").write_text("needed")
    (led.root / "train.py").write_text("open('secret.txt').read()\n" + TRAIN)
    sid = _run(led)
    report = led.verify(sid, container=False)
    assert report.verdict == "failed" and "secret.txt" in report.log


def test_snapshot_without_a_command_is_refused(led: Ledger) -> None:
    with pytest.raises(VerifyError, match="no recorded command"):
        led.verify(led.snapshot(data="data"), container=False)


def test_extra_file_from_a_rebuild_is_reported(led: Ledger) -> None:
    (led.root / "train.py").write_text(
        TRAIN + "import os; (out / f'log-{os.getpid()}.txt').write_text('x')\n"
    )
    sid = _run(led)
    assert led.verify(sid, container=False).verdict == "different"
    assert led.verify(sid, container=False, ignore=["out/log-*"]).verdict == "identical"


def test_exit_codes_of_the_command_line(led: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(led.root)
    _run(led)
    result = CliRunner().invoke(main, ["verify", "--here"])
    assert result.exit_code == 0 and "identical" in result.output
    assert "verified identical" in CliRunner().invoke(main, ["show"]).output
    _config(led, seed=None, noise=0.01)
    _run(led)
    assert CliRunner().invoke(main, ["verify", "--here"]).exit_code == 1
    (led.root / "train.py").write_text("import os\nassert os.path.exists('nope')\n")
    led.snapshot(data="data")
    assert CliRunner().invoke(main, ["verify", "--here"]).exit_code == 2


# ----- in containers ----------------------------------------------------------


@pytest.mark.docker
def test_container_rebuild_with_the_recorded_packages(led: Ledger, tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("six==1.17.0\n")
    (led.root / "train.py").write_text("import six\nassert six.__version__ == '1.17.0'\n" + TRAIN)
    axes, entries = _recorded_elsewhere(led)
    report = led.verify(axes, requirements=requirements)
    assert report.verdict == "identical", (report.log, report.notes)
    assert report.where.startswith("ledger-verify:") and entries


def _recorded_elsewhere(led: Ledger) -> tuple[str, int]:
    """Record a run without needing the container's packages in this environment."""
    source = (led.root / "train.py").read_text()
    (led.root / "train.py").write_text(TRAIN)
    honest = led.get(_run(led))
    (led.root / "train.py").write_text(source)
    axes, entries = led._record_axes(INPUTS | {"model": "out"}, INPUTS | {"model": "out"})
    sid = led._save(axes, entries, None, None, honest.environment, honest.run)
    return sid, len(entries)


@pytest.mark.docker
def test_container_has_no_network_and_files_belong_to_the_caller(led: Ledger) -> None:
    probe = (
        "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), 3)\n"
        "    raise SystemExit('reached the network')\nexcept OSError:\n    pass\n"
    )
    (led.root / "train.py").write_text(probe + TRAIN)
    sid, _ = _recorded_elsewhere(led)
    report = led.verify(sid, image="python:3.13-slim", keep=True)
    assert report.verdict == "identical", (report.log, report.notes)
    built = next((led.dir / "tmp").glob("verify-*/rebuild-0/out/model.json"))
    if hasattr(os, "getuid"):
        assert built.stat().st_uid == os.getuid()


@pytest.mark.docker
def test_container_that_runs_too_long_is_stopped(led: Ledger) -> None:
    (led.root / "train.py").write_text("import time\ntime.sleep(600)\n")
    sid, _ = _recorded_elsewhere(led)
    with pytest.raises(VerifyError, match="did not finish"):
        led.verify(sid, image="python:3.13-slim", timeout=10)
    names = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True
    )
    assert "ledger-verify-" not in names.stdout


@pytest.mark.docker
def test_package_that_does_not_exist_is_explained(led: Ledger, tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("no-such-package-xyz==1.0\n")
    with pytest.raises(VerifyError, match="--requirements"):
        led.verify(_run(led), requirements=requirements)
