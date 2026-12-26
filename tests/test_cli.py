import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from ledger.cli import main


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.csv").write_text("a,b\n1,2\n")
    (tmp_path / "model.bin").write_bytes(b"m" * 100)
    (tmp_path / "config.json").write_text(json.dumps({"lr": 0.1}))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*args: str, expect: int = 0):
    result = CliRunner().invoke(main, list(args), catch_exceptions=False)
    assert result.exit_code == expect, result.output
    return result.output


def test_commands_before_init_explain(project: Path) -> None:
    out = run("log", expect=1)
    assert "ledger init" in out


def test_full_cli_flow(project: Path) -> None:
    assert "initialized" in run("init")
    out = run(
        "snapshot",
        "--data",
        "data",
        "--model",
        "model.bin",
        "--config",
        "config.json",
        "-t",
        "v1",
        "-m",
        "first",
    )
    assert out.startswith("snapshot ")
    first = json.loads(run("log", "--json"))[0]["id"]

    (project / "model.bin").write_bytes(b"n" * 100)
    run("snapshot", "--data", "data", "--model", "model.bin", "--config", "config.json")
    log_out = run("log")
    assert log_out.count("\n") >= 2 and "[v1]" in log_out

    d = run("diff", "v1", "HEAD")
    assert "model   model.bin" in d and "~ model.bin" in d
    assert "data    data" in d and "unchanged" in d
    dj = json.loads(run("diff", first, "HEAD", "--json"))
    assert dj["model"]["same"] is False and dj["config"]["same"]

    out = run("checkout", "v1", expect=1)
    assert "--force" in out
    out = run("checkout", "v1", "--force")
    assert "restored  model.bin" in out
    assert (project / "model.bin").read_bytes() == b"m" * 100

    out = run("checkout", "HEAD", "--into", "restored", "--axis", "model")
    assert (project / "restored" / "model.bin").read_bytes() == b"n" * 100
    assert not (project / "restored" / "config.json").exists()

    show = run("show", "v1")
    assert "config (config.json, file)" in show and "data/train.csv" in show

    model_hash = dj["model"]["hash"]["a"]
    uses = run("uses", model_hash[:10])
    assert first[:12] in uses
    run("uses", "deadbeef", expect=1)

    status = run("status")
    assert "snapshots 2" in status


def test_snapshot_missing_path_is_a_usage_error(project: Path) -> None:
    run("init")
    out = run("snapshot", "--data", "nope", expect=2)
    assert "does not exist" in out
