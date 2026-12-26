import json
from pathlib import Path

import pytest
from click.testing import CliRunner

import ledger
from ledger.api import Ledger
from ledger.cli import main


@pytest.fixture
def led(tmp_path: Path) -> Ledger:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x.csv").write_text("1")
    (tmp_path / "cfg.json").write_text(json.dumps({"lr": 1}))
    return Ledger.init(tmp_path)


def test_lineage_by_axis_and_file_hash(led: Ledger) -> None:
    a = led.snapshot(data="data", config="cfg.json", tags=["a"])
    (led.root / "cfg.json").write_text(json.dumps({"lr": 2}))
    b = led.snapshot(data="data", config="cfg.json", tags=["b"])
    (led.root / "data" / "x.csv").write_text("2")
    c = led.snapshot(data="data", config="cfg.json", tags=["c"])

    data_v1 = led.get(a).axes["data"].hash
    assert {r[0] for r in led.lineage(data_v1)} == {a, b}
    cfg_v2 = next(e.hash for e in led.entries(b, "config"))
    assert {r[0] for r in led.lineage(cfg_v2[:16])} == {b, c}
    assert led.lineage("0000") == []


def test_history_of_one_file(led: Ledger) -> None:
    a = led.snapshot(data="data")
    b = led.snapshot(data="data")
    (led.root / "data" / "x.csv").write_text("changed")
    c = led.snapshot(data="data")
    rows = led.history("data/x.csv")
    assert [r[0] for r in rows] == [c, b, a]
    assert rows[1][2] == rows[2][2] != rows[0][2]
    assert led.history(led.root / "data" / "x.csv") == rows
    assert led.history("nope") == []


def test_module_level_and_cli(led: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(led.root)
    a = ledger.snapshot(data="data")
    h = ledger.history("data/x.csv")
    assert h[0][0] == a
    assert ledger.uses(h[0][2])[0][0] == a
    out = CliRunner().invoke(main, ["history", "data/x.csv"])
    assert out.exit_code == 0 and a[:12] in out.output
    out = CliRunner().invoke(main, ["history", "missing.bin"])
    assert out.exit_code == 1
