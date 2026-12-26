from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from ledger.api import Ledger
from ledger.cli import main
from ledger.schema import build, check

HISTORY = [
    {"lr": 0.1, "epochs": 10, "seed": 0, "opt": {"name": "adam"}, "layers": [64, 32]},
    {"lr": 0.01, "epochs": 10, "seed": 0, "opt": {"name": "sgd"}, "layers": [64]},
    {"lr": 0.3, "epochs": 10, "seed": 0, "opt": {"name": "adam"}, "layers": [8], "warmup": 5},
]


def test_history_says_what_is_tuned_constant_and_optional() -> None:
    s = build("c.yaml", HISTORY)
    assert s.constant() == ["epochs", "seed"]
    assert set(s.tuned()) == {"lr", "opt.name", "layers[]"}
    assert "warmup" not in s.required() and s.keys["warmup"].present == 1
    assert (s.keys["lr"].low, s.keys["lr"].high) == (0.01, 0.3)


def test_one_version_proves_nothing_constant() -> None:
    assert build("c.yaml", HISTORY[:1]).constant() == []


@pytest.mark.parametrize(
    ("change", "level", "key", "says"),
    [
        ({"lr": "0.1"}, "error", "lr", "always float"),
        ({"epochs": True}, "error", "epochs", "always int"),
        ({"warm_up": 5}, "error", "warm_up", "did you mean warmup"),
        ({"brand_new": 1}, "note", "brand_new", "never used"),
        ({"epochs": 20}, "note", "epochs", "all 3 versions"),
        ({"lr": 5.0}, "note", "lr", "outside 0.01 to 0.3"),
    ],
)
def test_check_finds_a_planted_problem(change: dict, level: str, key: str, says: str) -> None:
    (finding,) = check(build("c.yaml", HISTORY), HISTORY[0] | change)
    assert (finding.level, finding.key) == (level, key) and says in finding.message


def test_check_reports_a_missing_key_once_when_it_was_misspelled() -> None:
    config = {k: v for k, v in HISTORY[0].items() if k != "epochs"}
    s = build("c.yaml", HISTORY)
    assert [(f.level, f.key) for f in check(s, config)] == [("error", "epochs")]
    assert [f.key for f in check(s, config | {"epoch": 10})] == ["epoch"]


def test_every_recorded_config_passes_its_own_schema() -> None:
    s = build("c.yaml", HISTORY)
    assert all(check(s, config) == [] for config in HISTORY)
    assert check(s, HISTORY[0] | {"lr": 0}) != []  # an int is fine for a float, 0 is new
    assert all(f.level == "note" for f in check(s, HISTORY[0] | {"lr": 0}))


def test_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    led = Ledger.init(tmp_path)
    for config in [*HISTORY, HISTORY[2]]:
        (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
        led.snapshot(config="c.yaml")
    out = CliRunner().invoke(main, ["schema", "c.yaml"]).output
    assert "3 version(s) in 4 snapshot(s)" in out and "always 10" in out
    (tmp_path / "new.yaml").write_text(yaml.safe_dump(HISTORY[0] | {"lr": "fast"}))
    result = CliRunner().invoke(main, ["schema", "c.yaml", "--check", "new.yaml"])
    assert result.exit_code == 1 and "always float" in result.output
    assert CliRunner().invoke(main, ["schema", "none.yaml"]).exit_code == 1
