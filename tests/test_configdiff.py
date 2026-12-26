import difflib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from ledger.api import Ledger
from ledger.cli import main
from ledger.configdiff import (
    ConfigParseError,
    diff_config_text,
    diff_trees,
    flatten,
    load_config,
    type_name,
)


def test_type_names_distinguish_bool_int_float_str_null() -> None:
    assert [type_name(v) for v in (True, 1, 1.0, "1", None, [], {})] == [
        "bool",
        "int",
        "float",
        "str",
        "null",
        "list",
        "dict",
    ]


def test_flatten_paths_and_empty_containers() -> None:
    assert flatten({"a": {"b": 1, "c": [10, {"d": 2}]}, "e": {}, "f": []}) == {
        "a.b": 1,
        "a.c[0]": 10,
        "a.c[1].d": 2,
        "e": {},
        "f": [],
    }
    assert flatten(5) == {"<root>": 5}


def test_diff_ops() -> None:
    a = {"lr": 0.1, "depth": 3, "name": "x", "seed": 1, "opt": {"beta": 0.9}}
    b = {"lr": 0.2, "depth": "3", "name": "x", "opt": {"beta": 0.9, "eps": 1e-8}}
    ops = {(c.op, c.key): c for c in diff_trees(a, b)}
    assert set(ops) == {
        ("changed", "lr"),
        ("type_changed", "depth"),
        ("removed", "seed"),
        ("added", "opt.eps"),
    }
    assert ops[("changed", "lr")].old == 0.1 and ops[("changed", "lr")].new == 0.2
    assert ops[("type_changed", "depth")].old_type == "int"
    assert ops[("type_changed", "depth")].new_type == "str"
    assert ops[("added", "opt.eps")].new_type == "float"


def test_bool_vs_int_is_a_type_change() -> None:
    assert diff_trees({"x": True}, {"x": 1})[0].op == "type_changed"
    assert diff_trees({"x": 1}, {"x": 1.0})[0].op == "type_changed"


def test_reorder_and_comments_produce_no_diff_where_text_diff_does() -> None:
    a = "# training\nlr: 0.1\ndepth: 3\nname: x\n"
    b = "name: x   # renamed section\ndepth: 3\n# lowered\nlr: 0.1\n"
    assert diff_config_text(a, b, ".yaml") == []
    assert len(list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm=""))) > 0


def test_planted_change_hidden_in_noise() -> None:
    a = "model:\n  depth: 3\n  lr: 0.1\ndata:\n  path: d.csv\n"
    b = "# reformatted\ndata:\n  path: d.csv\nmodel:\n  lr: 0.1\n  depth: 4\n"
    changes = diff_config_text(a, b, ".yaml")
    assert [(c.op, c.key, c.old, c.new) for c in changes] == [("changed", "model.depth", 3, 4)]


def test_json_and_toml() -> None:
    assert diff_config_text('{"a": 1}', '{"a": 2}', ".json")[0].key == "a"
    changes = diff_config_text("[s]\nx = 1\n", '[s]\nx = 1\ny = "z"\n', ".toml")
    assert [(c.op, c.key) for c in changes] == [("added", "s.y")]


def test_unsupported_and_broken_inputs() -> None:
    with pytest.raises(ConfigParseError, match="unsupported"):
        load_config("x", ".ini")
    with pytest.raises(ConfigParseError):
        load_config("{", ".json")


def test_ledger_diff_includes_config_keys(tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text("lr: 0.1\ndepth: 3\n")
    led = Ledger.init(tmp_path)
    a = led.snapshot(config="train.yaml")
    cfg.write_text("depth: 3\nlr: 0.01\nwarmup: true\n")
    b = led.snapshot(config="train.yaml")
    keys = led.diff(a, b)["config"]["keys"]
    assert [(k["op"], k["key"]) for k in keys] == [("changed", "lr"), ("added", "warmup")]
    assert keys[0]["file"] == "train.yaml"


def test_ledger_diff_reports_unparseable_config(tmp_path: Path) -> None:
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"a": 1}))
    led = Ledger.init(tmp_path)
    a = led.snapshot(config="c.json")
    cfg.write_text("{ not json")
    b = led.snapshot(config="c.json")
    d = led.diff(a, b)["config"]
    assert d["keys"] == [] and d["parse_errors"][0]["file"] == "c.json"


def _ops(a: object, b: object, defaults: object = None) -> list[tuple]:
    return [(c.op, c.old_key, c.key) for c in diff_trees(a, b, defaults=defaults)]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({"lr": 0.1}, {"learning_rate": 0.1}),
        ({"num_layer": 4}, {"num_layers": 4}),
        ({"model": {"dropout": 0.2}}, {"train": {"dropout": 0.2}}),
    ],
)
def test_rename_is_one_change(old: dict, new: dict) -> None:
    ((op, was, now),) = _ops(old, new)
    assert op == "renamed" and was in flatten(old) and now in flatten(new)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({"epochs": 10}, {"hidden": 10}),  # same value, unrelated names
        ({"lr": 0.1}, {"learning_rate": 0.2}),  # related names, different value
        ({"lr": 1}, {"learning_rate": 1.0}),  # different type
        ({"a": {"lr": 1}}, {"b": {"lr": 1}, "c": {"lr": 1}}),  # two candidates
    ],
)
def test_uncertain_rename_stays_removed_and_added(old: dict, new: dict) -> None:
    assert {op for op, _, _ in _ops(old, new)} == {"removed", "added"}


def test_defaults_hide_values_written_out_in_full() -> None:
    defaults = {"lr": 0.1, "opt": {"name": "adam", "eps": 1e-8}, "layers": [1, 2, 3]}
    assert _ops({}, defaults, defaults) == []
    assert _ops({"opt": {}}, {"opt": {"name": "adam"}}, defaults) == []
    (change,) = diff_trees({}, {"opt": {"eps": 1e-6}}, defaults=defaults)
    assert (change.op, change.key, change.old) == ("changed", "opt.eps", 1e-8)
    assert change.old_is_default and not change.new_is_default


def test_defaults_do_not_merge_lists_or_reach_below_a_plain_value() -> None:
    defaults = {"opt": {"name": "adam"}, "layers": [1, 2, 3]}
    assert _ops({"layers": [1]}, {"layers": [1]}, defaults) == []
    assert ("removed", None, "layers[2]") in _ops({}, {"layers": [1]}, defaults)
    assert ("removed", None, "opt.name") in _ops({}, {"opt": None}, defaults)


def test_diff_with_defaults_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    led = Ledger.init(tmp_path)
    (tmp_path / "defaults.toml").write_text("depth = 3\nlr = 0.1\n")
    cfg = tmp_path / "c.yaml"
    cfg.write_text("seed: 1\n")
    led.snapshot(config=cfg, tags=["a"])
    cfg.write_text("random_seed: 1\ndepth: 3\nlr: 0.2\n")
    led.snapshot(config=cfg, tags=["b"])
    out = CliRunner().invoke(main, ["diff", "a", "b", "--defaults", "defaults.toml"]).output
    assert "c.yaml:lr = 0.1 [default] -> 0.2 (float)" in out
    assert "c.yaml:seed renamed to random_seed = 1" in out
    assert "depth" not in out
