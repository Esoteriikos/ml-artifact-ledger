import difflib
import json
from pathlib import Path

import pytest

from ledger.api import Ledger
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
