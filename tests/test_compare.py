import json
import struct
from pathlib import Path

import numpy as np
import pytest

from ledger.compare import compare_file, overall, read_content, relative_distance

RNG = np.random.default_rng(0)


def _npz(path: Path, **arrays: np.ndarray) -> Path:
    np.savez(path, **arrays)
    return path


def _noisy(tmp_path: Path, noise: float, n: int, shift: float = 0.0) -> tuple[Path, list[Path]]:
    """A recorded weight file and n rebuilds, each off the same truth by random noise."""
    rng = np.random.default_rng(7)
    truth = rng.normal(size=2000)
    draw = lambda: truth + noise * rng.normal(size=2000)  # noqa: E731
    recorded = _npz(tmp_path / "rec.npz", w=draw() + shift * rng.normal(size=2000))
    return recorded, [_npz(tmp_path / f"r{i}.npz", w=draw()) for i in range(n)]


def test_same_bytes_are_identical_even_for_unknown_formats(tmp_path: Path) -> None:
    a, b = tmp_path / "a.pkl", tmp_path / "b.pkl"
    a.write_bytes(b"\x80opaque")
    b.write_bytes(b"\x80opaque")
    assert compare_file("m", a, [b]).outcome == "identical"


def test_exact_by_default_and_tolerance_on_request(tmp_path: Path) -> None:
    w = RNG.normal(size=100)
    a, b = _npz(tmp_path / "a.npz", w=w), _npz(tmp_path / "b.npz", w=w * (1 + 1e-7))
    assert compare_file("m", a, [b]).outcome == "different"
    assert compare_file("m", a, [b], rtol=1e-5).outcome == "equivalent"
    assert compare_file("m", a, [b], rtol=1e-9).outcome == "different"


def test_one_changed_weight_in_a_million_is_caught(tmp_path: Path) -> None:
    w = RNG.normal(size=1_000_000).astype("f4")
    x = w.copy()
    x[123] += 1.0
    a, b = _npz(tmp_path / "a.npz", w=w), _npz(tmp_path / "b.npz", w=x)
    assert compare_file("m", a, [b], rtol=1e-5).outcome == "different"


def test_small_layer_is_not_hidden_by_a_large_one(tmp_path: Path) -> None:
    big, bias = RNG.normal(size=100_000) * 100, np.ones(4)
    a = _npz(tmp_path / "a.npz", big=big, bias=bias)
    b = _npz(tmp_path / "b.npz", big=big, bias=bias * 1.01)
    result = compare_file("m", a, [b], rtol=1e-3)
    assert result.outcome == "different" and "bias" in result.detail


def test_spread_between_rebuilds_sets_the_tolerance(tmp_path: Path) -> None:
    recorded, rebuilds = _noisy(tmp_path, noise=0.01, n=3)
    assert compare_file("m", recorded, rebuilds[:1], rtol=1e-5).outcome == "different"
    assert compare_file("m", recorded, rebuilds).outcome == "equivalent"


def test_planted_change_larger_than_the_spread_is_caught(tmp_path: Path) -> None:
    recorded, rebuilds = _noisy(tmp_path, noise=0.01, n=3, shift=0.1)
    assert compare_file("m", recorded, rebuilds).outcome == "different"


def test_wild_rebuilds_are_inconclusive_not_equivalent(tmp_path: Path) -> None:
    recorded, rebuilds = _noisy(tmp_path, noise=5.0, n=3)
    assert compare_file("m", recorded, rebuilds).outcome == "inconclusive"


def test_unreadable_format(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.pkl" for i in range(4)]
    for i, p in enumerate(paths):
        p.write_bytes(bytes([i]) * 10)
    assert compare_file("m", paths[0], paths[1:2]).outcome == "different"
    assert compare_file("m", paths[0], paths[1:]).outcome == "inconclusive"
    paths[2].write_bytes(paths[1].read_bytes())
    assert compare_file("m", paths[0], paths[1:3]).outcome == "different"


def test_json_numbers_text_and_ignored_names(tmp_path: Path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"acc": 0.9, "loss": [1.0, 0.5], "note": "x", "seconds": 3.1}))
    b.write_text(json.dumps({"acc": 0.9000001, "loss": [1.0, 0.5], "note": "x", "seconds": 9.9}))
    assert compare_file("m.json", a, [b], rtol=1e-5).outcome == "different"
    ignore = ["m.json:seconds"]
    assert compare_file("m.json", a, [b], rtol=1e-5, ignore=ignore).outcome == "equivalent"
    b.write_text(a.read_text().replace('"x"', '"y"'))
    assert "note" in compare_file("m.json", a, [b], rtol=1e-5).detail


def test_missing_names_shapes_and_files(tmp_path: Path) -> None:
    a = _npz(tmp_path / "a.npz", w=np.ones(3), b=np.ones(1))
    b = _npz(tmp_path / "b.npz", w=np.ones(3))
    c = _npz(tmp_path / "c.npz", w=np.ones(4), b=np.ones(1))
    assert "not in both" in compare_file("m", a, [b], rtol=1.0).detail
    assert compare_file("m", a, [c], rtol=1.0).outcome == "different"
    assert compare_file("m", a, [tmp_path / "none.npz"]).outcome == "different"


def test_distance() -> None:
    x = np.array([1.0, np.nan, np.inf])
    assert relative_distance(x, x.copy()) == 0
    assert relative_distance(x, np.array([1.0, 2.0, np.inf])) == float("inf")
    assert relative_distance(np.zeros(3), np.zeros(3)) == 0
    assert relative_distance(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(2**0.5)
    assert relative_distance(np.array([True, False]), np.array([True, True])) > 0


def test_safetensors_are_read_without_the_library(tmp_path: Path) -> None:
    w, half = np.arange(6, dtype="<f4").reshape(2, 3), np.array([1.5, -2.0], "<f4")
    bf16 = (half.view("<u4") >> 16).astype("<u2").tobytes()
    header = json.dumps(
        {
            "w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
            "h": {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]},
        }
    ).encode()
    path = tmp_path / "m.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + w.tobytes() + bf16)
    content = read_content(path)
    assert content is not None
    np.testing.assert_array_equal(content.arrays["w"], w)
    np.testing.assert_array_equal(content.arrays["h"], half)


def test_pickles_inside_numpy_files_are_not_loaded(tmp_path: Path) -> None:
    path = tmp_path / "m.npy"
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    assert read_content(path) is None


def test_overall_is_the_weakest_file(tmp_path: Path) -> None:
    a = _npz(tmp_path / "a.npz", w=np.ones(3))
    b = _npz(tmp_path / "b.npz", w=np.ones(3) * 1.0001)
    same, close = compare_file("x", a, [a]), compare_file("y", a, [b], rtol=0.01)
    assert overall([same, close]) == "equivalent"
    assert overall([same, close, compare_file("z", a, [b])]) == "different"
