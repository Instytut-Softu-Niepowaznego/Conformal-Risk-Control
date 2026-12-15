"""Testy generatora, podziałów i protokołu: brak przecieku, determinizm."""

import json

import numpy as np
import pytest

from crc.data import draw_split, make_dataset
from crc.protocol import Config, save_csv, save_json


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config()


@pytest.fixture(scope="module")
def dataset(cfg):
    return make_dataset(cfg)


def test_shapes_and_labels(cfg, dataset) -> None:
    assert dataset.X_train.shape == (cfg.n_train, cfg.n_features)
    assert dataset.X_pool.shape == (cfg.n_pool, cfg.n_features)
    assert dataset.Y_pool.shape == (cfg.n_pool, cfg.n_classes)
    assert np.all(dataset.Y_train.sum(axis=1) > 0)
    assert np.all(dataset.Y_pool.sum(axis=1) > 0)


def test_generator_is_deterministic(cfg, dataset) -> None:
    again = make_dataset(cfg)
    np.testing.assert_array_equal(dataset.X_pool, again.X_pool)
    np.testing.assert_array_equal(dataset.Y_train, again.Y_train)


def test_train_and_pool_are_disjoint(dataset) -> None:
    train_rows = {row.tobytes() for row in dataset.X_train}
    assert not any(row.tobytes() in train_rows for row in dataset.X_pool)


@pytest.mark.parametrize("draw", [1, 2, 30])
def test_split_is_disjoint_partition(cfg, draw) -> None:
    split = draw_split(cfg, draw)
    cal, test = set(split.cal_idx.tolist()), set(split.test_idx.tolist())
    assert len(cal) == cfg.n_cal_max and len(test) == cfg.n_test
    assert cal.isdisjoint(test)
    assert cal | test == set(range(cfg.n_pool))


def test_calibration_sets_are_nested(cfg) -> None:
    split = draw_split(cfg, 1)
    sizes = cfg.cal_sizes
    for small, large in zip(sizes[:-1], sizes[1:], strict=True):
        np.testing.assert_array_equal(split.cal(small), split.cal(large)[:small])
    with pytest.raises(ValueError):
        split.cal(cfg.n_cal_max + 1)


def test_draws_are_reproducible_and_distinct(cfg) -> None:
    np.testing.assert_array_equal(draw_split(cfg, 3).cal_idx, draw_split(cfg, 3).cal_idx)
    assert not np.array_equal(draw_split(cfg, 3).cal_idx, draw_split(cfg, 4).cal_idx)


def test_draw_numbering_starts_at_one(cfg) -> None:
    with pytest.raises(ValueError):
        draw_split(cfg, 0)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        Config(alpha=1.5)
    with pytest.raises(ValueError):
        Config(cal_sizes=(500, 50))
    with pytest.raises(ValueError):
        Config(cal_sizes=(5000,))


def test_config_derived_values(cfg) -> None:
    assert cfg.n_test == 4500
    assert cfg.baseline_lambda == pytest.approx(0.5)


def test_save_roundtrip(tmp_path, cfg) -> None:
    save_json(tmp_path / "c.json", {"config": cfg.to_dict(), "x": np.float64(0.25)})
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))["x"] == 0.25
    save_csv(tmp_path / "r.csv", [{"a": 1, "b": 0.5}])
    assert (tmp_path / "r.csv").read_text(encoding="utf-8").splitlines() == ["a,b", "1,0.500000"]
