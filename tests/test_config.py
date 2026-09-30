"""Unit tests for config hashing, seeding and provenance."""

import numpy as np
import pytest

from src.config import config_hash, load_config, set_seed


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_config_roundtrip(tmp_path):
    cfg = load_config(_write(tmp_path, "seed: 0\nstride: 4\n"))
    assert cfg["seed"] == 0 and cfg["stride"] == 4
    assert cfg["_config_path"].endswith("c.yaml")


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_load_config_rejects_non_mapping(tmp_path):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, "- a\n- b\n"))


def test_config_hash_is_stable_and_order_independent():
    a = {"stride": 4, "size": [448, 252], "seed": 0}
    b = {"seed": 0, "size": [448, 252], "stride": 4}
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash({**a, "stride": 8})


def test_config_hash_ignores_bookkeeping_keys():
    a = {"stride": 4, "_config_path": "x.yaml"}
    assert config_hash(a) == config_hash({"stride": 4, "_config_path": "y.yaml"})


def test_config_hash_subset_keys_isolate_cache_identity():
    """Changing a non-feature key must not invalidate the feature cache."""
    keys = ["backbone", "input_size", "stride"]
    base = {"backbone": "dinov2_vits14", "input_size": [448, 252], "stride": 4}
    assert config_hash({**base, "budget": 0.05}, keys) == config_hash(
        {**base, "budget": 0.10}, keys
    )


def test_set_seed_makes_numpy_reproducible():
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    assert np.allclose(a, np.random.rand(5))
