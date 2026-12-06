"""Tests for the extended NIDSPreprocessor (R3). Synthetic data, temp dirs.

Run from the project root:
    python -m pytest tests/test_preprocessing.py -v
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from src.preprocessing import NIDSPreprocessor  # noqa: E402

CONFIG = os.path.join(ROOT, "conf", "r3_preprocessing.yaml")
FEATURES_FILE = os.path.join(ROOT, "conf", "features.yaml")


def r3_features():
    from src.data_loader import load_feature_list
    return load_feature_list(FEATURES_FILE)


def fake_r3_matrix(n=3000, seed=0):
    """Synthetic flows with realistic value types for the 32 R3 features."""
    rng = np.random.default_rng(seed)
    feats = r3_features()
    X = np.zeros((n, len(feats)), dtype=np.float32)
    col = {c: i for i, c in enumerate(feats)}
    for c in feats:
        X[:, col[c]] = rng.lognormal(3, 1, n)                      # volumes by default
    X[:, col["PROTOCOL"]] = rng.choice([6, 17], n, p=[0.8, 0.2])
    X[:, col["L7_PROTO"]] = rng.choice([0, 1, 7, 92], n)
    X[:, col["DNS_QUERY_TYPE"]] = rng.choice([0, 1], n, p=[0.9, 0.1])
    X[:, col["FTP_COMMAND_RET_CODE"]] = rng.choice([0, 230], n, p=[0.95, 0.05])
    X[:, col["L4_DST_PORT"]] = rng.choice([53, 80, 443, 111], n)
    X[:, col["L4_SRC_PORT"]] = rng.integers(0, 65536, n)
    for c in ("TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"):
        X[:, col[c]] = rng.choice([0, 24, 27], n)
    X[:, col["DNS_TTL_ANSWER"]] = rng.choice([0, 60, 10706], n)
    for c in ("MIN_TTL", "MAX_TTL"):
        X[:, col[c]] = rng.choice([31, 32, 62, 254], n)
    return X, feats


# ---------------------------------------------------------------- backward compatibility

def test_log_only_behaves_like_previous_version():
    rng = np.random.default_rng(1)
    X = rng.lognormal(2, 1, (200, 3)).astype(np.float32)
    names = ["a", "b", "c"]
    prep = NIDSPreprocessor(clip_value=10.0).fit(X, names, log_columns=["a"])
    expected = X.copy()
    expected[:, 0] = np.log1p(expected[:, 0])
    expected = np.clip((expected - expected.mean(0)) / expected.std(0), -10, 10)
    np.testing.assert_allclose(prep.transform(X), expected, rtol=1e-4, atol=1e-4)
    assert prep.output_dim == 3 and prep.output_names == names


def test_old_format_file_still_loads(tmp_path):
    """A .npz saved by the previous version (no config_json) must still work."""
    rng = np.random.default_rng(2)
    X = rng.lognormal(2, 1, (100, 2)).astype(np.float32)
    ref = NIDSPreprocessor().fit(X, ["x", "y"], log_columns=["x"])
    path = tmp_path / "old.npz"
    np.savez_compressed(path, feature_names=np.asarray(["x", "y"]),
                        log_columns=np.asarray(["x"]), mu=ref.mu, sd=ref.sd,
                        clip_value=np.array(10.0))
    loaded = NIDSPreprocessor.load(path)
    assert loaded.output_dim == 2
    np.testing.assert_allclose(loaded.transform(X), ref.transform(X), rtol=1e-6)


# ---------------------------------------------------------------- each treatment

def test_zero_above_before_log():
    X = np.array([[0], [60], [4_186_983_290]], dtype=np.float32)
    X = np.vstack([X] * 10)
    prep = NIDSPreprocessor().fit(X, ["ttl"], log_columns=["ttl"],
                                  zero_above={"ttl": 2_147_483_647})
    raw = prep._numeric_block(prep._validate_input(X))[:3, 0]
    np.testing.assert_allclose(raw, np.log1p([0, 60, 0]), rtol=1e-6)


def test_bits():
    X = np.array([[27], [0], [255], [2]], dtype=np.float32)
    prep = NIDSPreprocessor().fit(X, ["flags"], bit_columns={"flags": 8})
    out = prep.transform(X)
    assert out.shape == (4, 8)
    assert out[0].tolist() == [1, 1, 0, 1, 1, 0, 0, 0]        # 27 = FIN SYN PSH ACK
    assert out[1].sum() == 0 and out[2].sum() == 8
    assert prep.output_names[1] == "flags_bit1"


def test_onehot_vocab_from_train_and_other_column():
    train = np.array([[6]] * 500 + [[17]] * 200 + [[1]] * 3, dtype=np.float32)
    prep = NIDSPreprocessor().fit(train, ["proto"], onehot_columns=["proto"],
                                  onehot_min_count=100)
    assert prep.onehot_vocab["proto"] == [6.0, 17.0]          # 1 is too rare
    assert prep.output_names == ["proto=6", "proto=17", "proto=other"]
    out = prep.transform(np.array([[6], [17], [1], [132]], dtype=np.float32))
    assert out.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]


def test_onehot_max_categories_keeps_most_frequent():
    vals = [[v] for v in range(10) for _ in range(100 + 10 * v)]   # 9 most frequent
    prep = NIDSPreprocessor().fit(np.array(vals, np.float32), ["p"],
                                  onehot_columns=["p"], onehot_max_categories=3,
                                  onehot_min_count=1)
    assert prep.onehot_vocab["p"] == [7.0, 8.0, 9.0]


def test_onehot_decimal_values_match_exactly():
    train = np.array([[7.131]] * 200 + [[1.0]] * 200, dtype=np.float32)
    prep = NIDSPreprocessor().fit(train, ["l7"], onehot_columns=["l7"])
    out = prep.transform(np.array([[7.131], [7.0]], dtype=np.float32))
    assert out.tolist() == [[0, 1, 0], [0, 0, 1]]             # 7.0 unseen -> other


def test_ranges():
    X = np.array([[0], [80], [1023], [1024], [49151], [49152], [65535]], dtype=np.float32)
    prep = NIDSPreprocessor().fit(X, ["port"], range_columns={"port": [1024, 49152]})
    out = prep.transform(X)
    assert out.argmax(axis=1).tolist() == [0, 0, 0, 1, 1, 2, 2]
    assert prep.output_names == ["port<1024", "port[1024,49152)", "port>=49152"]


def test_binary_columns_not_scaled_numeric_columns_scaled():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.normal(100, 10, 500), rng.choice([6, 17], 500)]).astype(np.float32)
    prep = NIDSPreprocessor().fit(X, ["num", "proto"], onehot_columns=["proto"])
    out = prep.transform(X)
    assert abs(out[:, 0].mean()) < 1e-3 and abs(out[:, 0].std() - 1) < 1e-2
    assert set(np.unique(out[:, 1:])) <= {0.0, 1.0}


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("kwargs", [
    {"log_columns": ["nope"]},
    {"bit_columns": {"a": 8}, "onehot_columns": ["a"]},
    {"log_columns": ["a"], "bit_columns": {"a": 8}},
    {"range_columns": {"a": [10, 5]}},
    {"bit_columns": {"a": 0}},
])
def test_invalid_configs_rejected(kwargs):
    X = np.ones((10, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        NIDSPreprocessor().fit(X, ["a", "b"], **kwargs)


# ---------------------------------------------------------------- R3 config + save/load

def test_r3_config_on_32_features(tmp_path):
    X, feats = fake_r3_matrix()
    prep = NIDSPreprocessor.from_config(X, feats, CONFIG)
    assert prep.skipped_config_columns == []                  # config matches the 32 features
    out = prep.transform(X, feats)
    assert out.shape == (len(X), prep.output_dim) and prep.output_dim > len(feats)
    assert len(prep.output_names) == len(set(prep.output_names)) == prep.output_dim
    assert np.isfinite(out).all() and np.abs(out).max() <= 10.0

    path = tmp_path / "prep.npz"
    prep.save(path)
    loaded = NIDSPreprocessor.load(path)
    assert loaded.output_names == prep.output_names
    np.testing.assert_array_equal(loaded.transform(X), out)


def test_config_skips_dropped_feature_for_ablation():
    X, feats = fake_r3_matrix(n=500)
    i = feats.index("L4_DST_PORT")
    feats2 = feats[:i] + feats[i + 1:]
    prep = NIDSPreprocessor.from_config(np.delete(X, i, axis=1), feats2, CONFIG)
    assert prep.skipped_config_columns == ["L4_DST_PORT"]
    assert not any(n.startswith("L4_DST_PORT") for n in prep.output_names)


def test_vocab_learned_on_train_only():
    X, feats = fake_r3_matrix(n=2000)
    prep = NIDSPreprocessor.from_config(X, feats, CONFIG)
    X_test = X[:5].copy()
    X_test[:, feats.index("PROTOCOL")] = 132                 # never seen in train
    out = prep.transform(X_test)
    j = prep.output_names.index("PROTOCOL=other")
    assert (out[:, j] == 1).all()


def test_bits_value_too_large_rejected_in_fit():
    X = np.array([[27], [256]], dtype=np.float32)
    with pytest.raises(ValueError, match="bits"):
        NIDSPreprocessor().fit(X, ["flags"], bit_columns={"flags": 8})
