"""Portable integration test for the R3 scoring pipeline.

Builds small synthetic artifacts (preprocessing, Isolation Forest,
Autoencoder) in a temporary directory, then checks AnomalyScorer.
No absolute paths, no real dataset, no prototype artifacts.

Run from the project root:
    python -m pytest tests/test_scoring.py -v
"""
import os
import sys

import numpy as np
import pytest

# Make "from src.... import ..." work when run from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import NIDSPreprocessor
from src.models.anomaly_if import IsolationForestDetector
from src.models.anomaly_ae import AutoencoderDetector
from src.scoring import AnomalyScorer

FEATURES = ["bytes", "pkts", "ttl", "win"]
LOG_COLUMNS = ("bytes", "pkts")
INPUT_DIM = len(FEATURES)


def make_normal(rng, n):
    """Synthetic 'Benign' traffic: positive heavy-tailed + Gaussian columns."""
    return np.column_stack([
        rng.lognormal(mean=7, sigma=0.5, size=n),   # bytes
        rng.lognormal(mean=3, sigma=0.3, size=n),   # pkts
        rng.normal(64, 2, size=n),                  # ttl
        rng.normal(30000, 1000, size=n),            # win
    ]).astype(np.float32)


def make_anomalies(rng, n):
    """Synthetic 'Attack' traffic, clearly different from the normal data."""
    X = make_normal(rng, n)
    X[:, 0] *= 1000.0
    X[:, 1] *= 50.0
    X[:, 2] += 120.0
    X[:, 3] -= 25000.0
    return X


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Fit and save the three artifacts once for all tests in this file."""
    tmp = tmp_path_factory.mktemp("r3_artifacts")
    rng = np.random.default_rng(42)

    X_train = make_normal(rng, 800)
    X_val = make_normal(rng, 200)
    X_test = np.vstack([make_normal(rng, 50), make_anomalies(rng, 50)])
    y_test = np.array([0] * 50 + [1] * 50)

    # 1. Preprocessing: fit on normal training data only, then save.
    prep = NIDSPreprocessor(clip_value=10.0)
    Z_train = prep.fit_transform(X_train, FEATURES, log_columns=LOG_COLUMNS)
    Z_val = prep.transform(X_val)
    prep_path = str(tmp / "preprocessing.npz")
    prep.save(prep_path)

    # 2. Isolation Forest: train, calibrate, save.
    iso = IsolationForestDetector(n_estimators=50, random_state=42)
    iso.fit(Z_train)
    if_thresholds = iso.calibrate_thresholds(Z_val)
    if_path = str(tmp / "iso.pkl")
    iso.save(if_path)

    # 3. Autoencoder: train with validation data, calibrate, save.
    ae = AutoencoderDetector(INPUT_DIM)
    ae.fit(Z_train, epochs=10, batch_size=64, validation_data=Z_val, patience=3)
    ae_thresholds = ae.calibrate_thresholds(Z_val)
    ae_path = str(tmp / "ae.npz")
    ae.save(ae_path)

    # In-memory scores, to compare with the reloaded scorer later.
    Z_test = prep.transform(X_test)
    return {
        "prep_path": prep_path,
        "if_path": if_path,
        "ae_path": ae_path,
        "if_threshold": if_thresholds["threshold_99"],
        "ae_threshold": ae_thresholds["threshold_99"],
        "X_test": X_test,
        "y_test": y_test,
        "if_scores_mem": np.asarray(iso.score(Z_test)),
        "ae_scores_mem": np.asarray(ae.score(Z_test)),
    }


def build_scorer(a, **overrides):
    kwargs = dict(
        isolation_forest_path=a["if_path"],
        autoencoder_path=a["ae_path"],
        preprocessing_path=a["prep_path"],
        input_dim=INPUT_DIM,
        if_threshold=a["if_threshold"],
        ae_threshold=a["ae_threshold"],
    )
    kwargs.update(overrides)
    return AnomalyScorer(**kwargs)


# ---------------------------------------------------------------- 1-4 artifacts

def test_artifacts_saved(artifacts):
    for key in ("prep_path", "if_path", "ae_path"):
        assert os.path.isfile(artifacts[key]), f"missing artifact: {key}"


def test_thresholds_are_finite(artifacts):
    assert np.isfinite(artifacts["if_threshold"])
    assert np.isfinite(artifacts["ae_threshold"])


def test_scorer_loads_all_artifacts(artifacts):
    scorer = build_scorer(artifacts)
    assert scorer.preprocessor.feature_names == FEATURES


# ---------------------------------------------------------------- 5-6 scoring

def test_score_batch_keys_and_shapes(artifacts):
    out = build_scorer(artifacts).score_batch(artifacts["X_test"])
    n = len(artifacts["X_test"])
    assert set(out) == {"if_score", "ae_score", "if_prediction", "ae_prediction"}
    for key, value in out.items():
        value = np.asarray(value)
        assert value.shape == (n,), f"{key} has shape {value.shape}"
        assert np.isfinite(value).all(), f"{key} contains NaN/Inf"
    for key in ("if_prediction", "ae_prediction"):
        assert set(np.unique(out[key])) <= {0, 1}


def test_predictions_follow_thresholds(artifacts):
    out = build_scorer(artifacts).score_batch(artifacts["X_test"])
    assert np.array_equal(
        out["if_prediction"], (out["if_score"] > artifacts["if_threshold"]).astype(int))
    assert np.array_equal(
        out["ae_prediction"], (out["ae_score"] > artifacts["ae_threshold"]).astype(int))


def test_anomalies_score_higher_than_normal(artifacts):
    """Sanity check on synthetic data only: NOT a real performance result."""
    out = build_scorer(artifacts).score_batch(artifacts["X_test"])
    y = artifacts["y_test"]
    for key in ("if_score", "ae_score"):
        s = np.asarray(out[key])
        assert s[y == 1].mean() > s[y == 0].mean(), key


def test_single_row_batch(artifacts):
    out = build_scorer(artifacts).score_batch(artifacts["X_test"][:1])
    assert np.asarray(out["if_score"]).shape == (1,)


# ---------------------------------------------------------------- 7 invalid input

@pytest.mark.parametrize("bad", [
    "wrong_dim", "one_dim", "empty", "nan", "inf",
])
def test_invalid_input_rejected(artifacts, bad):
    scorer = build_scorer(artifacts)
    X = artifacts["X_test"][:5].copy()
    if bad == "wrong_dim":
        X = X[:, :-1]
    elif bad == "one_dim":
        X = X[0]
    elif bad == "empty":
        X = X[:0]
    elif bad == "nan":
        X[0, 0] = np.nan
    elif bad == "inf":
        X[1, 2] = np.inf
    with pytest.raises(ValueError):
        scorer.score_batch(X)


def test_input_dim_mismatch_rejected(artifacts):
    with pytest.raises(ValueError):
        build_scorer(artifacts, input_dim=INPUT_DIM + 1)


@pytest.mark.parametrize("which", ["if_threshold", "ae_threshold"])
def test_non_finite_threshold_rejected(artifacts, which):
    with pytest.raises(ValueError):
        build_scorer(artifacts, **{which: float("nan")})


# ---------------------------------------------------------------- 8 consistency

def test_reloaded_scores_match_in_memory_models(artifacts):
    out = build_scorer(artifacts).score_batch(artifacts["X_test"])
    np.testing.assert_allclose(out["if_score"], artifacts["if_scores_mem"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out["ae_score"], artifacts["ae_scores_mem"], rtol=1e-5, atol=1e-6)


def test_two_scorers_give_identical_scores(artifacts):
    a = build_scorer(artifacts).score_batch(artifacts["X_test"])
    b = build_scorer(artifacts).score_batch(artifacts["X_test"])
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


# ---------------------------------------------------------------- encoded features

def test_scorer_with_encoded_features(tmp_path):
    """Bits / one-hot make the encoded matrix wider than the raw input:
    the Autoencoder must be built with preprocessor.output_dim, not input_dim."""
    rng = np.random.default_rng(7)
    names = ["bytes", "proto", "flags"]
    def make(n):
        return np.column_stack([rng.lognormal(7, 0.5, n),
                                rng.choice([6, 17], n),
                                rng.choice([24, 27], n)]).astype(np.float32)
    X_train, X_val = make(600), make(200)

    prep = NIDSPreprocessor().fit(X_train, names, log_columns=["bytes"],
                                  onehot_columns=["proto"], bit_columns={"flags": 8})
    assert prep.output_dim == 1 + 3 + 8                      # wider than the 3 raw features
    Z_train, Z_val = prep.transform(X_train), prep.transform(X_val)
    prep.save(str(tmp_path / "prep.npz"))

    iso = IsolationForestDetector(n_estimators=20, random_state=0)
    iso.fit(Z_train)
    iso.save(str(tmp_path / "iso.pkl"))
    ae = AutoencoderDetector(prep.output_dim)
    ae.fit(Z_train, epochs=3, batch_size=64, validation_data=Z_val, patience=2)
    ae.save(str(tmp_path / "ae.npz"))

    scorer = AnomalyScorer(str(tmp_path / "iso.pkl"), str(tmp_path / "ae.npz"),
                           str(tmp_path / "prep.npz"), input_dim=3,
                           if_threshold=iso.calibrate_thresholds(Z_val)["threshold_99"],
                           ae_threshold=ae.calibrate_thresholds(Z_val)["threshold_99"])
    assert scorer.model_dim == 12
    out = scorer.score_batch(make(10))                       # raw input: 3 columns
    assert np.asarray(out["ae_score"]).shape == (10,)
    with pytest.raises(ValueError):
        scorer.score_batch(make(10)[:, :2])
