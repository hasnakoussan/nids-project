"""End-to-end test of src/train_r3.py on a small synthetic dataset.

Synthetic data only: the metrics are NOT real results.
Run from the project root:
    python -m pytest tests/test_train_r3.py -v
"""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from src import train_r3 as T  # noqa: E402

FEATURES_FILE = os.path.join(ROOT, "conf", "features.yaml")


def all_features():
    import yaml
    with open(FEATURES_FILE) as f:
        return list(yaml.safe_load(f)["features"])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Small fake flows CSV (35 features + Label/Attack) and its split table."""
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    n_benign, n_attack = 3000, 300
    n = n_benign + n_attack
    df = pd.DataFrame({c: rng.lognormal(3, 0.5, n).round() for c in all_features()})
    df["PROTOCOL"] = rng.choice([6, 17], n)
    df["L7_PROTO"] = rng.choice([0, 7], n)
    df["L4_DST_PORT"] = rng.choice([53, 80, 443], n)
    df["L4_SRC_PORT"] = rng.integers(1024, 65536, n)
    for c in ("TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"):
        df[c] = rng.choice([24, 27], n)
    df["DNS_QUERY_TYPE"] = 0
    df["FTP_COMMAND_RET_CODE"] = 0
    df["DNS_TTL_ANSWER"] = 0
    attack = np.arange(n) >= n_benign
    df.loc[attack, "IN_BYTES"] *= 1000                     # attacks look different
    df.loc[attack, "PROTOCOL"] = 132
    df["Label"] = attack.astype(int)
    fams = np.array(["DoS", "Exploits", "Worms"])
    df["Attack"] = np.where(attack, fams[np.arange(n) % 3], "Benign")
    csv_path = d / "flows.csv"
    df.to_csv(csv_path, index=False)

    split = np.array(["train", "train", "train", "val", "test"])[np.arange(n) % 5]
    table = pd.DataFrame({"row_id": np.arange(n), "y_bin": df["Label"],
                          "y_fam": df["Attack"], "y_fam_id": 0, "split": split})
    split_path = d / "split.parquet"
    table.to_parquet(split_path, index=False)
    return str(csv_path), str(split_path)


def run(dataset, tmp_path, *extra):
    csv_path, split_path = dataset
    args = T.parse_args(["--csv", csv_path, "--split", split_path,
                         "--out-dir", str(tmp_path / "model"),
                         "--results", str(tmp_path / "results.csv"),
                         "--if-trees", "30", "--ae-epochs", "3", "--batch-size", "128",
                         "--patience", "2", *extra])
    return T.run(args)


def test_train_and_validate(dataset, tmp_path):
    info = run(dataset, tmp_path)
    out = tmp_path / "model"
    for f in ("preprocessing.npz", "iso.pkl", "ae.npz", "run.json"):
        assert (out / f).exists(), f
    assert info["input_dim"] == 32 and info["output_dim"] > 32
    assert set(info["metrics"]) == {"val"}                    # test never read without --final
    assert info["final_test_evaluated"] is False
    for name in ("if", "ae"):
        t = info["thresholds"][name]
        assert t["threshold_99_9"] >= t["threshold_99"] >= t["threshold_95"]
        m = info["metrics"]["val"][name]
        assert 0 <= m["pr_auc"] <= 1 and 0 <= m["fpr_q99"] <= 1
        assert "detect_Worms_q99" in m
    saved = json.loads((out / "run.json").read_text())
    assert saved["inputs"]["csv_sha256"] and saved["features"] == info["features"]

    with open(tmp_path / "results.csv") as f:
        rows = list(csv.DictReader(f))
    assert {r["split"] for r in rows} == {"val"}
    assert {r["model"] for r in rows} == {"if_r3", "ae_r3"}


def test_final_adds_test(dataset, tmp_path):
    info = run(dataset, tmp_path, "--final", "--skip-hash")
    assert set(info["metrics"]) == {"val", "test"}
    assert info["final_test_evaluated"] is True


def test_never_overwrites(dataset, tmp_path):
    (tmp_path / "model").mkdir()
    with pytest.raises(FileExistsError):
        run(dataset, tmp_path, "--skip-hash")


def test_drop_for_ablation(dataset, tmp_path):
    info = run(dataset, tmp_path, "--drop", "L4_SRC_PORT,L4_DST_PORT", "--skip-hash")
    assert info["input_dim"] == 30
    assert info["dropped_for_ablation"] == ["L4_SRC_PORT", "L4_DST_PORT"]
    assert not any(n.startswith("L4_") for n in info["output_names"])


def test_scorer_loads_trained_artifacts(dataset, tmp_path):
    """The saved folder is directly usable by AnomalyScorer (what R4 will run)."""
    from src.scoring import AnomalyScorer
    info = run(dataset, tmp_path, "--skip-hash")
    out = tmp_path / "model"
    scorer = AnomalyScorer(str(out / "iso.pkl"), str(out / "ae.npz"),
                           str(out / "preprocessing.npz"), input_dim=info["input_dim"],
                           if_threshold=info["thresholds"]["if"]["threshold_99"],
                           ae_threshold=info["thresholds"]["ae"]["threshold_99"])
    X = pd.read_csv(dataset[0], usecols=info["features"])[info["features"]].to_numpy()
    res = scorer.score_batch(X[:50], feature_names=info["features"])
    assert np.asarray(res["ae_score"]).shape == (50,)


def test_drop_split_hash_variable_needs_explicit_flag(dataset, tmp_path):
    with pytest.raises(ValueError, match="split_hash"):
        run(dataset, tmp_path, "--drop", "MIN_TTL,MAX_TTL", "--skip-hash")
    info = run(dataset, tmp_path, "--drop", "MIN_TTL,MAX_TTL", "--allow-split-hash-drop",
               "--skip-hash")
    assert info["input_dim"] == 30 and info["split_hash_rule_relaxed"] is True
