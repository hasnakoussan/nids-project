"""Tests for src/data_loader.py (R3). Synthetic data only, temp dirs.

Run from the project root:
    python -m pytest tests/test_data_loader.py -v
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from src import data_loader as DL  # noqa: E402

FEATURES_FILE = os.path.join(ROOT, "conf", "features.yaml")
EXTRA_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack"]


def all_features():
    import yaml
    with open(FEATURES_FILE) as f:
        return list(yaml.safe_load(f)["features"])


def make_flows_csv(path, n=200, with_row_id=False, seed=0):
    """Fake flows CSV with the 35 candidate features + extra columns."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 1000, n).astype(float) for c in all_features()})
    df["IPV4_SRC_ADDR"] = "10.0.0.1"
    df["IPV4_DST_ADDR"] = "10.0.0.2"
    df["Label"] = (np.arange(n) % 5 == 0).astype(int)
    df["Attack"] = np.where(df["Label"] == 1, "DoS", "Benign")
    df["IN_BYTES"] = np.arange(n, dtype=float)          # marker: equals the row position
    if with_row_id:
        df.insert(0, "row_id", np.arange(n))
    df.to_csv(path, index=False)
    return df


def make_split_table(n, seed=0, shuffle=True):
    """Fake split table (NOT R2's split): train/val/test by position."""
    split = np.array(["train", "val", "test"])[np.arange(n) % 5 // 2 % 3]
    y_bin = (np.arange(n) % 5 == 0).astype(int)
    t = pd.DataFrame({"row_id": np.arange(n), "y_bin": y_bin,
                      "y_fam": np.where(y_bin == 1, "DoS", "Benign"),
                      "y_fam_id": np.where(y_bin == 1, 5, 0), "split": split})
    return t.sample(frac=1, random_state=seed) if shuffle else t


# ---------------------------------------------------------------- features

def test_feature_list_excludes_r3_columns():
    feats = DL.load_feature_list(FEATURES_FILE)
    assert len(feats) == 32
    assert not set(DL.R3_EXCLUDED) & set(feats)
    expected_order = [c for c in all_features() if c not in DL.R3_EXCLUDED]
    assert feats == expected_order


def test_feature_list_rejects_unknown_exclusion():
    with pytest.raises(ValueError):
        DL.load_feature_list(FEATURES_FILE, exclude=("NOT_A_COLUMN",))


def test_feature_list_enforces_split_hash_rule():
    # IN_BYTES is in split_hash: excluding it must be refused.
    with pytest.raises(ValueError, match="split_hash"):
        DL.load_feature_list(FEATURES_FILE, exclude=DL.R3_EXCLUDED + ("IN_BYTES",))


# ---------------------------------------------------------------- reading

def test_row_id_generated_from_position(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=50)
    feats = DL.load_feature_list(FEATURES_FILE)
    flows = DL.read_flows(p, feats)
    assert flows["row_id"].tolist() == list(range(50))
    assert np.array_equal(flows["IN_BYTES"].to_numpy(), np.arange(50))
    # no IPs; Label/Attack kept only for the anti-shift check
    assert list(flows.columns) == ["row_id"] + feats + ["Label", "Attack"]


def test_row_id_read_from_file_when_present(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=30, with_row_id=True)
    flows = DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))
    assert flows["row_id"].dtype == np.int64
    assert flows["row_id"].tolist() == list(range(30))


def test_missing_feature_in_csv_rejected(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=10).drop(columns=["IN_PKTS"]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))


def test_nan_in_features_rejected(tmp_path):
    p = tmp_path / "flows.csv"
    df = make_flows_csv(p, n=10)
    df.loc[3, "OUT_BYTES"] = np.nan
    df.to_csv(p, index=False)
    with pytest.raises(ValueError):
        DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))


# ---------------------------------------------------------------- split table

@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_split_table_csv_and_parquet(tmp_path, fmt):
    t = make_split_table(20)
    p = tmp_path / f"split.{fmt}"
    t.to_csv(p, index=False) if fmt == "csv" else t.to_parquet(p, index=False)
    out = DL.read_split_table(str(p))
    assert list(out.columns) == list(DL.SPLIT_COLS) and len(out) == 20


@pytest.mark.parametrize("bad", ["validation_value", "duplicate_row_id", "missing_col", "y_bin_2"])
def test_invalid_split_table_rejected(tmp_path, bad):
    t = make_split_table(20, shuffle=False)
    if bad == "validation_value":
        t.loc[0, "split"] = "validation"
    elif bad == "duplicate_row_id":
        t.loc[1, "row_id"] = 0
    elif bad == "missing_col":
        t = t.drop(columns=["y_fam_id"])
    elif bad == "y_bin_2":
        t.loc[0, "y_bin"] = 2
    p = tmp_path / "split.csv"
    t.to_csv(p, index=False)
    with pytest.raises(ValueError):
        DL.read_split_table(str(p))


def test_shifted_row_id_detected(tmp_path):
    """CSV read with a shift (e.g. filtered): Label != y_bin must raise."""
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=50)
    flows = DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))
    split = make_split_table(50, shuffle=False)
    split["row_id"] = (split["row_id"] + 1) % 50          # every row_id off by one
    with pytest.raises(ValueError, match="shifted"):
        DL.join_flows_and_split(flows, split)


def test_shifted_family_detected(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=50)
    flows = DL.read_flows(p, DL.load_feature_list(FEATURES_FILE)).drop(columns=["Label"])
    split = make_split_table(50, shuffle=False)
    split.loc[split["y_bin"] == 1, "y_fam"] = "Worms"      # family mismatch only
    with pytest.raises(ValueError, match="Attack != y_fam"):
        DL.join_flows_and_split(flows, split)


def test_orphan_split_rows_rejected_only_on_full_read(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=40)
    feats = DL.load_feature_list(FEATURES_FILE)
    split = make_split_table(50)                           # 10 rows too many
    with pytest.raises(ValueError, match="orphan"):
        DL.join_flows_and_split(DL.read_flows(p, feats), split, full=True)
    merged = DL.join_flows_and_split(DL.read_flows(p, feats), split, full=False)
    assert len(merged) == 40                                # partial read (nrows): allowed


def test_csv_without_labels_still_works(tmp_path):
    """e.g. ae_normal_v1_raw.csv: no Label/Attack -> no anti-shift check."""
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=20).drop(columns=["Label", "Attack"]).to_csv(p, index=False)
    flows = DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))
    assert "Label" not in flows.columns
    assert len(DL.join_flows_and_split(flows, make_split_table(20))) == 20


def test_flow_without_split_rejected(tmp_path):
    p = tmp_path / "flows.csv"
    make_flows_csv(p, n=20)
    flows = DL.read_flows(p, DL.load_feature_list(FEATURES_FILE))
    split = make_split_table(20).query("row_id != 7")
    with pytest.raises(ValueError):
        DL.join_flows_and_split(flows, split)


# ---------------------------------------------------------------- partitions

def test_partitions_are_correct(tmp_path):
    n = 200
    p, s = tmp_path / "flows.csv", tmp_path / "split.csv"
    make_flows_csv(p, n=n)
    table = make_split_table(n)                      # shuffled: join must still align
    table.to_csv(s, index=False)
    d = DL.load_r3_data(p, s, FEATURES_FILE)

    ref = table.set_index("row_id").sort_index()
    i_bytes = d.features.index("IN_BYTES")           # IN_BYTES == row position
    def rows(X):
        return set(X[:, i_bytes].astype(int))

    expect = lambda split, ybin: set(ref.index[(ref.split == split) & (ref.y_bin == ybin)])
    assert rows(d.train_benign) == expect("train", 0)
    assert rows(d.val_benign) == expect("val", 0)
    assert rows(d.val_attack) == expect("val", 1)
    assert rows(d.test) == set(ref.index[ref.split == "test"])
    assert set(d.test_row_id) == rows(d.test)
    assert np.array_equal(d.test_y_bin, ref.loc[d.test_row_id, "y_bin"].to_numpy())
    assert (d.val_attack_family == "DoS").all()

    for X in (d.train_benign, d.val_benign, d.val_attack, d.test):
        assert X.dtype == np.float32 and X.shape[1] == 32
    total = d.counts["train_benign"] + d.counts["val_benign"] + d.counts["val_attack"] \
        + d.counts["test"] + d.counts["train_attack_ignored"]
    assert total == n


def test_split_hash_rule_can_be_relaxed_for_diagnostics():
    feats = DL.load_feature_list(FEATURES_FILE, exclude=DL.R3_EXCLUDED + ("MIN_TTL", "MAX_TTL"),
                                 enforce_split_hash=False)
    assert len(feats) == 30 and "MIN_TTL" not in feats
