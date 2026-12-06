"""data_loader.py (R3) - real NF-UNSW-NB15-v2 data for the anomaly detectors.

Joins the flows CSV (R1) with the split table (R2) on `row_id` and returns the
partitions R3 needs, with the features in a fixed order:

    train_benign : fit preprocessing + train IF / AE
    val_benign   : early stopping + threshold calibration
    val_attack   : ablation and model choices (never `test`)
    test         : final evaluation only (Benign + Attack)

Conventions (team agreements):
  * row_id   = position of the row in the source CSV, starting at 0 (int64).
               If the CSV has no `row_id` column, it is generated that way.
  * split    = "train" / "val" / "test";  y_bin: 0 = Benign, 1 = Attack.
  * features = `features` key of conf/features.yaml minus R3_EXCLUDED.
               `split_hash` must be included in the R3 features, otherwise
               duplicates on the R3 features could cross partitions.
No transformation here (no log, no scaling): that is NIDSPreprocessor's job,
fitted on train_benign only.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

# Excluded from the R3 baseline (tested later by ablation on val):
#   - throughputs: uint32 wrap-around (~1 % of DST_TO_SRC values corrupted)
#   - ICMP_IPV4_TYPE: non-zero on non-ICMP flows, unreliable
R3_EXCLUDED = ("SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT", "ICMP_IPV4_TYPE")
SPLIT_COLS = ("row_id", "y_bin", "y_fam", "y_fam_id", "split")
SPLIT_VALUES = {"train", "val", "test"}
CHECK_COLS = ("Label", "Attack")   # read only for the anti-shift check, never features


# ---------------------------------------------------------------- features
def load_feature_list(features_file, exclude=R3_EXCLUDED, enforce_split_hash=True):
    """Ordered R3 feature list from features.yaml, minus `exclude`.

    enforce_split_hash=False is for DIAGNOSTIC ablations only (e.g. dropping
    MIN_TTL / MAX_TTL): flows that differ only on the dropped variables may
    then sit in different partitions. Never use it for a reported model."""
    with open(features_file) as f:
        conf = yaml.safe_load(f)
    features = list(conf["features"])
    unknown = [c for c in exclude if c not in features]
    if unknown:
        raise ValueError(f"Excluded features not in features.yaml: {unknown}")
    selected = [c for c in features if c not in set(exclude)]
    missing_hash = [c for c in conf.get("split_hash", []) if c not in selected]
    if missing_hash and enforce_split_hash:
        raise ValueError(
            "split_hash must be included in the R3 features (duplicate leakage "
            f"risk otherwise). Missing: {missing_hash}")
    return selected


# ---------------------------------------------------------------- reading
def read_flows(csv_path, features, nrows=None):
    """Read row_id + features (+ Label / Attack if present) from the flows CSV.

    row_id is read from the file if present, otherwise generated as the row
    position (0, 1, 2, ...), which is the team convention.
    Label / Attack are NOT features: they are only kept to check, after the
    join, that row_id did not shift (see join_flows_and_split).
    """
    header = pd.read_csv(csv_path, nrows=0).columns
    missing = [c for c in features if c not in header]
    if missing:
        raise ValueError(f"Features missing from {csv_path}: {missing}")
    has_row_id = "row_id" in header
    label_cols = [c for c in CHECK_COLS if c in header]
    usecols = list(features) + (["row_id"] if has_row_id else []) + label_cols
    df = pd.read_csv(csv_path, usecols=usecols, nrows=nrows,
                     dtype={c: "float64" for c in features})
    if has_row_id:
        df["row_id"] = df["row_id"].astype("int64")
    else:
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    values = df[list(features)].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Features contain NaN or infinite values.")
    if df["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id in the flows file.")
    return df[["row_id"] + list(features) + label_cols]


def read_split_table(path):
    """Read R2's split table (Parquet file/folder or CSV) and validate it."""
    if os.path.isdir(path) or str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    missing = [c for c in SPLIT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Split table is missing columns: {missing}")
    df = df[list(SPLIT_COLS)].copy()
    df["row_id"] = df["row_id"].astype("int64")
    df["y_bin"] = df["y_bin"].astype("int64")
    bad_split = set(df["split"].unique()) - SPLIT_VALUES
    if bad_split:
        raise ValueError(f"Unexpected split values: {sorted(bad_split)}")
    if not set(df["y_bin"].unique()) <= {0, 1}:
        raise ValueError("y_bin must be 0 (Benign) or 1 (Attack).")
    if df["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id in the split table.")
    return df


def join_flows_and_split(flows, split_table, full=True):
    """One-to-one join on row_id, with anti-shift checks.

    * every flow must have exactly one split;
    * full=True (whole CSV read): the split table must have no orphan rows;
    * if the CSV has Label / Attack, they must equal y_bin / y_fam. A single
      mismatch means row_id are shifted (CSV filtered or reordered), which
      would otherwise silently assign flows to the wrong partitions.
    """
    merged = flows.merge(split_table, on="row_id", how="left", validate="one_to_one")
    unassigned = merged["split"].isna().sum()
    if unassigned:
        raise ValueError(f"{unassigned} flows have no entry in the split table.")
    if full and len(split_table) != len(flows):
        raise ValueError(f"Split table has {len(split_table)} rows but the CSV has "
                         f"{len(flows)}: orphan rows in the split table.")
    if "Label" in merged.columns:
        bad = int((merged["Label"].astype("int64") != merged["y_bin"]).sum())
        if bad:
            raise ValueError(f"{bad} rows with Label != y_bin: row_id are shifted.")
    if "Attack" in merged.columns:
        bad = int((merged["Attack"].astype(str).str.strip() != merged["y_fam"]).sum())
        if bad:
            raise ValueError(f"{bad} rows with Attack != y_fam: row_id are shifted.")
    return merged


# ---------------------------------------------------------------- partitions
@dataclass
class R3Data:
    features: list
    train_benign: np.ndarray
    val_benign: np.ndarray
    val_attack: np.ndarray
    val_attack_family: np.ndarray
    test: np.ndarray
    test_y_bin: np.ndarray
    test_y_fam: np.ndarray
    test_row_id: np.ndarray
    counts: dict = field(default_factory=dict)


def make_partitions(merged, features, dtype=np.float32):
    """Split the joined table into the four R3 partitions."""
    def X(mask):
        return merged.loc[mask, list(features)].to_numpy(dtype=dtype)

    split, benign = merged["split"], merged["y_bin"] == 0
    tr_b = (split == "train") & benign
    va_b = (split == "val") & benign
    va_a = (split == "val") & ~benign
    te = split == "test"
    data = R3Data(
        features=list(features),
        train_benign=X(tr_b),
        val_benign=X(va_b),
        val_attack=X(va_a),
        val_attack_family=merged.loc[va_a, "y_fam"].to_numpy(),
        test=X(te),
        test_y_bin=merged.loc[te, "y_bin"].to_numpy(dtype=np.int64),
        test_y_fam=merged.loc[te, "y_fam"].to_numpy(),
        test_row_id=merged.loc[te, "row_id"].to_numpy(dtype=np.int64),
    )
    data.counts = {"train_benign": int(tr_b.sum()), "val_benign": int(va_b.sum()),
                   "val_attack": int(va_a.sum()), "test": int(te.sum()),
                   "train_attack_ignored": int(((split == "train") & ~benign).sum())}
    return data


def load_r3_data(csv_path, split_path, features_file, exclude=R3_EXCLUDED, nrows=None,
                 enforce_split_hash=True):
    """Full pipeline: features.yaml -> flows CSV -> split table -> partitions."""
    features = load_feature_list(features_file, exclude, enforce_split_hash)
    flows = read_flows(csv_path, features, nrows=nrows)
    merged = join_flows_and_split(flows, read_split_table(split_path), full=nrows is None)
    return make_partitions(merged, features)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="R3 data loader: print partition sizes")
    p.add_argument("--csv", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--features-file", default="conf/features.yaml")
    p.add_argument("--nrows", type=int)
    a = p.parse_args()
    d = load_r3_data(a.csv, a.split, a.features_file, nrows=a.nrows)
    print(f"{len(d.features)} features: {d.features}")
    for k, v in d.counts.items():
        print(f"  {k:22s} {v:>10,}")
