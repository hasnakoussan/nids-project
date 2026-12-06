#!/usr/bin/env python3
"""Build the reproducible RF dataset from the original CSV and R2 split table."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / (
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
)
SPLIT = ROOT / "R2/split_v1/split_labels_v1.parquet"
FEATURES_YAML = ROOT / "conf/features.yaml"
OUT_DIR = ROOT / "R1/phase1bis/samples/rf_train_balanced_v1"
REPORT_DIR = ROOT / "R1/phase1bis/reports"
OUTPUT = OUT_DIR / "rf_train_balanced_v1.parquet"
MANIFEST = OUT_DIR / "MANIFEST.json"
REPORT = REPORT_DIR / "rf_train_balanced_v1_counts.csv"

SEED = 42
BENIGN_FRACTION = 0.20
CHUNK_SIZE = 100_000


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_features():
    content = FEATURES_YAML.read_text(encoding="utf-8")
    section = content.split("features:", 1)[1].split("split_hash:", 1)[0]
    features = re.findall(r"^  - ([A-Z0-9_]+)$", section, re.M)
    if len(features) != 35 or len(set(features)) != 35:
        raise ValueError(f"Expected 35 unique features, got {len(features)}")
    return features


def main():
    for path in (SOURCE, SPLIT, FEATURES_YAML):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    features = read_features()
    output_columns = (
        ["row_id"] + features
        + ["Label", "Attack", "y_bin", "y_fam", "y_fam_id", "split"]
    )

    print("[1/5] Loading and validating R2 split table...")
    split_df = pd.read_parquet(SPLIT).sort_values("row_id").reset_index(drop=True)

    expected_rows = 2_390_275
    if len(split_df) != expected_rows:
        raise ValueError(f"Unexpected split row count: {len(split_df)}")
    if split_df["row_id"].duplicated().any():
        raise ValueError("Duplicate row_id in split table")
    if not np.array_equal(
        split_df["row_id"].to_numpy(dtype=np.int64),
        np.arange(expected_rows, dtype=np.int64),
    ):
        raise ValueError("row_id is not the expected continuous range")
    if set(split_df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Unexpected split values")

    benign_train_ids = split_df.loc[
        (split_df["split"] == "train") & (split_df["y_fam"] == "Benign"),
        "row_id",
    ].to_numpy(dtype=np.int64)

    n_selected = round(len(benign_train_ids) * BENIGN_FRACTION)
    selected_benign_ids = np.sort(
        pd.Series(benign_train_ids)
        .sample(n=n_selected, random_state=SEED)
        .to_numpy(dtype=np.int64)
    )

    print(f"Benign train disponibles : {len(benign_train_ids):,}")
    print(f"Benign train sélectionnés : {len(selected_benign_ids):,}")
    print(f"Fraction : {BENIGN_FRACTION:.0%} | seed : {SEED}")

    dtype_map = {column: "float64" for column in features}
    dtype_map.update({"Label": "int32", "Attack": "string"})

    temporary_output = OUTPUT.with_suffix(".tmp.parquet")
    if temporary_output.exists():
        temporary_output.unlink()

    writer = None
    output_schema = None
    counts = Counter()
    total_written = 0
    offset = 0

    print("[2/5] Reading source CSV in chunks and joining on row_id...")
    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(
                SOURCE,
                usecols=features + ["Label", "Attack"],
                dtype=dtype_map,
                chunksize=CHUNK_SIZE,
            ),
            start=1,
        ):
            chunk = chunk[features + ["Label", "Attack"]].copy()
            row_ids = np.arange(offset, offset + len(chunk), dtype=np.int64)
            chunk.insert(0, "row_id", row_ids)

            split_part = split_df.iloc[offset:offset + len(chunk)][
                ["row_id", "y_bin", "y_fam", "y_fam_id", "split"]
            ]

            if len(split_part) != len(chunk):
                raise ValueError("Split table ended before source CSV")
            if not np.array_equal(
                row_ids, split_part["row_id"].to_numpy(dtype=np.int64)
            ):
                raise ValueError(f"row_id alignment error at offset {offset}")

            merged = chunk.merge(
                split_part,
                on="row_id",
                how="left",
                validate="one_to_one",
                sort=False,
            )

            if merged["split"].isna().any():
                raise ValueError("Missing split after row_id join")
            if not np.array_equal(
                merged["Label"].to_numpy(dtype=np.int32),
                merged["y_bin"].to_numpy(dtype=np.int32),
            ):
                raise ValueError(f"Label/y_bin mismatch in chunk {chunk_number}")
            if not np.array_equal(
                merged["Attack"].astype(str).to_numpy(),
                merged["y_fam"].astype(str).to_numpy(),
            ):
                raise ValueError(f"Attack/y_fam mismatch in chunk {chunk_number}")

            train = merged["split"].eq("train")
            benign = merged["y_fam"].eq("Benign")
            positions = np.searchsorted(selected_benign_ids, row_ids)
            is_selected_benign = (
                (positions < len(selected_benign_ids))
                & (selected_benign_ids[
                    np.minimum(positions, len(selected_benign_ids) - 1)
                ] == row_ids)
            ) if len(selected_benign_ids) else np.zeros(len(row_ids), dtype=bool)

            keep = (~train) | (train & ~benign) | (
                train & benign & is_selected_benign
            )
            result = merged.loc[keep, output_columns].copy()

            for (split_name, family), count in (
                result.groupby(["split", "y_fam"], observed=True).size().items()
            ):
                counts[(str(split_name), str(family))] += int(count)

            table = pa.Table.from_pandas(result, preserve_index=False)
            if writer is None:
                output_schema = table.schema
                writer = pq.ParquetWriter(
                    temporary_output, output_schema, compression="zstd"
                )
            else:
                table = table.cast(output_schema)
            writer.write_table(table)

            total_written += len(result)
            offset += len(chunk)
            print(
                f"  Bloc {chunk_number}: {len(chunk):,} lus, "
                f"{len(result):,} conservés"
            )

        if writer is None:
            raise RuntimeError("No data was written")
        writer.close()
        writer = None

    except Exception:
        if writer is not None:
            writer.close()
        if temporary_output.exists():
            temporary_output.unlink()
        raise

    if offset != expected_rows:
        temporary_output.unlink(missing_ok=True)
        raise ValueError(f"Source rows mismatch: read {offset}, expected {expected_rows}")

    print("[3/5] Checking output schema and row count...")
    parquet_file = pq.ParquetFile(temporary_output)
    if parquet_file.metadata.num_rows != total_written:
        raise ValueError("Parquet row count mismatch")
    if parquet_file.schema_arrow.names != output_columns:
        raise ValueError("Output column order/schema mismatch")

    expected_train_benign = len(selected_benign_ids)
    expected_train_attacks = int(
        split_df.loc[
            (split_df["split"] == "train") & (split_df["y_bin"] == 1)
        ].shape[0]
    )
    expected_val = int((split_df["split"] == "val").sum())
    expected_test = int((split_df["split"] == "test").sum())

    actual_train_benign = counts[("train", "Benign")]
    actual_train_attacks = sum(
        value for (split_name, family), value in counts.items()
        if split_name == "train" and family != "Benign"
    )
    actual_val = sum(
        value for (split_name, _), value in counts.items() if split_name == "val"
    )
    actual_test = sum(
        value for (split_name, _), value in counts.items() if split_name == "test"
    )

    expected = (
        expected_train_benign,
        expected_train_attacks,
        expected_val,
        expected_test,
    )
    actual = (
        actual_train_benign,
        actual_train_attacks,
        actual_val,
        actual_test,
    )
    if actual != expected:
        raise ValueError(f"Output counts mismatch: actual={actual}, expected={expected}")

    print("[4/5] Writing report, checksum and manifest...")
    report_rows = [
        {"split": split_name, "y_fam": family, "rows": count}
        for (split_name, family), count in sorted(counts.items())
    ]
    pd.DataFrame(report_rows).to_csv(REPORT, index=False)

    temporary_output.replace(OUTPUT)
    manifest = {
        "artifact": "rf_train_balanced_v1",
        "format": "parquet",
        "source_csv": str(SOURCE.relative_to(ROOT)),
        "source_csv_sha256": sha256(SOURCE),
        "split_table": str(SPLIT.relative_to(ROOT)),
        "split_table_sha256": sha256(SPLIT),
        "output_file": OUTPUT.name,
        "output_sha256": sha256(OUTPUT),
        "rows": total_written,
        "columns": output_columns,
        "feature_count": len(features),
        "sampling": {
            "train_benign_fraction": BENIGN_FRACTION,
            "seed": SEED,
            "method": "pandas DataFrame.sample(n=..., random_state=42) on row_id-sorted train Benign rows",
            "train_attacks": "all",
            "validation": "complete, unchanged",
            "test": "complete, unchanged",
        },
        "counts_by_split_and_class": report_rows,
        "validation": {
            "source_rows_read": offset,
            "row_id_continuous_and_aligned": True,
            "Label_equals_y_bin": True,
            "Attack_equals_y_fam": True,
            "validation_and_test_complete": True,
            "all_train_attacks_retained": True,
            "selected_train_benign": expected_train_benign,
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("[5/5] RF dataset successfully generated.")
    print(f"Parquet : {OUTPUT}")
    print(f"Manifest: {MANIFEST}")
    print(f"Report  : {REPORT}")
    print(f"Total   : {total_written:,} rows")


if __name__ == "__main__":
    main()
