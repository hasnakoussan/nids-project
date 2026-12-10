
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

csv_path = Path("work/datasets/NF-UNSW-NB15-v2.csv")
split_path = Path("work/splits/split_labels_v1.parquet")
output = Path("work/datasets/r3_input_indexed.parquet")

with open("work/models/r3_final/run.json") as f:
    original = json.load(f)

with open("work/models/r3_docker/run_v1/run.json") as f:
    run = json.load(f)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

# Verify the exact original inputs
assert sha256(csv_path) == original["inputs"]["csv_sha256"]
assert sha256(split_path) == original["inputs"]["split_sha256"]

features = run["features"]
assert features == original["features"]
assert len(features) == 32

print("[OK] Dataset and split hashes verified")

columns = features + ["Label", "Attack"]

schema = pa.schema(
    [("row_id", pa.int64())]
    + [(name, pa.float32()) for name in features]
    + [("Label", pa.int32()), ("Attack", pa.string())]
)

if output.exists():
    raise FileExistsError(output)

temp = output.with_suffix(".tmp.parquet")
offset = 0

with pq.ParquetWriter(temp, schema, compression="snappy") as writer:

    for chunk in pd.read_csv(
        csv_path,
        usecols=columns,
        chunksize=100000
    ):
        chunk = chunk[columns].copy()

        chunk[features] = chunk[features].astype("float32")

        assert np.isfinite(chunk[features].to_numpy()).all()

        chunk["Label"] = chunk["Label"].astype("int32")

        chunk.insert(
            0,
            "row_id",
            np.arange(offset, offset + len(chunk), dtype="int64")
        )

        table = pa.Table.from_pandas(
            chunk,
            schema=schema,
            preserve_index=False
        )

        writer.write_table(table)

        offset += len(chunk)
        print(f"Processed rows: {offset}", flush=True)

assert offset == 2390275
assert offset == pq.ParquetFile(split_path).metadata.num_rows

temp.rename(output)

print("\n[OK] Parquet generated")
print("Rows:", offset)
print("Columns:", len(schema))
print("Output:", output)
