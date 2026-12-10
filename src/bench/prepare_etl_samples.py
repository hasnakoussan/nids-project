
import csv
from pathlib import Path
from contextlib import ExitStack

from pyspark.sql import SparkSession

SOURCE = Path(
    "/work/datasets/NF-UNSW-NB15-v2.csv"
)

OUTPUT = Path("/work/bench/etl/input")

OUTPUT.mkdir(parents=True, exist_ok=True)

TOTAL = 2390275
PERCENTAGES = [10, 25, 50]

spark = (
    SparkSession.builder
    .appName("NIDS-R4-ETL-Samples")
    .getOrCreate()
)

masks = {}
expected = {}

try:

    # Retrieve the same row IDs as the scoring benchmark
    for percent in PERCENTAGES:

        path = (
            "hdfs://master:9000/datasets/bench/"
            f"pct_{percent}"
        )

        ids = spark.read.parquet(path).select("row_id")

        mask = bytearray(TOTAL)
        count = 0

        for row in ids.toLocalIterator():

            idx = int(row.row_id)

            assert 0 <= idx < TOTAL
            assert mask[idx] == 0

            mask[idx] = 1
            count += 1

        masks[percent] = mask
        expected[percent] = count

        print(f"Dataset {percent}%: {count} selected IDs")

finally:
    spark.stop()

# Verify nested sampling
for idx in range(TOTAL):
    assert masks[10][idx] <= masks[25][idx]
    assert masks[25][idx] <= masks[50][idx]

counts = {p: 0 for p in PERCENTAGES}
total = 0

# Generate raw CSV samples
with ExitStack() as stack:

    source = stack.enter_context(
        open(SOURCE, newline="", encoding="utf-8")
    )

    reader = csv.reader(source)
    header = next(reader)

    writers = {}

    for percent in PERCENTAGES:

        path = OUTPUT / f"raw_{percent}.csv"

        target = stack.enter_context(
            open(path, "x", newline="", encoding="utf-8")
        )

        writers[percent] = csv.writer(target)
        writers[percent].writerow(header)

    for idx, row in enumerate(reader):

        assert idx < TOTAL
        assert len(row) == len(header)

        for percent in PERCENTAGES:

            if masks[percent][idx]:
                writers[percent].writerow(row)
                counts[percent] += 1

        total += 1

        if total % 500000 == 0:
            print(f"Processed: {total}", flush=True)

assert total == TOTAL

for percent in PERCENTAGES:

    assert counts[percent] == expected[percent]

    print(f"[OK] Raw dataset {percent}%")
    print("Rows:", counts[percent])

print("[OK] Original columns:", len(header))
print("[OK] All raw samples generated")
