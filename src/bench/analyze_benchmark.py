
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict

from pyspark.sql import SparkSession

BASE = Path("/work/bench/results")
SOURCE = BASE / "benchmark_r3.csv"
OUTPUT = BASE / "benchmark_r3_summary.csv"

PERCENTAGES = [10, 25, 50, 100]
WORKERS = [1, 2, 3]

if OUTPUT.exists():
    raise FileExistsError(OUTPUT)

# Load benchmark measurements
groups = defaultdict(dict)

with open(SOURCE, newline="") as f:
    for row in csv.DictReader(f):

        workers = int(row["workers"])
        percent = int(row["percent"])
        repetition = int(row["repetition"])

        # Exclude warm-up and failed runs
        if repetition == 0 or row["status"] != "SUCCESS":
            continue

        duration = float(row["duration_seconds"])

        key = (workers, percent)

        if repetition in groups[key]:
            raise ValueError(f"Duplicate run: {key}, {repetition}")

        if duration <= 0:
            raise ValueError("Invalid duration")

        groups[key][repetition] = duration

# Validate all 36 measurements
for percent in PERCENTAGES:
    for workers in WORKERS:
        assert set(groups[(workers, percent)]) == {1, 2, 3}, (
            f"Missing measurements: {workers} workers, {percent}%"
        )

print("[OK] All 36 measurements available")

# Retrieve actual dataset sizes from HDFS
spark = (
    SparkSession.builder
    .appName("NIDS-R4-Benchmark-Analysis")
    .getOrCreate()
)

counts = {}

try:
    for percent in PERCENTAGES:
        path = (
            "hdfs://master:9000/datasets/bench/"
            f"pct_{percent}"
        )

        counts[percent] = spark.read.parquet(path).count()

        print(f"Dataset {percent}%: {counts[percent]} rows")

finally:
    spark.stop()

assert counts[100] == 2390275

# Calculate median durations
times = {
    key: median(runs.values())
    for key, runs in groups.items()
}

results = []

for percent in PERCENTAGES:

    t1 = times[(1, percent)]

    # Estimate Amdahl's parallel fraction
    x = [1 - 1 / n for n in [2, 3]]
    y = [
        1 - times[(n, percent)] / t1
        for n in [2, 3]
    ]

    p_raw = sum(a * b for a, b in zip(x, y)) / sum(
        a * a for a in x
    )

    p = max(0, min(1, p_raw))

    for workers in WORKERS:

        duration = times[(workers, percent)]
        speedup = t1 / duration
        efficiency = speedup / workers * 100
        throughput = counts[percent] / duration

        amdahl = 1 / ((1 - p) + p / workers)

        results.append({
            "workers": workers,
            "percent": percent,
            "rows": counts[percent],
            "median_seconds": round(duration, 3),
            "speedup": round(speedup, 4),
            "efficiency_percent": round(efficiency, 2),
            "throughput_rows_sec": round(throughput, 2),
            "parallel_fraction_raw": round(p_raw, 4),
            "parallel_fraction": round(p, 4),
            "amdahl_speedup": round(amdahl, 4)
        })

# Export results
with open(OUTPUT, "x", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

print("\n=== BENCHMARK SUMMARY ===")

for row in results:
    print(
        f"Workers={row['workers']} | "
        f"Data={row['percent']}% | "
        f"Time={row['median_seconds']}s | "
        f"Speedup={row['speedup']} | "
        f"Efficiency={row['efficiency_percent']}% | "
        f"Throughput={row['throughput_rows_sec']} rows/s"
    )

print("\n[OK] Benchmark analysis completed")
print("[OK] Output:", OUTPUT)
