#!/bin/bash

set -euo pipefail
export MSYS_NO_PATHCONV=1

r4compose() {
    docker compose -p nids-r4-local \
        -f docker/docker-compose.yml \
        -f work/compose.r4-local.yml "$@"
}

RUN_ID="demo_$(date +%Y%m%d_%H%M%S)_$$"

INPUT="hdfs://master:9000/datasets/demo/sample_50k"
OUTPUT="hdfs://master:9000/results/demo/${RUN_ID}"
LOCAL="/work/results/demo/${RUN_ID}"

mkdir -p work/results/demo

echo "========================================"
echo "       NIDS DISTRIBUTED DETECTION"
echo "========================================"

echo "[1/4] Checking cluster..."

r4compose ps

NODES=$(r4compose exec -T master yarn node -list 2>&1)
echo "$NODES"

if ! echo "$NODES" | grep -Eq "Total Nodes:[[:space:]]*3[[:space:]]*$"; then
    echo "ERROR: Three YARN workers are required"
    exit 1
fi

r4compose exec -T master \
    hdfs dfs -test -e "$INPUT/_SUCCESS"

echo "[2/4] Scoring 50,000 network flows..."

START=$(date +%s)

r4compose exec -T master \
    spark-submit \
    --master yarn \
    --deploy-mode client \
    --num-executors 3 \
    --executor-cores 1 \
    --executor-memory 1024m \
    --conf spark.executor.memoryOverhead=768 \
    --conf spark.dynamicAllocation.enabled=false \
    --conf spark.executorEnv.OMP_NUM_THREADS=1 \
    --conf spark.executorEnv.OPENBLAS_NUM_THREADS=1 \
    --conf spark.executorEnv.MKL_NUM_THREADS=1 \
    --py-files /work/scripts/nids_src.zip \
    /work/scripts/r4_score_r3.py \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --models-dir /work/models/r3_docker/run_v1 \
    --split val \
    --partitions 12

END=$(date +%s)
DURATION=$((END - START))

echo "[3/4] Retrieving detection results..."

r4compose exec -T master \
    hdfs dfs -test -e "$OUTPUT/_SUCCESS"

r4compose exec -T master \
    hdfs dfs -get "$OUTPUT" "$LOCAL"

echo "[4/4] Generating detection report..."

r4compose exec -T master \
    python3 - "$LOCAL" "$DURATION" <<'PY'

import sys
from pathlib import Path
import pandas as pd

path = Path(sys.argv[1])
duration = int(sys.argv[2])

df = pd.read_parquet(path)

assert len(df) == 50000
assert df["row_id"].nunique() == 50000
assert df["Label"].isin([0, 1]).all()

print("\n========================================")
print("          NIDS DETECTION REPORT")
print("========================================")
print("Workers        : 3")
print("Scored flows   :", len(df))
print("Actual attacks :", int((df["Label"] == 1).sum()))
print("Normal flows   :", int((df["Label"] == 0).sum()))
print("Execution time :", duration, "seconds")

all_alerts = []

for model, name in [
    ("if", "Isolation Forest"),
    ("ae", "Autoencoder")
]:

    p = df[f"{model}_prediction"]

    assert p.isin([0, 1]).all()

    tp = int(((df["Label"] == 1) & (p == 1)).sum())
    fp = int(((df["Label"] == 0) & (p == 1)).sum())
    fn = int(((df["Label"] == 1) & (p == 0)).sum())
    tn = int(((df["Label"] == 0) & (p == 0)).sum())

    recall = 100 * tp / (tp + fn) if tp + fn else 0
    fpr = 100 * fp / (fp + tn) if fp + tn else 0

    print("\n---", name, "---")
    print("Detected attacks :", tp)
    print("Missed attacks   :", fn)
    print("False alerts     :", fp)
    print("Total alerts     :", tp + fp)
    print("Detection rate   :", round(recall, 2), "%")
    print("False alarm rate :", round(fpr, 2), "%")

    alerts = df.loc[
        p == 1,
        ["row_id", "Label", "Attack", f"{model}_score"]
    ].copy()

    alerts = alerts.rename(
        columns={f"{model}_score": "score"}
    )

    alerts["model"] = name

    alerts["alert_type"] = alerts["Label"].map({
        1: "TRUE_POSITIVE",
        0: "FALSE_POSITIVE"
    })

    all_alerts.append(alerts)

alerts = pd.concat(all_alerts, ignore_index=True)
alerts = alerts.sort_values(["model", "row_id"])

output = path.parent / f"{path.name}_alerts.csv"

alerts.to_csv(output, index=False, mode="x")

print("\n========== ALERTS SAMPLE ==========")
print(alerts.head(10).to_string(index=False))

print("\n[OK] Alerts generated:", len(alerts))
print("[OK] CSV file:", output)
print("[OK] Demonstration completed successfully")

PY
