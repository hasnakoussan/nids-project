
#!/bin/bash

set -euo pipefail

export MSYS_NO_PATHCONV=1

WORKERS="${1:?Usage: benchmark_r3.sh workers percent repetition}"
PERCENT="${2:?Missing dataset percentage}"
RUN="${3:?Missing repetition number}"

case "$WORKERS" in
    1|2|3) ;;
    *) echo "Invalid worker count"; exit 1 ;;
esac

case "$PERCENT" in
    10|25|50|100) ;;
    *) echo "Invalid percentage"; exit 1 ;;
esac

case "$RUN" in
    0|1|2|3) ;;
    *) echo "Invalid repetition"; exit 1 ;;
esac

r4compose() {
    docker compose -p nids-r4-local \
        -f docker/docker-compose.yml \
        -f work/compose.r4-local.yml "$@"
}

mkdir -p work/bench/logs
mkdir -p work/bench/results

CSV="work/bench/results/benchmark_r3.csv"

ID="w${WORKERS}_p${PERCENT}_r${RUN}"

LOG="work/bench/logs/${ID}.log"

INPUT="hdfs://master:9000/datasets/bench/pct_${PERCENT}"

OUTPUT="hdfs://master:9000/results/bench/${ID}"

if [ -e "$LOG" ]; then
    echo "Run already exists: $ID"
    exit 1
fi

if [ ! -f "$CSV" ]; then
    echo "workers,percent,repetition,duration_seconds,application_id,status" > "$CSV"
fi

echo "=================================="
echo "Workers    : $WORKERS"
echo "Dataset    : $PERCENT %"
echo "Repetition : $RUN"
echo "=================================="

# Verify available YARN workers
NODES=$(r4compose exec -T master yarn node -list 2>&1)

echo "$NODES"

if ! echo "$NODES" | grep -Eq "Total Nodes:[[:space:]]*${WORKERS}[[:space:]]*$"; then
    echo "Incorrect number of active YARN workers"
    exit 1
fi

# Verify benchmark input
r4compose exec -T master \
    hdfs dfs -test -e "$INPUT/_SUCCESS"

START=$(date +%s)

STATUS="SUCCESS"

r4compose exec -T master \
    spark-submit \
    --master yarn \
    --deploy-mode client \
    --name "NIDS-Benchmark-${ID}" \
    --num-executors "$WORKERS" \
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
    --split all \
    --partitions 12 \
    2>&1 | tee "$LOG" || STATUS="FAILED"

END=$(date +%s)

DURATION=$((END - START))

APP_ID=$(grep -oE 'application_[0-9]+_[0-9]+' "$LOG" | tail -1 || true)

if [ "$STATUS" = "SUCCESS" ]; then
    r4compose exec -T master \
        hdfs dfs -test -e "$OUTPUT/_SUCCESS" \
        || STATUS="FAILED"
fi

echo "$WORKERS,$PERCENT,$RUN,$DURATION,$APP_ID,$STATUS" >> "$CSV"

echo "=================================="
echo "Duration       : $DURATION seconds"
echo "Application ID : $APP_ID"
echo "Status         : $STATUS"
echo "Results        : $CSV"
echo "=================================="

[ "$STATUS" = "SUCCESS" ]
