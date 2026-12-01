#!/usr/bin/env bash
set -euo pipefail

# Prevent Git Bash on Windows from converting /opt/... and hdfs://... paths
export MSYS_NO_PATHCONV=1

MODE="${1:-mini}"
SPARK_SUBMIT="docker exec spark-master /opt/spark/bin/spark-submit"

if [[ "$MODE" != "mini" && "$MODE" != "full" ]]; then
  echo "Usage: ./run_pipeline.sh [mini|full]"
  exit 1
fi

echo "=== [0/5] Starting Docker Cluster ==="
docker compose up -d
sleep 10

echo "=== [1/5] HDFS Ingestion ($MODE) ==="
bash scripts/01_hdfs_ingest.sh "$MODE"

echo "=== [2/5] Spark ETL & Spark SQL Analysis ==="
if [[ "$MODE" == "full" ]]; then
  $SPARK_SUBMIT --conf spark.sql.shuffle.partitions=16 \
    /opt/spark-apps/etl/02_spark_etl.py \
    hdfs://namenode:9000/bigdata/sparkify/raw/sparkify_event_data.json
else
  $SPARK_SUBMIT /opt/spark-apps/etl/02_spark_etl.py
fi

echo "=== [3/5] Feature Engineering & MLlib Training (100%) ==="
$SPARK_SUBMIT /opt/spark-apps/ml/03_feature_and_train.py --fraction 1.0

echo "=== [4/5] Serving Predictions to MongoDB ==="
$SPARK_SUBMIT /opt/spark-scripts/04_mongo_serve.py

if [[ "$MODE" == "full" ]]; then
  echo "=== [4b/5] Running Data Scaling Benchmarks (25%, 50%, 75%) ==="
  for FRAC in 0.25 0.50 0.75; do
    $SPARK_SUBMIT /opt/spark-apps/ml/03_feature_and_train.py --fraction "$FRAC"
  done
fi

echo "=== [5/5] Evaluating Benchmarks & Generating Charts ==="
docker exec spark-master python3 /opt/spark-scripts/05_evaluate_and_benchmark.py

mkdir -p paper/results_backup/etl_results paper/results_backup/ml_results paper/figures
cp -f data/etl_results/* paper/results_backup/etl_results/
cp -f data/ml_results/* paper/results_backup/ml_results/
if [[ -d "data/figures" ]]; then
  cp -f data/figures/*.png paper/figures/
fi

echo "=== Pipeline ($MODE) Completed Successfully ==="
