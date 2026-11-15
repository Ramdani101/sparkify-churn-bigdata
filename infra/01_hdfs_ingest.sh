#!/bin/bash
set -e

DATA_DIR="./data"
MINI_URL="https://udacity-dsnd.s3.amazonaws.com/sparkify/mini_sparkify_event_data.json"
FULL_URL="https://udacity-dsnd.s3.amazonaws.com/sparkify/sparkify_event_data.json"

MODE=${1:-mini}
mkdir -p "$DATA_DIR"

if [ "$MODE" == "full" ]; then
    TARGET_FILE="$DATA_DIR/sparkify_event_data.json"
    DOWNLOAD_URL="$FULL_URL"
else
    TARGET_FILE="$DATA_DIR/mini_sparkify_event_data.json"
    DOWNLOAD_URL="$MINI_URL"
fi

echo "=== 1. Mengunduh Dataset ($MODE) ==="
if [ ! -f "$TARGET_FILE" ]; then
    curl -L "$DOWNLOAD_URL" -o "$TARGET_FILE"
else
    echo "File sudah tersedia di $TARGET_FILE, melewati proses unduh."
fi

echo "=== 2. Verifikasi Ukuran & Jumlah Baris (Untuk Bab 4 Artikel) ==="
ls -lh "$TARGET_FILE"
wc -l "$TARGET_FILE"

echo "=== 3. Membuat Direktori HDFS ==="
docker exec namenode hdfs dfs -mkdir -p /bigdata/sparkify/raw
docker exec namenode hdfs dfs -mkdir -p /bigdata/sparkify/processed

echo "=== 4. Mengunggah Data Mentah ke HDFS ==="
CONTAINER_FILE="/data/$(basename "$TARGET_FILE")"
docker exec namenode hdfs dfs -put -f "$CONTAINER_FILE" /bigdata/sparkify/raw/sparkify.json

echo "=== 5. Verifikasi Struktur & Laporan HDFS ==="
docker exec namenode hdfs dfs -ls -h /bigdata/sparkify/raw
docker exec namenode hdfs dfsadmin -report | head -n 25

echo "Selesai! Jalur handoff untuk Orang 2: hdfs://namenode:9000/bigdata/sparkify/raw/sparkify.json"