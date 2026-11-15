#!/bin/bash
# Unduh dataset Sparkify ke ./data lalu upload ke HDFS. Jalankan dari root repo:
#   bash scripts/01_hdfs_ingest.sh          # dataset mini (±123 MB)
#   bash scripts/01_hdfs_ingest.sh full     # dataset full (±12 GB)
set -e
export MSYS_NO_PATHCONV=1   # Git Bash Windows: jangan ubah /data/... menjadi C:/Program Files/Git/data/...

DATA_DIR="./data"
BASE_URL="https://udacity-dsnd.s3.amazonaws.com/sparkify"
MODE=${1:-mini}

if [ "$MODE" == "full" ]; then
    FILE="sparkify_event_data.json"
else
    FILE="mini_sparkify_event_data.json"
fi
TARGET_FILE="$DATA_DIR/$FILE"
mkdir -p "$DATA_DIR"

echo "=== 1. Mengunduh Dataset ($MODE) ==="
# -f: gagal jika server membalas error (bukan menyimpan halaman error sebagai .json)
# -C -: lanjutkan unduhan yang terputus. Hapus file jika unduhan sebelumnya rusak.
curl -fL -C - "$BASE_URL/$FILE" -o "$TARGET_FILE"

echo "=== 2. Verifikasi Ukuran & Jumlah Baris (Untuk Bab 4 Artikel) ==="
ls -lh "$TARGET_FILE"
wc -l "$TARGET_FILE"

echo "=== 3. Membuat Direktori HDFS ==="
docker exec namenode hdfs dfs -mkdir -p /bigdata/sparkify/raw /bigdata/sparkify/processed

echo "=== 4. Mengunggah Data Mentah ke HDFS ==="
docker exec namenode hdfs dfs -put -f "/data/$FILE" "/bigdata/sparkify/raw/$FILE"

echo "=== 5. Verifikasi Struktur & Laporan HDFS ==="
docker exec namenode hdfs dfs -ls -h /bigdata/sparkify/raw
docker exec namenode hdfs fsck /bigdata/sparkify/raw -files -blocks | tail -n 12
docker exec namenode hdfs dfsadmin -report | head -n 25

echo "Selesai! Jalur handoff untuk Orang 2: hdfs://namenode:9000/bigdata/sparkify/raw/$FILE"
