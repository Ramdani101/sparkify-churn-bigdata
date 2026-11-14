# Prediksi Churn Pengguna Layanan Streaming Musik Berbasis Log Aktivitas Menggunakan Gradient-Boosted Trees pada Apache Spark

Proyek Akhir Mata Kuliah Big Data 2026 — S1 Informatika UNESA

## Arsitektur Sistem
`Sparkify Event Logs (JSON)` $\rightarrow$ `HDFS` $\rightarrow$ `Apache Spark (ETL & Spark SQL)` $\rightarrow$ `Spark MLlib (GBT)` $\rightarrow$ `MongoDB`

## Pembagian Folder & Branch
* `infra/` & `docker-compose.yml` — **Orang 1** (Branch: `feat/infra`)
* `src/etl/` — **Orang 2** (Branch: `feat/etl`)
* `src/ml/` — **Orang 3** (Branch: `feat/ml`)
* `paper/` — **Orang 4** (Branch: `docs/paper`)

## 1. Download Dataset (Jangan di-commit ke Git)
Unduh dataset mini (128 MB) ke folder `data/`:
```bash
curl -L [https://udacity-dsnd.s3.amazonaws.com/sparkify/mini_sparkify_event_data.json](https://udacity-dsnd.s3.amazonaws.com/sparkify/mini_sparkify_event_data.json) -o data/mini_sparkify_event_data.json
