# Prediksi Churn Pengguna Layanan Streaming Musik Berbasis Log Aktivitas Menggunakan Gradient-Boosted Trees pada Apache Spark

Proyek Akhir Mata Kuliah Big Data 2026 — S1 Informatika UNESA

Proyek ini memprediksi pengguna yang akan berhenti berlangganan (*churn*) dari log aktivitas layanan streaming musik fiktif **Sparkify**. Data disimpan di **HDFS**, lalu diolah dan dimodelkan dengan **Apache Spark (Spark SQL + MLlib)**. Pengguna yang diprediksi berisiko churn disimpan ke **MongoDB**. Semua komponen berjalan di satu laptop dengan Docker.

```
Sparkify event log (JSON) ─► HDFS ─► Spark SQL (ETL & analisis) ─► Spark MLlib (GBT vs Logistic Regression) ─► MongoDB
```

---

## 1. Kebutuhan

| Kebutuhan | Keterangan |
|---|---|
| Docker Desktop | *Settings → Resources*: RAM **8–10 GB**, CPU ≥ 4, disk ≥ 40 GB (dataset full) |
| Git | Perintah di README ini ditulis untuk **Git Bash**. Lihat [Catatan Windows](#10-catatan-windows-cmd--powershell) untuk CMD/PowerShell |
| Internet | build image pertama kali & unduh dataset |

---

## 2. Quick Start (dataset mini)

```bash
git clone <url-repo> sparkify-churn-bigdata
cd sparkify-churn-bigdata

# 1. Build image Spark & nyalakan cluster (pertama kali beberapa menit)
docker compose up -d --build
docker compose ps                     # namenode, datanode, mongodb harus "healthy"

# 2. Unduh dataset mini ke ./data lalu upload ke HDFS
bash scripts/01_hdfs_ingest.sh

# 3. ETL: bersihkan data, beri label churn, 3 analisis Spark SQL  (±1 menit)
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/etl/02_spark_etl.py

# 4. Feature engineering + training GBT & Logistic Regression     (±5 menit)
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/ml/03_feature_and_train.py

# 5. Simpan pengguna berisiko churn ke MongoDB, lalu baca kembali
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-scripts/04_mongo_serve.py
```

**Hasil yang muncul:**

| Lokasi | Isi |
|---|---|
| HDFS `/bigdata/sparkify/processed/clean_events.parquet` | data bersih + label churn (hasil langkah 3) |
| HDFS `/bigdata/sparkify/features/`, `models/`, `output/` | fitur per pengguna, model, prediksi data uji (hasil langkah 4) |
| Laptop `data/etl_results/*.csv` | hasil 3 analisis Spark SQL, untuk tabel/grafik artikel |
| Laptop `data/ml_results/ml_summary_obs30_frac1.0.json` | metrik evaluasi, parameter terbaik, feature importance, waktu eksekusi |
| MongoDB `sparkify_db.churn_predictions` | satu dokumen per pengguna yang diprediksi churn |

### Cek bahwa cluster berfungsi

```bash
docker exec spark-master python3 -c "import numpy, pandas, pymongo; print('OK')"   # library Python
docker exec namenode hdfs dfsadmin -report | head -20                             # 1 datanode hidup
docker exec mongodb mongosh --quiet --eval "db.adminCommand('ping')"              # MongoDB hidup
```

---

## 3. Alur Pipeline

```
01 ingest            02 ETL                       03 feature & train                04 serve
JSON ─► HDFS raw/ ─► clean_events.parquet ─────► features/ models/ output/ ─────► MongoDB
                     + 3 CSV analisis SQL         + ml_summary.json
```

### 3.1 Ingest — `scripts/01_hdfs_ingest.sh`
Mengunduh dataset ke `data/`, lalu meng-upload ke `hdfs:///bigdata/sparkify/raw/` dan menampilkan bukti penyimpanan (`ls`, `fsck`, `dfsadmin -report`).

### 3.2 ETL & Analisis Spark SQL — `src/etl/02_spark_etl.py`

| Tahap | Proses |
|---|---|
| Baca | JSON mentah dari HDFS `raw/` |
| Cleaning | buang baris tanpa `userId` (pengguna tamu / belum login) dan baris duplikat |
| Konversi waktu | `ts` & `registration` (milidetik) → `event_time`, `reg_time`, `hour`, `dayofweek` (zona waktu UTC) |
| Label churn | pengguna yang pernah membuka halaman **`Cancellation Confirmation`** → `churn = 1` di semua barisnya, lainnya `churn = 0` |
| Analisis Spark SQL | 3 analisis di bawah, hasilnya disimpan sebagai CSV di `data/etl_results/` |
| Simpan | Parquet (snappy) ke `processed/clean_events.parquet` |

| Analisis | Pertanyaan | File |
|---|---|---|
| 1 | Berapa churn rate per subscription level (free/paid) dan gender? | `analisis_1_level_gender.csv` |
| 2 | Bagaimana rata-rata perilaku pengguna churn vs bertahan (lagu, like/dislike, iklan, error, sesi)? | `analisis_2_perilaku_user.csv` |
| 3 | Bagaimana pola aktivitas memutar lagu per jam? | `analisis_3_aktivitas_per_jam.csv` |

Hasil pada dataset mini: 286.500 → 278.154 baris (8.346 baris tanpa `userId` dibuang, 0 duplikat), 225 pengguna, 52 churn (23,1%). Ukuran Parquet 9,4 MB dari JSON 123 MB.

### 3.3 Feature Engineering & Training — `src/ml/03_feature_and_train.py`

**0. Jendela observasi & prediksi.** Agar semua pengguna diamati pada periode yang sama, data dibagi berdasarkan waktu:

```
|<---- 30 hari pertama: fitur ---->|<---- sisa periode: label ---->|
awal data                       cutoff                        akhir data
```

- Fitur hanya dihitung dari event **sebelum cutoff**.
- Label = 1 jika pengguna membuka `Cancellation Confirmation` **setelah cutoff** (model memprediksi churn di masa depan).
- Pengguna yang sudah churn sebelum cutoff dikeluarkan.

Dataset mini: 182 pengguna, 22 churn (12,1%) dengan jendela 30 hari.

**1. Fitur per pengguna.** Log aktivitas (satu baris per event) dirangkum menjadi satu baris per pengguna:

| Fitur | Arti |
|---|---|
| `tenure_days` | umur akun saat prediksi: cutoff − tanggal registrasi (hari) |
| `recency_days` | hari sejak aktivitas terakhir sebelum cutoff |
| `active_days`, `total_sessions` | jumlah hari aktif dan jumlah sesi |
| `songs_per_session`, `songs_per_day` | intensitas mendengarkan |
| `avg_session_minutes` | rata-rata durasi sesi |
| `thumbs_up_ratio`, `thumbs_down_ratio` | like / dislike per lagu |
| `ads_per_song` | iklan per lagu |
| `playlist_per_song`, `friends_added` | keterikatan dengan aplikasi |
| `downgrade_visits`, `help_error_count` | kunjungan halaman downgrade, bantuan, dan error |
| `level` | kategori free / paid (level terakhir pengguna) |

- Fitur memakai **rasio**, bukan total mentah, karena pengguna churn berhenti lebih awal sehingga totalnya pasti lebih kecil.
- Halaman `Cancel` dan `Cancellation Confirmation` **tidak dipakai** sebagai fitur karena keduanya adalah definisi label (*data leakage*).

**2. Split train/test 80:20** secara *stratified* (porsi churn sama di kedua bagian), `seed = 42`.

**3. Bobot kelas.** Pengguna churn hanya ±23%, jadi diberi bobot lebih besar agar model tidak sekadar menebak "tidak churn".

**4. Preprocessing (Spark ML Pipeline):** `StringIndexer` + `OneHotEncoder` (kategori → angka) → `VectorAssembler` (gabung fitur) → `StandardScaler` (samakan skala).

**5. Model & tuning.** Kedua model dipilih setelannya dengan `CrossValidator` 3-fold berdasarkan AUC-ROC:

| Model | Peran | Grid parameter |
|---|---|---|
| `GBTClassifier` | model utama: banyak decision tree yang dibangun berurutan, tiap pohon memperbaiki kesalahan pohon sebelumnya | `maxDepth` {3, 5} × `maxIter` {20, 50} |
| `LogisticRegression` | baseline pembanding | `regParam` {0, 0,01, 0,1} |

**6. Evaluasi pada data test:**

| Metrik | Arti |
|---|---|
| AUC-ROC | kemampuan mengurutkan pengguna dari paling berisiko ke paling aman (0,5 = acak, 1 = sempurna). **Metrik utama** |
| AUC-PR | seperti AUC-ROC tetapi fokus ke kelas churn; patokan acak = porsi churn (±0,23) |
| Precision churn | dari yang diprediksi churn, berapa yang benar churn |
| Recall churn | dari yang benar churn, berapa yang tertangkap model |
| F1 churn | keseimbangan precision dan recall |
| Accuracy | persentase tebakan benar. Menyesatkan pada data tidak seimbang (menebak "tidak churn" semua sudah ±77%) |
| Confusion matrix | jumlah TP, FP, FN, TN |

**7. Feature importance** (GBT) atau koefisien (LR) untuk melihat fitur yang paling berpengaruh.

**8. Simpan** fitur, model, dan prediksi ke HDFS, serta ringkasan ke `data/ml_results/ml_summary_obs{obs_days}_frac{fraction}.json` (run dengan `--obs-days`/`--fraction` berbeda tidak saling menimpa). Kolom prediksi: `userId, label, prediction, churn_probability, level, total_songs, model`.

Opsi:
```bash
--input <path>       # default: hdfs://namenode:9000/bigdata/sparkify/processed/clean_events.parquet
--fraction 0.25      # eksperimen skala data: pakai 25% pengguna (model & prediksi tidak disimpan)
--obs-days 30        # panjang jendela observasi (hari); 0 = fitur dari seluruh periode, label = pernah churn
```

### 3.4 Serve ke MongoDB — `scripts/04_mongo_serve.py`
Membaca `output/predictions_gbt.parquet`, mengambil pengguna dengan `prediction == 1`, lalu menulisnya ke `sparkify_db.churn_predictions` (isi lama dihapus dulu agar tidak dobel). Setelah itu membaca kembali 5 pengguna dengan peluang churn tertinggi.

### 3.5 Menjalankan dengan dataset full

```bash
bash scripts/01_hdfs_ingest.sh full
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/etl/02_spark_etl.py \
    hdfs://namenode:9000/bigdata/sparkify/raw/sparkify_event_data.json
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/ml/03_feature_and_train.py
docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-scripts/04_mongo_serve.py
```

**Hasil dataset full (30 hari observasi, run penuh):**

| Item | Nilai |
|---|---:|
| Event mentah | 26.259.199 baris |
| Ukuran file JSON | 12.756.856.160 byte (±12,756 GB) |
| Pengguna valid (`userId` tidak kosong) | 22.278 |
| Pengguna churn (`Cancellation Confirmation`) | 5.003 (22,45%) |
| Pengguna pada jendela observasi | 18.365 |
| Pengguna churn pada jendela observasi | 2.156 (11,74%) |

Metrik evaluasi GBT pada data uji: AUC-ROC **0,7415**, AUC-PR **0,2778**, accuracy **69,06%**, precision churn **21,85%**, recall churn **67,92%**, dan F1 churn **33,07%**. Parameter terbaik GBT adalah `maxDepth = 3` dan `maxIter = 50`; lima fitur teratas adalah `thumbs_up_ratio`, `thumbs_down_ratio`, `ads_per_song`, `active_days`, dan `total_sessions`.

Sebagai pembanding, Logistic Regression memperoleh AUC-ROC **0,7348**, AUC-PR **0,2385**, accuracy **69,18%**, precision churn **22,06%**, recall churn **68,67%**, dan F1 churn **33,39%**. GBT dipilih sebagai model utama berdasarkan AUC-ROC dan hasil prediksinya disajikan ke MongoDB.

> Dataset mini dan full menulis hasil ke lokasi yang sama (`processed/`, `features/`, `models/`, `output/`, `data/etl_results/`, `data/ml_results/`). Hasil run terakhir menimpa run sebelumnya, jadi jalankan dataset full paling akhir dan salin `data/` sebelum menjalankan ulang dataset mini.

---

## 4. Struktur Repo

```
├── docker-compose.yml               definisi semua container
├── infra/
│   ├── hadoop.env                   konfigurasi HDFS
│   └── spark/
│       ├── Dockerfile               image Spark + numpy, pandas, pymongo
│       └── spark-defaults.conf      konfigurasi default spark-submit
├── scripts/                         skrip infrastruktur
│   ├── 01_hdfs_ingest.sh            unduh dataset + upload ke HDFS
│   └── 04_mongo_serve.py            prediksi HDFS → MongoDB + read-back
├── src/                             pipeline pengolahan data
│   ├── etl/02_spark_etl.py          cleaning, label churn, 3 analisis Spark SQL
│   └── ml/03_feature_and_train.py   feature engineering, training, evaluasi
├── paper/                           artikel & screenshot
└── data/                            dataset & hasil (tidak di-commit, ada di .gitignore)
    ├── etl_results/                 CSV analisis Spark SQL
    └── ml_results/                  ringkasan metrik model
```

### Layout HDFS

| Path | Isi |
|---|---|
| `/bigdata/sparkify/raw/` | dataset mentah (`mini_sparkify_event_data.json`, `sparkify_event_data.json`) |
| `/bigdata/sparkify/processed/` | data bersih (Parquet) |
| `/bigdata/sparkify/features/` | fitur per pengguna |
| `/bigdata/sparkify/models/` | pipeline model tersimpan |
| `/bigdata/sparkify/output/` | prediksi data uji |

---

## 5. Dataset

| Item | Mini | Full |
|---|---|---|
| Sumber | Udacity Data Scientist Nanodegree — `https://udacity-dsnd.s3.amazonaws.com/sparkify/` | sama |
| Lisensi / ketentuan | Disediakan Udacity untuk keperluan pendidikan; lisensi eksplisit belum ditemukan (perlu dicek) | sama |
| Ukuran file | 122,5 MB (128.477.301 byte) | 12,756 GB (12.756.856.160 byte) |
| Jumlah event (baris) | 286.500 | 26.259.199 |
| Pengguna valid (`userId` tidak kosong) | 225 | 22.278 |
| Pengguna churn (`Cancellation Confirmation`) | 52 (±23%) | 5.003 (22,45%) |
| Format | JSON Lines (1 event per baris) | sama |

Kolom (18): `artist, auth, firstName, gender, itemInSession, lastName, length, level, location, method, page, registration, sessionId, song, status, ts, userAgent, userId`.
`firstName` dan `lastName` adalah data pribadi (simulasi) dan tidak dipakai dalam analisis.

```bash
bash scripts/01_hdfs_ingest.sh          # mini -> hdfs:///bigdata/sparkify/raw/mini_sparkify_event_data.json
bash scripts/01_hdfs_ingest.sh full     # full -> hdfs:///bigdata/sparkify/raw/sparkify_event_data.json
```
Unduhan yang terputus bisa dilanjutkan dengan menjalankan ulang perintah yang sama. Unduh manual tanpa skrip:
```bash
curl -fL https://udacity-dsnd.s3.amazonaws.com/sparkify/mini_sparkify_event_data.json -o data/mini_sparkify_event_data.json
```

---

## 6. Arsitektur Cluster

```
              Laptop (Docker Desktop)                       jaringan: bigdata-net
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │  ┌──────────┐   ┌──────────┐        ┌──────────────┐    ┌──────────────┐      │
 │  │ namenode │◄──│ datanode │◄───────│ spark-master │───►│ spark-worker │      │
 │  │ (HDFS)   │   │ (HDFS)   │  baca/ │  + driver    │    │  executor    │      │
 │  └──────────┘   └──────────┘  tulis └──────┬───────┘    └──────────────┘      │
 │                                            │ event log                        │
 │                                     ┌──────▼────────┐   ┌──────────┐          │
 │                                     │ spark-history │   │ mongodb  │◄─ hasil  │
 │                                     └───────────────┘   └──────────┘  prediksi│
 └───────────────────────────────────────────────────────────────────────────────┘
   Folder repo yang di-mount:  ./data  ./src  ./scripts
```

| Service | Image | Fungsi | Batas RAM |
|---|---|---|---|
| **namenode** | `bde2020/hadoop-namenode` (Hadoop 3.2.1) | "Daftar isi" HDFS: mencatat file dan lokasi bloknya, tidak menyimpan isi data | 1 GB |
| **datanode** | `bde2020/hadoop-datanode` | Tempat isi file HDFS disimpan. 1 datanode, replikasi 1 (mode *pseudo-distributed*) | 1 GB |
| **spark-master** | `sparkify-spark:3.5.1` (dari `infra/spark/Dockerfile`) | Membagi kerja ke worker. `spark-submit` dijalankan di sini, jadi **driver** juga di sini | 3 GB |
| **spark-worker** | `sparkify-spark:3.5.1` | Menjalankan **executor** yang mengolah data (2 core, 3 GB) | 4 GB |
| **spark-history** | `sparkify-spark:3.5.1` | Riwayat job yang sudah selesai (durasi stage, jumlah task) untuk benchmark | 512 MB |
| **mongodb** | `mongo:7.0` | Menyimpan hasil prediksi churn | 1 GB |

### Alamat Web UI

| UI | Alamat |
|---|---|
| HDFS NameNode | http://localhost:9870 |
| HDFS DataNode | http://localhost:9864 |
| Spark Master | http://localhost:8080 |
| Spark Worker | http://localhost:8081 |
| Spark Job (hanya saat job berjalan) | http://localhost:4040 |
| Spark History (job selesai) | http://localhost:18080 |
| MongoDB (pakai MongoDB Compass) | `mongodb://localhost:27017` |

### Folder yang di-mount ke container

| Di laptop | Di container | Kegunaan |
|---|---|---|
| `./data` | `/data` | dataset mentah → `hdfs dfs -put /data/...`; hasil `data/etl_results/`, `data/ml_results/` |
| `./src` | `/opt/spark-apps` | `src/etl/02_spark_etl.py`, `src/ml/03_feature_and_train.py` |
| `./scripts` | `/opt/spark-scripts` | `scripts/04_mongo_serve.py` |

Perubahan file di laptop langsung terlihat di container tanpa build ulang.

### Volume (data tetap ada walau container dimatikan)

`hdfs_namenode` (metadata HDFS), `hdfs_datanode` (isi file HDFS), `mongo_data` (database MongoDB), `spark_events` (riwayat job).

---

## 7. Konfigurasi

### `infra/hadoop.env`
Dibaca image bde2020 lalu diubah menjadi `core-site.xml` / `hdfs-site.xml`.

| Variabel | Arti |
|---|---|
| `CORE_CONF_fs_defaultFS=hdfs://namenode:9000` | alamat HDFS |
| `HDFS_CONF_dfs_permissions_enabled=false` | tanpa cek izin user, agar Spark bisa menulis |
| `HDFS_CONF_dfs_webhdfs_enabled=true` | Web UI bisa menjelajah file |
| `HDFS_CONF_dfs_replication=1` | target salinan per blok = 1 karena datanode hanya 1. Default 3 membuat semua blok *under-replicated* |

### `infra/spark/Dockerfile`
Image `apache/spark:3.5.1-python3` (Python 3.8) ditambah `numpy` (wajib untuk MLlib), `pandas` (`toPandas()`, `pyspark.ml.functions`), dan `pymongo` (akses MongoDB).

### `infra/spark/spark-defaults.conf`
Berlaku otomatis untuk setiap `spark-submit`.

| Setting | Arti |
|---|---|
| `spark.master spark://spark-master:7077` | job dikirim ke cluster |
| `spark.driver.memory 2g` / `spark.executor.memory 2g` | heap Java driver (di spark-master) dan executor (di spark-worker) |
| `spark.hadoop.fs.defaultFS` | path `/bigdata/...` otomatis dianggap path HDFS |
| `spark.eventLog.*` | riwayat job untuk History Server |
| `spark.jars.ivy /tmp/.ivy2` | supaya `--packages` tidak error di image apache/spark |
| `spark.sql.shuffle.partitions 8` | default 200 terlalu banyak untuk 2 core |

Batas container (3 GB / 4 GB) lebih besar dari 2g karena masih ada *overhead* Spark (±10%, min. 384 MB) dan proses Python terpisah.

Override untuk satu job saja:
```bash
docker exec spark-master /opt/spark/bin/spark-submit \
  --driver-memory 3g --executor-memory 3g --conf spark.sql.shuffle.partitions=16 \
  /opt/spark-apps/ml/03_feature_and_train.py
```

---

## 8. Perintah Sehari-hari

```bash
docker compose stop                    # matikan sementara (data tetap ada)
docker compose start                   # nyalakan lagi
docker compose logs -f spark-worker    # lihat log satu service
docker compose down                    # hapus container, VOLUME TETAP ADA
docker compose down -v                 # hapus container + SEMUA DATA HDFS & MONGO
```

Melihat isi HDFS dan MongoDB:
```bash
docker exec namenode hdfs dfs -ls -R /bigdata/sparkify
docker exec mongodb mongosh sparkify_db --quiet --eval \
  "db.churn_predictions.find({}, {_id:0}).sort({churn_probability:-1}).limit(5)"
```

---

## 9. Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| Container hilang / `Exit Code 137` | Kehabisan RAM. Naikkan RAM Docker Desktop, atau turunkan `mem_limit` spark-worker ke `3g` dan `SPARK_WORKER_MEMORY` ke `2G` |
| `ModuleNotFoundError: numpy` | Image belum di-build ulang: `docker compose up -d --build` |
| `ModuleNotFoundError: pyspark` saat `python3 skrip.py` | Skrip PySpark harus dijalankan dengan `spark-submit`, bukan `python3` |
| Datanode tidak muncul di `dfsadmin -report` (*clusterID mismatch*) | Volume namenode dibuat ulang tetapi volume datanode lama masih ada: `docker compose down -v` lalu `up` lagi |
| Web UI HDFS menunjukkan *under-replicated blocks* | File di-upload sebelum replikasi 1 aktif: `docker exec namenode hdfs dfs -setrep -w 1 /bigdata` |
| `Path does not exist: hdfs://...` | Langkah sebelumnya di pipeline belum dijalankan. Cek dengan `hdfs dfs -ls -R /bigdata/sparkify` |
| `curl: (22) ... 416` saat ingest | File di `data/` rusak dari unduhan sebelumnya. Hapus file itu lalu jalankan ulang |
| Port sudah dipakai (`port is already allocated`) | Ubah sisi kiri mapping port, mis. `"18081:8081"` |
| Job sangat lambat / banyak *spill* | Normal untuk dataset full di laptop. Pakai Parquet, hindari `.toPandas()`/`.collect()` pada data besar |

---

## 10. Catatan Windows (CMD / PowerShell)

- File `.sh` butuh bash. Jalankan di **Git Bash**, atau dari PowerShell dengan path lengkap:
  `& "C:\Program Files\Git\bin\bash.exe" scripts/01_hdfs_ingest.sh`
  (perintah `bash` biasa di PowerShell memanggil WSL, bukan Git Bash).
- Semua perintah `docker ...` sama di CMD, PowerShell, dan Git Bash. Bedanya hanya penyambung baris: `\` di bash, `^` di CMD, `` ` `` di PowerShell, atau tulis dalam satu baris.
- Di Git Bash, `docker exec` dengan path `/data/...` bisa diubah menjadi path Windows. Jika perintah manual gagal dengan path `C:/Program Files/Git/...`, jalankan `export MSYS_NO_PATHCONV=1` terlebih dahulu (skrip `01_hdfs_ingest.sh` sudah melakukannya).
