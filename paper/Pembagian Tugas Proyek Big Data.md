# 4-Person Engineering Task Division & Execution Guide

**Project:** Prediksi Churn Pengguna Layanan Streaming Musik Berbasis Log Aktivitas Menggunakan Gradient-Boosted Trees pada Apache Spark  
**Stack:** Local Docker (HDFS, Apache Spark / PySpark, Spark MLlib, MongoDB)

---

## Core Collaboration Rules (Read First)

1. **No "Documentation-Only" Roles:** UNESA grades **15% on individual understanding during the live demo** (*pemahaman individu*). Every member must own a technical piece of the code and be able to explain how their stage connects to the rest of the pipeline.
2. **Modular Scripts Over Messy Notebooks:** Each person writes clean, modular `.py` scripts (`ingest.py`, `etl_sql.py`, `train_mllib.py`, `benchmark_mongo.py`) so you don't overwrite each other's work in a single giant Jupyter file.
3. **Build on Mini, Benchmark on Full:** Everyone develops and tests their code on `mini_sparkify_event_data.json` (128 MB) first. Once the end-to-end pipeline works, switch the input path to the multi-gigabyte dataset for final experiments.

---

## Role Breakdown & Responsibilities

### Person 1: Infrastructure, HDFS Storage & NoSQL Engineer
**Focus:** *Docker cluster stability, raw data ingestion, HDFS management, and MongoDB integration.*

* **Key Tasks:**
  1. Build and configure `docker-compose.yml` running HDFS (NameNode + DataNode), Apache Spark (Master + Worker), and MongoDB with safe RAM limits.
  2. Download the Sparkify dataset (`mini` and `full`), verify source URL, license, and raw file size.
  3. Create HDFS directories (`/bigdata/sparkify/raw` and `/bigdata/sparkify/processed`), upload raw logs, and capture CLI/Web UI screenshots for the report.
  4. Implement the **MongoDB sink**: write high-risk churn predictions (`prediction == 1`) as structured JSON documents into MongoDB and write a Python read-back verification script.
* **Deliverables:**
  * `docker-compose.yml` & `README.md` setup instructions.
  * `scripts/01_hdfs_ingest.sh` & `scripts/04_mongo_serve.py`.
  * Screenshots of HDFS directory structure, Web UI, and MongoDB query outputs.
* **Handoff to Person 2:** Clean HDFS path (`hdfs://namenode:9000/bigdata/sparkify/raw/sparkify.json`) ready to be read by PySpark.

---

### Person 2: Data Engineer — Spark ETL & Exploratory Analytics
**Focus:** *Data cleaning, label definition, and the mandatory 3+ Spark SQL / DataFrame analyses.*

* **Key Tasks:**
  1. Read raw JSON logs from HDFS using PySpark; inspect `printSchema()`, row counts, and data types.
  2. Handle dirty data: filter out empty/guest `userId` records, remove duplicates, and convert timestamps.
  3. Define the ground-truth **Churn Label** (`churn = 1` if user triggered `Cancellation Confirmation`, else `0`).
  4. Execute and visualize **minimum 3 Spark SQL / DataFrame analyses** (required by Section 6B):
     * *Analysis 1:* Churn rate by subscription level (`free` vs. `paid`) and user demographics/location.
     * *Analysis 2:* Average behavioral metrics (songs played, thumbs down, adverts rolled, HTTP errors) for churned vs. retained users.
     * *Analysis 3:* Activity trends across hours/days leading up to churn events.
* **Deliverables:**
  * `scripts/02_spark_etl_analysis.py` (clean PySpark script with SQL queries).
  * Cleaned event-level Parquet dataset saved to HDFS (`/bigdata/sparkify/processed/clean_events.parquet`).
  * Summary tables and charts for **Bab 5 (Hasil dan Pembahasan)**.
* **Handoff to Person 3:** Cleaned Parquet table on HDFS with verified `userId` and `churn` label columns.

---

### Person 3: Machine Learning & Feature Engineer (Spark MLlib)
**Focus:** *User-level behavioral feature aggregation, MLlib pipeline construction, and GBT modeling.*

* **Key Tasks:**
  1. Aggregate event-level logs into a **user-level feature table** (e.g., `total_songs`, `avg_songs_per_session`, `thumbs_up_ratio`, `thumbs_down_ratio`, `roll_advert_count`, `downgrade_visits`, `days_active`, `level`).
  2. Build a reproducible `pyspark.ml.Pipeline` (`StringIndexer`, `VectorAssembler`, `StandardScaler`).
  3. Perform reproducible `80:20` train/test splitting and address class imbalance (e.g., class weighting or stratified sampling).
  4. Train the primary **Gradient-Boosted Trees (`GBTClassifier`)** model and one baseline comparison model (**`LogisticRegression`** or **`RandomForestClassifier`**), including basic hyperparameter tuning (`maxDepth`, `maxIter`).
* **Deliverables:**
  * `scripts/03_feature_and_train.py`.
  * Saved MLlib pipeline model and test-set prediction DataFrame (exported to Parquet/JSON for Person 1's MongoDB script and Person 4's evaluation).
* **Handoff to Person 1 & Person 4:** Prediction DataFrame containing `userId`, `label`, `prediction`, and `probability`.

---

### Person 4: Benchmarking, Evaluation & Technical Lead
**Focus:** *Mandatory scaling experiments, ML evaluation metrics, GitHub polish, and scientific article integration.*

* **Key Tasks:**
  1. **Model Evaluation:** Compute **AUC-ROC, Precision, Recall, F1-Score, and Confusion Matrix** comparing GBT vs. the baseline model. Write the technical interpretation explaining false negatives vs. false positives.
  2. **Systems & Data Scaling Experiments (Mandatory in Section 8):**
     * Measure end-to-end execution time across **25%, 50%, 75%, and 100%** of the dataset.
     * Benchmark HDFS read/write speed and storage size: **Raw JSON vs. Parquet**.
     * Test Spark partition tuning (`4, 8, 16` partitions) and `.cache()` impact on runtime.
  3. **Integration & Documentation:** Connect scripts 01–04 into a clean execution flow (`run_pipeline.sh`), maintain the GitHub repository, and assemble the **Bahasa Indonesia Scientific Article** using inputs from Persons 1–3.
* **Deliverables:**
  * `scripts/05_evaluate_and_benchmark.py` & `run_pipeline.sh`.
  * Benchmark tables/charts (scaling curves, CSV/JSON vs. Parquet timings, model comparison table).
  * Complete **Draf Artikel Ilmiah** (Bahasa Indonesia) formatted to the chosen journal template.

---

## Execution Timeline (4-Sprint Plan)

| Phase | Person 1 (Infra/DB) | Person 2 (ETL/SQL) | Person 3 (MLlib) | Person 4 (Bench/Lead) |
| :--- | :--- | :--- | :--- | :--- |
| **Sprint 1: Setup & Mini Data** | Spin up Docker (HDFS, Spark, Mongo); ingest `mini_sparkify` to HDFS. | Inspect schema, clean nulls, define `churn` label on `mini` data. | Design feature list & prototype user-level aggregations. | Set up GitHub repo structure & Indonesian article template. |
| **Sprint 2: Core Pipeline** | Build MongoDB write/read script & verify Spark-Mongo connection. | Complete 3 Spark SQL analyses & save clean Parquet to HDFS. | Build MLlib Pipeline (`GBT` + baseline) & export test predictions. | Wire scripts `01`–`04` together end-to-end on `mini` dataset. |
| **Sprint 3: Scale & Benchmark** | Ingest full multi-GB dataset to HDFS; record storage metrics. | Re-run ETL & SQL analyses on full dataset; export final charts. | Tune GBT hyperparameters on full dataset; finalize model. | Run 25%–100% scaling tests, JSON vs. Parquet & ML metrics. |
| **Sprint 4: Article & Demo** | Draft Methods (Infra/HDFS/Mongo) + prep live cluster demo. | Draft Results (Dataset stats & 3 SQL analyses). | Draft Methods/Results (Features & GBT vs. Baseline). | Finalize Abstract, Intro, Benchmarks, Conclusion & Demo dry-run. |

---

## Ready-to-Use Contribution Table (For UNESA Submission Section 7.5)

*Copy and adapt this table into your final submission document (`Pembagian Kontribusi Anggota Kelompok`):*

| No | Nama / NIM | Peran Utama | Kontribusi Teknis & Penulisan | Persentase |
| :--- | :--- | :--- | :--- | :---: |
| 1 | *[Nama Anggota 1]* | Infrastructure, HDFS & NoSQL Engineer | Konfigurasi Docker (HDFS, Spark, MongoDB), manajemen direktori & ingesti data HDFS, implementasi penyimpanan & pembacaan hasil prediksi di MongoDB, penulisan bagian arsitektur sistem. | 25% |
| 2 | *[Nama Anggota 2]* | Data Engineer (Spark ETL & SQL) | Pembersihan data, validasi skema, pelabelan *churn*, eksekusi 3+ analisis eksploratif menggunakan Spark SQL/DataFrame API, konversi format Parquet, penulisan analisis data. | 25% |
| 3 | *[Nama Anggota 3]* | Machine Learning Engineer (Spark MLlib) | Rekayasa fitur perilaku pengguna (*feature engineering*), pembangunan `Pipeline` MLlib, pelatihan & tuning model *Gradient-Boosted Trees* serta model pembanding, interpretasi model. | 25% |
| 4 | *[Nama Anggota 4]* | Benchmarking & Technical Lead | Evaluasi metrik klasifikasi (AUC-ROC, F1-Score), eksperimen skala data (25%–100%) & format penyimpanan, integrasi skrip *end-to-end*, penyusunan akhir draf artikel ilmiah. | 25% |
