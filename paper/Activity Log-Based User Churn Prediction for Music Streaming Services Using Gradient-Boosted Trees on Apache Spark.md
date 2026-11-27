# Project Execution Blueprint: Music Streaming Churn Prediction
**Proposed Title (Bahasa Indonesia):**  
*Prediksi Churn Pengguna Layanan Streaming Musik Berbasis Log Aktivitas Menggunakan Gradient-Boosted Trees pada Ekosistem Hadoop-Spark*

---

## 1. What This Project Really Does & Why It Is Worth More Than Other Topics

### What the System Actually Does
In a real-world subscription business (like Spotify, Joox, or KKBox), users rarely wake up and cancel out of nowhere—their behavior changes days or weeks beforehand. They skip more songs, log in less frequently, encounter more errors/ads, or visit the "Downgrade/Cancel" page.

Instead of feeding a clean, pre-made spreadsheet into a basic classifier, your system acts as an **end-to-end behavioral data pipeline**:
1. **Ingests raw event logs** (millions of timestamped user actions: `NextSong`, `ThumbsDown`, `RollAdvert`, `Downgrade`, `CancellationConfirmation`).
2. **Aggregates user-level behavioral profiles** using distributed Spark SQL/DataFrame operations (calculating session durations, skip ratios, rolling activity trends, and subscription tenure).
3. **Trains a Gradient-Boosted Trees (GBT) model** in Spark MLlib to calculate the churn probability for every active user.
4. **Serves actionable predictions** into MongoDB so a downstream marketing or retention service could automatically trigger a discount offer for high-risk users.

### Why This Beats "High School / Beginner" Projects
| Dimension | Typical Beginner Project (e.g., House Prices, Telco CSV) | Your Project (Topik 10: Streaming Event Logs) |
| :--- | :--- | :--- |
| **Data Structure** | Flat, pre-aggregated CSV (<10,000 rows). Already has clean columns ready for `.fit()`. | Multi-gigabyte semi-structured JSON event logs (`mini` 128 MB $\rightarrow$ `full` 12 GB). Requires true distributed ETL. |
| **Feature Engineering** | Almost none—just `VectorAssembler` on existing numeric columns. | True Data Engineering: window functions, sessionization, behavioral ratios, and label definition from cancellation events. |
| **Justification for Spark** | Fake. Pandas on a laptop processes 7,000 rows in 0.05 seconds. | Genuine. Aggregating millions of raw interaction logs and testing Parquet vs. CSV partitioning shows real distributed performance gains. |
| **Evaluation Rigor** | Relies on naive Accuracy on balanced toy datasets. | Handles real-world **class imbalance** using **AUC-ROC, Precision, Recall, and F1-Score**, proving business awareness (false negatives lose paying customers). |
| **MongoDB Integration** | Dumps a single dummy row just to check the box. | Stores structured **User Risk Profiles** (User ID, Churn Probability, Key Behavioral Trigger) ready for application queries. |

---

## 2. End-to-End System Architecture

```text
[Udacity S3 / Kaggle] 
       │  (Raw JSON / CSV Event Logs)
       ▼
[Hadoop Distributed File System (HDFS)]  ──► Raw Zone (/data/raw) & Curated Parquet (/data/processed)
       │
       ▼
[Apache Spark (PySpark)]
   ├── 1. Schema Validation, Deduplication & Null Handling
   ├── 2. Exploratory Data Analysis (Min. 3 Spark SQL / DataFrame Analyses)
   └── 3. Behavioral Feature Engineering (User-Level Aggregation)
       │
       ▼
[Spark MLlib]
   ├── VectorAssembler + StandardScaler / StringIndexer
   ├── Train/Test Split (e.g., 80:20) & Class Imbalance Handling
   └── Gradient-Boosted Trees (GBTClassifier) vs. Baseline (Logistic Regression / Random Forest)
       │
       ├──► [Evaluation & Scaling Benchmarks] (AUC-ROC, F1, 25%-100% Data Execution Time)
       └──► [MongoDB (NoSQL Sink)] ──► Write High-Risk User Predictions & Read Back Verification
```

---

## 3. Step-by-Step Execution Workflow (Aligned with UNESA Grading Rubric)

### Phase 1: Environment & Data Acquisition (Weight: Dataset 10%)
* **Goal:** Set up your local Docker containers (HDFS NameNode/DataNode, Spark Master/Worker, MongoDB) and acquire the dataset with proper documentation.
* **Action Items:**
  1. Download the **Mini Sparkify dataset (~128 MB)** first to build and debug your code rapidly:
     ```bash
     wget https://udacity-dsnd.s3.amazonaws.com/sparkify/mini_sparkify_event_data.json
     ```
  2. Once the pipeline runs cleanly end-to-end, download the **Full Sparkify dataset (~12 GB)** (or a sampled multi-GB subset depending on your laptop RAM) for your scaling experiments:
     ```bash
     wget https://udacity-dsnd.s3.amazonaws.com/sparkify/sparkify_event_data.json
     ```
  3. Record the exact source URL, license/terms of use, total row count, and column schema for **Bab 4 (Metode Penelitian)** of your article.

### Phase 2: HDFS Storage & Spark ETL (Weight: HDFS & Spark 20%)
* **Goal:** Prove distributed storage ingestion, data cleaning, and exploratory analytics.
* **Action Items:**
  1. Create HDFS directories (`hdfs dfs -mkdir -p /bigdata/sparkify/raw`) and upload the raw JSON file (`hdfs dfs -put ...`). **Take screenshots** of `hdfs dfs -ls` and the HDFS Web UI for your report.
  2. Read the data from HDFS in PySpark, inspect `printSchema()`, count total records, and filter out invalid/guest records (e.g., empty `userId`).
  3. **Define the Churn Label:** Flag users who triggered a `Cancellation Confirmation` event (`churn = 1`, else `0`).
  4. **Run Minimum 3 Spark SQL / DataFrame Analyses** (required by Section 6B of the guide):
     * *Analysis 1:* Churn rate comparison across subscription tiers (`free` vs. `paid`) and user gender/location.
     * *Analysis 2:* Behavioral comparison (average songs played, thumbs down, adverts rolled, and errors encountered) between churned vs. active users.
     * *Analysis 3:* Temporal usage patterns (peak activity hours/days before cancellation events occur).
  5. Save the cleaned, user-aggregated feature table back to HDFS in **Parquet format** (`/bigdata/sparkify/processed`) so you can compare CSV/JSON vs. Parquet read speeds later.

### Phase 3: Feature Engineering & Spark MLlib Modeling (Weight: MLlib 20%)
* **Goal:** Transform user-level metrics into ML vectors and train your classifier.
* **Action Items:**
  1. Engineer 8–12 strong behavioral features per `userId` (e.g., `total_songs`, `avg_songs_per_session`, `thumbs_up_ratio`, `thumbs_down_ratio`, `ad_roll_count`, `downgrade_visits`, `days_since_registration`, `subscription_level`).
  2. Build a `pyspark.ml.Pipeline` containing `StringIndexer` (for categorical columns like `level`), `VectorAssembler`, and `StandardScaler`.
  3. Split the dataset into training and testing sets (`80:20` with a fixed random seed for reproducibility).
  4. Train **GBTClassifier** (`Gradient-Boosted Trees`) as your primary model, and train **LogisticRegression** or **RandomForestClassifier** as a baseline comparison model.

### Phase 4: Experiments & Systems Benchmarking (Weight: Experiments & Analysis 20%)
* **Goal:** Satisfy the mandatory *"Eksperimen Skala Data"* in Section 8 of the guide.
* **Action Items:**
  1. **Model Performance Evaluation:** Evaluate both models on the test set using **AUC-ROC, Precision, Recall, and F1-Score** (plus Confusion Matrix). Explain *why* Recall/F1 matters more than raw Accuracy on imbalanced churn data.
  2. **Data Scaling Experiment:** Measure preprocessing + training execution time across **25%, 50%, 75%, and 100%** of your dataset.
  3. **Spark Configuration / Storage Benchmark:** Compare read/execution times between **raw JSON/CSV vs. Parquet** on HDFS, or test different Spark partition counts (`4, 8, 16`) and `.cache()` usage.

### Phase 5: MongoDB NoSQL Integration (Bonus / Architecture Showcase)
* **Goal:** Fulfill Section 6D by storing actionable predictions in MongoDB and reading them back.
* **Action Items:**
  1. Filter test users predicted as high churn risk (`prediction == 1` or high probability).
  2. Write structured JSON documents into a MongoDB collection (`sparkify_db.churn_predictions`):
     ```json
     {
       "userId": "100024",
       "subscription_level": "paid",
       "churn_prediction": 1,
       "churn_probability": 0.87,
       "total_songs": 342,
       "model": "GBTClassifier",
       "pipeline_source": "Spark MLlib"
     }
     ```
  3. Execute a read query in Python (`pymongo`) or Spark to verify the stored predictions and screenshot the output for your article.

### Phase 6: Scientific Article & Live Demo Prep (Weight: Article 15% + Demo 15%)
* **Goal:** Package your engineering work into the required Indonesian journal template and prepare every team member.
* **Action Items:**
  1. Write the draft article completely in **Bahasa Indonesia** following the 7-part structure in Section 8 (*Judul, Abstrak, Pendahuluan, Metode Penelitian, Hasil dan Pembahasan, Kesimpulan, Daftar Pustaka*).
  2. Include clear tables and charts for your 3 Spark analyses, GBT vs. Baseline metrics, and your 25%–100% scaling benchmark.
  3. Divide responsibilities clearly among group members (e.g., Infrastructure/HDFS, Spark ETL/SQL, MLlib Modeling/Benchmarking, MongoDB/Article) so everyone can answer technical questions during the live demo.

---

## 4. Quick Local Docker Survival Checklist
* **Allocate Enough RAM:** Give Docker Desktop at least **8 GB – 10 GB of RAM** in settings before spinning up HDFS + Spark + MongoDB together.
* **Set Spark Memory Explicitly:** Always launch your PySpark scripts with explicit driver/executor memory limits (e.g., `--driver-memory 2g --executor-memory 2g`) so Spark spills to disk cleanly instead of triggering Docker's Out-Of-Memory killer (`Exit Code 137`).
* **Build Small, Scale Last:** Never debug your code on the 12 GB dataset. Get 100% of your pipeline—including MongoDB writes—working on the 128 MB `mini_sparkify_event_data.json` first.