import sys
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

def main():
    # 1. Inisialisasi SparkSession
    spark = SparkSession.builder \
        .appName("Sparkify_02_ETL_and_SQL_Analysis") \
        .config("spark.sql.parquet.compression.codec", "snappy") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    # Path input & output (Bisa dioverride lewat argumen CLI saat testing lokal vs HDFS)
    input_path = sys.argv[1] if len(sys.argv) > 1 else "hdfs://namenode:9000/bigdata/sparkify/raw/mini_sparkify_event_data.json"
    output_parquet_path = sys.argv[2] if len(sys.argv) > 2 else "hdfs://namenode:9000/bigdata/sparkify/processed/clean_events.parquet"
    local_report_dir = "/data/etl_results"  # /data = folder ./data di laptop (di-mount)
    os.makedirs(local_report_dir, exist_ok=True)

    print("=" * 60)
    print(f"[1/5] Membaca data mentah dari: {input_path}")
    print("=" * 60)
    
    df_raw = spark.read.json(input_path)
    
    print("\n--- Skema Data Mentah ---")
    df_raw.printSchema()
    
    raw_count = df_raw.count()
    print(f"Total baris awal (sebelum cleaning): {raw_count:,}")

    # 2. Data Cleaning (Filter userId kosong/guest, hapus duplikat, konversi waktu)
    print("\n" + "=" * 60)
    print("[2/5] Menjalankan Data Cleaning & Konversi Timestamp...")
    print("=" * 60)

    df_clean = df_raw.filter((F.col("userId").isNotNull()) & (F.col("userId") != "")) \
                     .dropDuplicates()

    # Konversi milidetik (ts & registration) ke timestamp dan ekstrak jam/hari
    df_clean = df_clean.withColumn("event_time", F.from_unixtime(F.col("ts") / 1000.0).cast("timestamp")) \
                       .withColumn("reg_time", F.from_unixtime(F.col("registration") / 1000.0).cast("timestamp")) \
                       .withColumn("hour", F.hour("event_time")) \
                       .withColumn("dayofweek", F. date_format("event_time", "E"))

    clean_count = df_clean.count()
    dropped_count = raw_count - clean_count
    print(f"Total baris setelah cleaning : {clean_count:,}")
    print(f"Total baris tidak valid/duplikat yang dihapus: {dropped_count:,}")

    # 3. Definisi Ground-Truth Churn Label
    print("\n" + "=" * 60)
    print("[3/5] Mendefinisikan Label Churn (Cancellation Confirmation)...")
    print("=" * 60)

    # Flag event spesifik pembatalan, lalu sebarkan ke seluruh baris milik userId tersebut
    df_clean = df_clean.withColumn(
        "is_cancel_event",
        F.when(F.col("page") == "Cancellation Confirmation", 1).otherwise(0)
    )
    user_window = Window.partitionBy("userId")
    df_labeled = df_clean.withColumn("churn", F.max("is_cancel_event").over(user_window)) \
                         .drop("is_cancel_event")

    # Cache karena akan dipakai berulang kali untuk 3 analisis SQL dan tulis Parquet
    df_labeled.cache()

    # Daftarkan sebagai Temporary View untuk Spark SQL
    df_labeled.createOrReplaceTempView("events")

    # Ringkasan distribusi Churn di level User
    print("\n--- Distribusi Pengguna (Churn vs Retained) ---")
    spark.sql("""
        SELECT 
            churn,
            COUNT(DISTINCT userId) AS total_users,
            ROUND(COUNT(DISTINCT userId) * 100.0 / SUM(COUNT(DISTINCT userId)) OVER (), 2) AS percentage
        FROM events
        GROUP BY churn
        ORDER BY churn DESC
    """).show()

    # 4. Eksekusi Minimal 3 Analisis Spark SQL (Wajib di Rubrik Bagian 6B)
    print("\n" + "=" * 60)
    print("[4/5] Menjalankan 3 Analisis Eksploratif Spark SQL...")
    print("=" * 60)

    # ANALISIS 1: Rasio Churn berdasarkan Subscription Level (Free vs Paid) & Gender
    print("\n>>> Analisis 1: Churn Rate berdasarkan Subscription Level & Gender")
    sql_analysis_1 = spark.sql("""
        WITH user_latest_profile AS (
            SELECT 
                userId,
                LAST(level, true) AS level,
                LAST(gender, true) AS gender,
                MAX(churn) AS churn
            FROM events
            GROUP BY userId
        )
        SELECT 
            level,
            gender,
            COUNT(userId) AS total_users,
            SUM(churn) AS churned_users,
            ROUND(AVG(churn) * 100, 2) AS churn_rate_pct
        FROM user_latest_profile
        GROUP BY level, gender
        ORDER BY level, gender
    """)
    sql_analysis_1.show()
    sql_analysis_1.toPandas().to_csv(f"{local_report_dir}/analisis_1_level_gender.csv", index=False)

    # ANALISIS 2: Perbandingan Perilaku rata-rata per User (Churned vs Retained)
    print("\n>>> Analisis 2: Perbandingan Rata-Rata Interaksi Per User (Churn vs Retained)")
    sql_analysis_2 = spark.sql("""
        WITH user_behavior AS (
            SELECT 
                userId,
                MAX(churn) AS churn,
                SUM(CASE WHEN page = 'NextSong' THEN 1 ELSE 0 END) AS songs_played,
                SUM(CASE WHEN page = 'Thumbs Up' THEN 1 ELSE 0 END) AS thumbs_up,
                SUM(CASE WHEN page = 'Thumbs Down' THEN 1 ELSE 0 END) AS thumbs_down,
                SUM(CASE WHEN page = 'Roll Advert' THEN 1 ELSE 0 END) AS roll_advert,
                SUM(CASE WHEN page = 'Error' THEN 1 ELSE 0 END) AS http_errors,
                COUNT(DISTINCT sessionId) AS total_sessions
            FROM events
            GROUP BY userId
        )
        SELECT 
            CASE WHEN churn = 1 THEN 'Churned (1)' ELSE 'Retained (0)' END AS user_status,
            COUNT(userId) AS num_users,
            ROUND(AVG(songs_played), 2) AS avg_songs,
            ROUND(AVG(thumbs_up), 2) AS avg_thumbs_up,
            ROUND(AVG(thumbs_down), 2) AS avg_thumbs_down,
            ROUND(AVG(roll_advert), 2) AS avg_adverts,
            ROUND(AVG(http_errors), 2) AS avg_errors,
            ROUND(AVG(total_sessions), 2) AS avg_sessions
        FROM user_behavior
        GROUP BY churn
        ORDER BY churn DESC
    """)
    sql_analysis_2.show(truncate=False)
    sql_analysis_2.toPandas().to_csv(f"{local_report_dir}/analisis_2_perilaku_user.csv", index=False)

    # ANALISIS 3: Pola Aktivitas per Jam (Temporal Pattern) antara Churned vs Retained
    print("\n>>> Analisis 3: Pola Aktivitas Pengguna per Jam (00:00 - 23:00)")
    sql_analysis_3 = spark.sql("""
        SELECT 
            hour,
            SUM(CASE WHEN churn = 1 THEN 1 ELSE 0 END) AS churn_user_events,
            SUM(CASE WHEN churn = 0 THEN 1 ELSE 0 END) AS retained_user_events,
            COUNT(*) AS total_events
        FROM events
        WHERE page = 'NextSong'
        GROUP BY hour
        ORDER BY hour ASC
    """)
    sql_analysis_3.show(24)
    sql_analysis_3.toPandas().to_csv(f"{local_report_dir}/analisis_3_aktivitas_per_jam.csv", index=False)

    # 5. Simpan Data Bersih ke HDFS dalam format Parquet (Handoff ke Orang 3 & 4)
    print("\n" + "=" * 60)
    print(f"[5/5] Menyimpan DataFrame bersih ke Parquet: {output_parquet_path}")
    print("=" * 60)

    df_labeled.write.mode("overwrite").parquet(output_parquet_path)

    print("\n[SELESAI] Pipeline ETL & Analisis SQL berhasil dijalankan!")
    print(f"- File CSV untuk grafik Bab 5 tersimpan di folder lokal: {local_report_dir}/")
    print(f"- File Parquet untuk Orang 3 tersimpan di: {output_parquet_path}")

    df_labeled.unpersist()
    spark.stop()

if __name__ == "__main__":
    main()