"""Simpan pengguna berisiko churn (prediksi GBT) dari HDFS ke MongoDB, lalu baca kembali.

  docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-scripts/04_mongo_serve.py

Input: output skrip ML (src/ml/03_feature_and_train.py) dengan kolom
       userId, label, prediction, churn_probability, level, total_songs, model.
"""
from pymongo import MongoClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

HDFS_PREDICTIONS_PATH = "hdfs://namenode:9000/bigdata/sparkify/output/predictions_gbt.parquet"
MONGO_URI = "mongodb://mongodb:27017/"
DB_NAME = "sparkify_db"
COLLECTION_NAME = "churn_predictions"


def main():
    spark = SparkSession.builder.appName("Sparkify-MongoDB-Sink").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    print(f"[1/4] Membaca hasil prediksi dari HDFS: {HDFS_PREDICTIONS_PATH}")
    # shortcut: collect() ke driver aman karena hanya data uji (±20% pengguna, ribuan baris);
    # jika jutaan baris, ganti ke MongoDB Spark Connector.
    high_risk_users = spark.read.parquet(HDFS_PREDICTIONS_PATH).filter(col("prediction") == 1).collect()
    print(f"[2/4] Ditemukan {len(high_risk_users)} pengguna berisiko churn tinggi (prediction == 1).")

    documents = [{
        "userId": str(row["userId"]),
        "subscription_level": row["level"],
        "churn_prediction": int(row["prediction"]),
        "churn_probability": round(float(row["churn_probability"]), 4),
        "total_songs": int(row["total_songs"]),
        "actual_label": int(row["label"]),
        "model": row["model"],
        "pipeline_source": "Spark MLlib",
    } for row in high_risk_users]

    print(f"[3/4] Menyimpan dokumen ke MongoDB ({DB_NAME}.{COLLECTION_NAME})...")
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    collection.delete_many({})  # run ulang (mis. mini lalu full) tidak menyisakan data lama
    if documents:
        collection.insert_many(documents)
    collection.create_index("userId", unique=True)
    print(f"Berhasil menulis {collection.count_documents({})} dokumen ke MongoDB.")

    print("\n[4/4] Verifikasi Read-Back Top 5 Pengguna Risiko Churn Tertinggi:")
    top_risk = collection.find({}, {"_id": 0}).sort("churn_probability", -1).limit(5)
    for idx, record in enumerate(top_risk, start=1):
        print(f"  {idx}. {record}")

    client.close()
    spark.stop()


if __name__ == "__main__":
    main()
