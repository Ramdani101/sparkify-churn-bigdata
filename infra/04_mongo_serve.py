import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf
from pyspark.sql.types import DoubleType
from pymongo import MongoClient

HDFS_PREDICTIONS_PATH = os.getenv(
    "HDFS_PREDICTIONS_PATH",
    "hdfs://namenode:9000/bigdata/sparkify/processed/test_predictions.parquet"
)
MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongodb:27017/")
DB_NAME = "sparkify_db"
COLLECTION_NAME = "churn_predictions"


def main():
    spark = SparkSession.builder.appName("Sparkify-MongoDB-Sink").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    print(f"[1/4] Membaca hasil prediksi dari HDFS: {HDFS_PREDICTIONS_PATH}")
    df_pred = spark.read.parquet(HDFS_PREDICTIONS_PATH)

    extract_prob = udf(lambda v: float(v[1]) if v is not None else 0.0, DoubleType())
    df_enriched = df_pred.withColumn("churn_probability", extract_prob(col("probability")))

    high_risk_users = df_enriched.filter(col("prediction") == 1).collect()
    print(f"[2/4] Ditemukan {len(high_risk_users)} pengguna berisiko churn tinggi (prediction == 1).")

    documents = []
    for row in high_risk_users:
        row_dict = row.asDict()
        doc = {
            "userId": str(row_dict.get("userId")),
            "subscription_level": row_dict.get("level", row_dict.get("subscription_level", "unknown")),
            "churn_prediction": int(row_dict.get("prediction", 1)),
            "churn_probability": round(float(row_dict.get("churn_probability", 0.0)), 4),
            "total_songs": int(row_dict.get("total_songs", 0)),
            "model": "GBTClassifier",
            "pipeline_source": "Spark MLlib"
        }
        documents.append(doc)

    print(f"[3/4] Menyimpan dokumen ke MongoDB ({DB_NAME}.{COLLECTION_NAME})...")
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    for doc in documents:
        collection.replace_one({"userId": doc["userId"]}, doc, upsert=True)

    print(f"Berhasil menulis {len(documents)} dokumen ke MongoDB.")

    print("\n[4/4] Verifikasi Read-Back Top 5 Pengguna Risiko Churn Tertinggi:")
    top_risk = collection.find({}, {"_id": 0}).sort("churn_probability", -1).limit(5)
    for idx, record in enumerate(top_risk, start=1):
        print(f"  {idx}. {record}")

    client.close()
    spark.stop()


if __name__ == "__main__":
    main()