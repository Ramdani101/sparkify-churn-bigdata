"""Orang 3 - Feature engineering + Spark MLlib: prediksi churn pengguna Sparkify.

Alur: event log (HDFS) -> tabel fitur per pengguna -> Pipeline MLlib
      (StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler)
      -> GBTClassifier vs baseline, tuning CrossValidator -> prediksi & model ke HDFS.

Input  : Parquet bersih dari ETL Orang 2 (default) atau JSON mentah (untuk prototipe).
         Kolom wajib: userId, sessionId, ts, page, level, registration.
Jendela: fitur hanya dari OBS_DAYS hari pertama data (periode sama untuk semua pengguna);
         label = churn ("Cancellation Confirmation") SETELAH cutoff; yang churn sebelum cutoff dibuang.
         --obs-days 0 = cara lama (fitur dari seluruh periode, label = pernah churn).
Output : HDFS /bigdata/sparkify/features/user_features.parquet
         HDFS /bigdata/sparkify/models/{gbt,baseline}_pipeline
         HDFS /bigdata/sparkify/output/predictions_{gbt,baseline}.parquet
         /data/ml_results/ml_summary_obs{obs_days}_frac{fraction}.json  (= ./data di repo; metrik, parameter, importance, waktu)
         Baseline = LogisticRegression.

Contoh (dari root repo):
  docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/ml/03_feature_and_train.py
  # prototipe dari JSON mentah:
  docker exec spark-master /opt/spark/bin/spark-submit /opt/spark-apps/ml/03_feature_and_train.py \
      --input hdfs://namenode:9000/bigdata/sparkify/raw/mini_sparkify_event_data.json
  # eksperimen skala data (Orang 4): --fraction 0.25 / 0.5 / 0.75
"""
import argparse
import json
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

SEED = 42
FOLDS = 3
HDFS = "hdfs://namenode:9000/bigdata/sparkify"
SUMMARY_DIR = "/data/ml_results"

# Ubah daftar ini jika tim menyepakati fitur lain (kolom harus dibuat di build_user_features).
# total_songs sengaja tidak dipakai model: total mentah bias durasi (pengguna churn berhenti lebih awal).
NUM_FEATURES = [
    "tenure_days", "recency_days", "active_days", "total_sessions", "songs_per_session", "songs_per_day",
    "avg_session_minutes", "thumbs_up_ratio", "thumbs_down_ratio", "ads_per_song",
    "playlist_per_song", "friends_added", "downgrade_visits", "help_error_count",
]
CAT_FEATURES = ["level"]
CHURN_PAGE = "Cancellation Confirmation"  # bersama "Cancel" = label -> tidak boleh jadi fitur
MS_PER_DAY = 86400000
OBS_DAYS = 30  # jendela observasi (fitur); sisa periode data = jendela prediksi (label)


def as_ms(df, col):
    """ts/registration bisa long (ms, data mentah) atau timestamp (jika dikonversi ETL)."""
    c = F.col(col)
    return (c.cast("double") * 1000).cast("long") if dict(df.dtypes)[col] == "timestamp" else c.cast("long")


def load_events(spark, path, fraction, obs_days=OBS_DAYS):
    events = spark.read.json(path) if path.endswith(".json") else spark.read.parquet(path)
    return prepare_events(events, fraction, obs_days)


def prepare_events(events, fraction=1.0, obs_days=OBS_DAYS):
    events = events.filter(F.col("userId").isNotNull() & (F.col("userId") != ""))
    events = events.withColumn("ts_ms", as_ms(events, "ts")).withColumn("reg_ms", as_ms(events, "registration"))
    churn_ms = events.filter(F.col("page") == CHURN_PAGE).groupBy("userId").agg(F.min("ts_ms").alias("churn_ms"))
    if obs_days > 0:
        cutoff = events.agg(F.min("ts_ms")).first()[0] + obs_days * MS_PER_DAY
        events = events.filter(F.col("ts_ms") < cutoff)
    # titik ukur tenure/recency: cutoff (sama untuk semua); tanpa jendela = aktivitas terakhir tiap pengguna
    events = events.withColumn("ref_ms", F.lit(cutoff) if obs_days > 0 else F.col("ts_ms"))
    events = events.drop("churn").join(churn_ms, "userId", "left")
    if obs_days > 0:
        # yang sudah churn sebelum cutoff tidak bisa diprediksi lagi -> dibuang
        events = events.filter(F.col("churn_ms").isNull() | (F.col("churn_ms") >= cutoff))
    events = events.withColumn("churn", F.col("churn_ms").isNotNull().cast("int"))
    if fraction < 1.0:
        # sampling per PENGGUNA (bukan per event) agar riwayat tiap pengguna tetap utuh
        users = events.select("userId").distinct().sample(fraction=fraction, seed=SEED)
        events = events.join(users, "userId")
    return events


def build_user_features(events):
    """Event log -> 1 baris per pengguna. Halaman Cancel/Cancellation Confirmation tidak dihitung."""
    page = F.col("page")

    def cnt(*pages):
        return F.sum(page.isin(*pages).cast("int"))

    sessions = (events.groupBy("userId", "sessionId")
                .agg(((F.max("ts_ms") - F.min("ts_ms")) / 60000).alias("minutes"))
                .groupBy("userId").agg(F.avg("minutes").alias("avg_session_minutes")))

    users = events.groupBy("userId").agg(
        F.max("churn").cast("double").alias("label"),
        cnt("NextSong").alias("total_songs"),
        cnt("Thumbs Up").alias("thumbs_up"),
        cnt("Thumbs Down").alias("thumbs_down"),
        cnt("Roll Advert").alias("ads"),
        cnt("Add to Playlist").alias("playlist_adds"),
        cnt("Add Friend").alias("friends_added"),
        cnt("Downgrade", "Submit Downgrade").alias("downgrade_visits"),
        cnt("Help", "Error").alias("help_error_count"),
        F.countDistinct("sessionId").alias("total_sessions"),
        F.countDistinct(F.to_date((F.col("ts_ms") / 1000).cast("timestamp"))).alias("active_days"),
        # umur akun saat prediksi; sebagian registration tercatat setelah event pertama -> ambil yang lebih awal
        ((F.max("ref_ms") - F.least(F.min("reg_ms"), F.min("ts_ms"))) / MS_PER_DAY).alias("tenure_days"),
        ((F.max("ref_ms") - F.max("ts_ms")) / MS_PER_DAY).alias("recency_days"),  # hari sejak aktivitas terakhir
        F.max_by("level", "ts_ms").alias("level"),  # level terakhir
    )
    songs = F.col("total_songs")
    return (users.join(sessions, "userId", "left")
            .withColumn("songs_per_session", songs / F.col("total_sessions"))
            .withColumn("songs_per_day", songs / F.col("active_days"))
            .withColumn("thumbs_up_ratio", F.col("thumbs_up") / songs)
            .withColumn("thumbs_down_ratio", F.col("thumbs_down") / songs)
            .withColumn("ads_per_song", F.col("ads") / songs)
            .withColumn("playlist_per_song", F.col("playlist_adds") / songs)
            .fillna(0.0)  # pembagian dengan 0 menghasilkan null
            .fillna("unknown", subset=CAT_FEATURES))


def stratified_split(users, train_ratio=0.8):
    train = users.sampleBy("label", fractions={0.0: train_ratio, 1.0: train_ratio}, seed=SEED)
    test = users.join(train.select("userId"), "userId", "left_anti")
    return train, test


def add_class_weight(train):
    """Bobot seimbang: kelas minoritas (churn) mendapat bobot lebih besar."""
    pos = train.filter("label = 1").count() / train.count()
    return train.withColumn("weight", F.when(F.col("label") == 1, 0.5 / pos).otherwise(0.5 / (1 - pos)))


def preprocessing_stages():
    idx = [c + "_idx" for c in CAT_FEATURES]
    vec = [c + "_vec" for c in CAT_FEATURES]
    return [
        StringIndexer(inputCols=CAT_FEATURES, outputCols=idx, handleInvalid="keep"),
        OneHotEncoder(inputCols=idx, outputCols=vec),
        VectorAssembler(inputCols=NUM_FEATURES + vec, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ]


def model_and_grid(tag):
    common = dict(labelCol="label", featuresCol="features", weightCol="weight")
    if tag == "gbt":
        m = GBTClassifier(seed=SEED, **common)
        return m, ParamGridBuilder().addGrid(m.maxDepth, [3, 5]).addGrid(m.maxIter, [20, 50]).build()
    m = LogisticRegression(maxIter=100, **common)  # baseline
    return m, ParamGridBuilder().addGrid(m.regParam, [0.0, 0.01, 0.1]).build()


def train_cv(train, tag):
    model, grid = model_and_grid(tag)
    cv = CrossValidator(estimator=Pipeline(stages=preprocessing_stages() + [model]),
                        estimatorParamMaps=grid, evaluator=BinaryClassificationEvaluator(),
                        numFolds=FOLDS, seed=SEED, parallelism=2)
    cv_model = cv.fit(train)
    best = max(range(len(grid)), key=lambda i: cv_model.avgMetrics[i])
    params = {p.name: v for p, v in grid[best].items()}
    return cv_model.bestModel, type(model).__name__, params, cv_model.avgMetrics[best]


def quick_metrics(pred):
    """Cek cepat sebelum hand-off; evaluasi lengkap dikerjakan Orang 4."""
    auc_roc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
    auc_pr = BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(pred)
    c = pred.groupBy("label", "prediction").count().collect()
    cm = {(int(r["label"]), int(r["prediction"])): r["count"] for r in c}
    tp, fp, fn, tn = cm.get((1, 1), 0), cm.get((0, 1), 0), cm.get((1, 0), 0), cm.get((0, 0), 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"auc_roc": auc_roc, "auc_pr": auc_pr, "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "precision_churn": precision, "recall_churn": recall, "f1_churn": f1,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def explain(model, pred):
    """Nama setiap slot vektor fitur + feature importance (pohon) atau koefisien (LR)."""
    attrs = pred.schema["raw_features"].metadata["ml_attr"]["attrs"]
    names = [a["name"] for a in sorted((a for g in attrs.values() for a in g), key=lambda a: a["idx"])]
    clf = model.stages[-1]
    values = clf.featureImportances.toArray() if hasattr(clf, "featureImportances") else clf.coefficients.toArray()
    return sorted(zip(names, map(float, values)), key=lambda kv: -abs(kv[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=HDFS + "/processed/clean_events.parquet")
    ap.add_argument("--fraction", type=float, default=1.0, help="porsi pengguna (eksperimen skala data)")
    ap.add_argument("--obs-days", type=int, default=OBS_DAYS, help="jendela observasi (hari); 0 = seluruh periode")
    args = ap.parse_args()

    spark = SparkSession.builder.appName(f"sparkify-ml-obs{args.obs_days}-frac{args.fraction}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    timings, t = {}, time.perf_counter()

    users = build_user_features(load_events(spark, args.input, args.fraction, args.obs_days)).cache()
    n_users, n_churn = users.count(), users.filter("label = 1").count()
    timings["feature_engineering_s"] = time.perf_counter() - t
    print(f"[fitur] pengguna={n_users} churn={n_churn} ({n_churn / max(n_users, 1):.1%})")
    users.select(NUM_FEATURES).describe().show(truncate=False)

    train, test = stratified_split(users)
    train = add_class_weight(train).cache()
    print(f"[split] train={train.count()} test={test.count()}")

    summary = {"input": args.input, "fraction": args.fraction, "obs_days": args.obs_days,
               "n_users": n_users, "n_churn": n_churn,
               "features": NUM_FEATURES + CAT_FEATURES, "models": {}, "timings": timings}
    save = args.fraction == 1.0  # run eksperimen skala tidak menimpa model/prediksi final
    if save:
        users.write.mode("overwrite").parquet(HDFS + "/features/user_features.parquet")

    for tag in ("gbt", "baseline"):
        t = time.perf_counter()
        model, algo, params, cv_auc = train_cv(train, tag)
        timings[f"train_{tag}_s"] = time.perf_counter() - t

        t = time.perf_counter()
        pred = model.transform(test).withColumn("churn_probability", vector_to_array("probability")[1]).cache()
        metrics = quick_metrics(pred)
        timings[f"predict_{tag}_s"] = time.perf_counter() - t
        top = explain(model, pred)[:10]
        summary["models"][tag] = {"algorithm": algo, "best_params": params, "cv_auc": cv_auc,
                                  "test_metrics": metrics, "top_features": top}
        print(f"[{tag}:{algo}] params={params} cv_auc={cv_auc:.3f} test={json.dumps(metrics)}")
        for fname, v in top:
            print(f"    {fname:<28} {v:+.4f}")

        if save:
            model.write().overwrite().save(f"{HDFS}/models/{tag}_pipeline")
            (pred.select("userId", "label", "prediction", "churn_probability", "level", "total_songs")
                 .withColumn("model", F.lit(algo))
                 .write.mode("overwrite").parquet(f"{HDFS}/output/predictions_{tag}.parquet"))

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    out = os.path.join(SUMMARY_DIR, f"ml_summary_obs{args.obs_days}_frac{args.fraction}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[selesai] ringkasan: {out} | waktu: {json.dumps({k: round(v, 1) for k, v in timings.items()})}")
    spark.stop()


if __name__ == "__main__":
    main()
