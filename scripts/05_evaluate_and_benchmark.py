import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def resolve_paths():
    """Support execution both on host (paper/results_backup or data) and inside Docker (/data)."""
    candidates = [
        (Path("paper/results_backup"), Path("paper/figures"), Path("paper/results_backup")),
        (Path("data"), Path("paper/figures"), Path("data")),
        (Path("/data"), Path("/data/figures"), Path("/data")),
    ]
    for src_dir, fig_dir, out_dir in candidates:
        if (src_dir / "ml_results/ml_summary_obs30_frac1.0.json").exists():
            fig_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            return src_dir, fig_dir, out_dir
    raise FileNotFoundError("ml_summary_obs30_frac1.0.json not found in paper/results_backup/, data/, or /data/.")


def load_summaries(src_dir: Path) -> dict:
    summaries = {}
    for frac in FRACTIONS:
        path = src_dir / f"ml_results/ml_summary_obs30_frac{frac}.json"
        if path.exists():
            summaries[frac] = json.loads(path.read_text(encoding="utf-8"))
    return summaries


def build_benchmark_tables(summaries: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    for frac, d in sorted(summaries.items()):
        gbt = d["models"]["gbt"]["test_metrics"]
        lr = d["models"]["baseline"]["test_metrics"]
        t = d["timings"]
        rows.append({
            "fraction": frac,
            "n_users": d["n_users"],
            "n_churn": d["n_churn"],
            "gbt_auc_roc": round(gbt["auc_roc"], 4),
            "gbt_auc_pr": round(gbt["auc_pr"], 4),
            "gbt_accuracy": round(gbt["accuracy"], 4),
            "gbt_precision": round(gbt["precision_churn"], 4),
            "gbt_recall": round(gbt["recall_churn"], 4),
            "gbt_f1": round(gbt["f1_churn"], 4),
            "lr_auc_roc": round(lr["auc_roc"], 4),
            "lr_auc_pr": round(lr["auc_pr"], 4),
            "lr_recall": round(lr["recall_churn"], 4),
            "fe_time_s": round(t["feature_engineering_s"], 2),
            "train_gbt_s": round(t["train_gbt_s"], 2),
            "train_lr_s": round(t["train_baseline_s"], 2),
            "total_pipeline_s": round(
                t["feature_engineering_s"] + t["train_gbt_s"] + t["train_baseline_s"]
                + t["predict_gbt_s"] + t["predict_baseline_s"], 2
            ),
        })

    df_bench = pd.DataFrame(rows)
    df_bench.to_csv(out_dir / "benchmark_scaling_summary.csv", index=False)

    print("\n=== BENCHMARK SCALING & MODEL EVALUATION SUMMARY ===")
    print(df_bench.to_string(index=False))

    if 1.0 in summaries:
        full = summaries[1.0]["models"]
        cm_gbt = full["gbt"]["test_metrics"]["confusion"]
        print(f"\n[100% GBT Confusion Matrix] TP={cm_gbt['tp']}, FP={cm_gbt['fp']}, FN={cm_gbt['fn']}, TN={cm_gbt['tn']}")
        print("[100% GBT Top 5 Features]")
        for feat, imp in full["gbt"]["top_features"][:5]:
            print(f"  - {feat}: {imp:.4f}")

    return df_bench


def generate_figures(src_dir: Path, fig_dir: Path, summaries: dict):
    df1 = pd.read_csv(src_dir / "etl_results/analisis_1_level_gender.csv").dropna(subset=["gender"])
    df3 = pd.read_csv(src_dir / "etl_results/analisis_3_aktivitas_per_jam.csv")

    # Figure 1: Spark SQL Behavioral Insights
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    levels = ["Free", "Paid"]
    f_rates = [df1[(df1["level"] == lv.lower()) & (df1["gender"] == "F")]["churn_rate_pct"].values[0] for lv in levels]
    m_rates = [df1[(df1["level"] == lv.lower()) & (df1["gender"] == "M")]["churn_rate_pct"].values[0] for lv in levels]

    x = np.arange(len(levels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, f_rates, w, label="Perempuan (F)", color="#4C72B0")
    b2 = axes[0].bar(x + w / 2, m_rates, w, label="Laki-laki (M)", color="#DD8452")
    axes[0].set_title("(a) Tingkat Churn berdasarkan Paket & Gender", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(levels)
    axes[0].set_ylim(0, 29)
    axes[0].legend(frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    axes[1].plot(df3["hour"], df3["retained_user_events"] / 1000, marker="o", markersize=4, lw=2, color="#2B5C8F", label="Bertahan (Retained)")
    axes[1].plot(df3["hour"], df3["churn_user_events"] / 1000, marker="s", markersize=4, lw=2, color="#D95F02", label="Berhenti (Churned)")
    axes[1].set_title("(b) Distribusi Aktivitas Event per Jam (UTC)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Jam (00:00 - 23:00 UTC)")
    axes[1].set_ylabel("Jumlah Event (Ribu)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_spark_sql_insights.png", dpi=300)
    plt.close()

    # Figure 2: Model Evaluation & Top 10 Feature Importances (100% Dataset)
    if 1.0 in summaries:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=300)
        full_gbt = summaries[1.0]["models"]["gbt"]["test_metrics"]
        full_lr = summaries[1.0]["models"]["baseline"]["test_metrics"]
        keys = ["auc_roc", "auc_pr", "accuracy", "precision_churn", "recall_churn", "f1_churn"]
        labels = ["AUC-ROC", "AUC-PR", "Accuracy", "Precision\n(Churn)", "Recall\n(Churn)", "F1-Score\n(Churn)"]

        x = np.arange(len(labels))
        w = 0.36
        r1 = axes[0].bar(x - w / 2, [full_gbt[k] for k in keys], w, label="GBTClassifier (Utama)", color="#1B7837")
        r2 = axes[0].bar(x + w / 2, [full_lr[k] for k in keys], w, label="Logistic Regression (Baseline)", color="#762A83")
        axes[0].set_title("(a) Perbandingan Metrik Evaluasi (100% Dataset)", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Skor Metrik")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, fontsize=8.5)
        axes[0].set_ylim(0, 0.88)
        axes[0].legend(frameon=True)
        for bar in list(r1) + list(r2):
            h = bar.get_height()
            axes[0].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)

        top_feats = summaries[1.0]["models"]["gbt"]["top_features"][::-1]
        bars = axes[1].barh([f[0] for f in top_feats], [f[1] for f in top_feats], color="#2B8CBE")
        axes[1].set_title("(b) Top 10 Feature Importance (GBTClassifier)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Bobot Kepentingan Fitur")
        axes[1].set_xlim(0, 0.155)
        for bar in bars:
            wv = bar.get_width()
            axes[1].annotate(f"{wv:.4f}", (wv, bar.get_y() + bar.get_height() / 2),
                             xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_model_and_features.png", dpi=300)
        plt.close()

    # Figure 3: Scaling Benchmarks (25% -> 100%)
    avail = sorted(summaries.keys())
    if len(avail) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
        pct_labels = [f"{int(f * 100)}%\n({summaries[f]['n_users']:,} user)" for f in avail]
        fe_t = [summaries[f]["timings"]["feature_engineering_s"] for f in avail]
        gbt_t = [summaries[f]["timings"]["train_gbt_s"] for f in avail]
        lr_t = [summaries[f]["timings"]["train_baseline_s"] for f in avail]

        x = np.arange(len(avail))
        axes[0].bar(x, fe_t, 0.5, label="Feature Engineering", color="#66C2A5")
        axes[0].bar(x, lr_t, 0.5, bottom=fe_t, label="Training Logistic Regression", color="#8DA0CB")
        axes[0].bar(x, gbt_t, 0.5, bottom=np.array(fe_t) + np.array(lr_t), label="Training GBT (3-Fold CV)", color="#FC8D62")
        axes[0].set_title("(a) Waktu Eksekusi Pipeline terhadap Skala Data", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Waktu Eksekusi (Detik)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(pct_labels, fontsize=9)
        axes[0].set_ylim(0, 460)
        axes[0].legend(frameon=True, fontsize=8.5)
        for i in range(len(avail)):
            tot = fe_t[i] + lr_t[i] + gbt_t[i]
            axes[0].annotate(f"{tot:.1f}s", (x[i], tot), xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold", fontsize=9)

        gbt_aucs = [summaries[f]["models"]["gbt"]["test_metrics"]["auc_roc"] for f in avail]
        lr_aucs = [summaries[f]["models"]["baseline"]["test_metrics"]["auc_roc"] for f in avail]
        axes[1].plot(pct_labels, gbt_aucs, marker="o", lw=2.2, color="#1B7837", label="GBTClassifier (AUC-ROC)")
        axes[1].plot(pct_labels, lr_aucs, marker="s", lw=2.2, ls="--", color="#762A83", label="Logistic Regression (AUC-ROC)")
        axes[1].set_title("(b) Stabilitas AUC-ROC pada Skala Data Berbeda", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Skor AUC-ROC")
        axes[1].set_ylim(0.68, 0.77)
        axes[1].legend(frameon=True)
        for i, v in enumerate(gbt_aucs):
            axes[1].annotate(f"{v:.4f}", (i, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color="#1B7837", fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_scaling_benchmark.png", dpi=300)
        plt.close()


if __name__ == "__main__":
    src_dir, fig_dir, out_dir = resolve_paths()
    summaries = load_summaries(src_dir)
    build_benchmark_tables(summaries, out_dir)
    generate_figures(src_dir, fig_dir, summaries)
    print(f"\nBenchmark summary and figures saved to {out_dir}/ and {fig_dir}/")
