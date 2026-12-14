import json
import numpy as np
import matplotlib.pyplot as plt


def load_summary(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    runs = [
        ("obs=0 hari\n(22.278 user)", load_summary("data/ml_results/ml_summary_obs0_frac1.0.json")),
        ("obs=14 hari\n(17.438 user)", load_summary("data/ml_results/ml_summary_obs14_frac1.0.json")),
        ("obs=30 hari\n(18.365 user)", load_summary("data/ml_results/ml_summary_obs30_frac1.0.json")),
    ]

    labels = [r[0] for r in runs]
    gbt_roc = [r[1]["models"]["gbt"]["test_metrics"]["auc_roc"] for r in runs]
    lr_roc = [r[1]["models"]["baseline"]["test_metrics"]["auc_roc"] for r in runs]
    gbt_pr = [r[1]["models"]["gbt"]["test_metrics"]["auc_pr"] for r in runs]
    lr_pr = [r[1]["models"]["baseline"]["test_metrics"]["auc_pr"] for r in runs]
    gbt_f1 = [r[1]["models"]["gbt"]["test_metrics"]["f1_churn"] for r in runs]

    fe_t = [r[1]["timings"]["feature_engineering_s"] for r in runs]
    gbt_t = [r[1]["timings"]["train_gbt_s"] for r in runs]
    lr_t = [r[1]["timings"]["train_baseline_s"] for r in runs]
    inf_t = [
        r[1]["timings"]["predict_gbt_s"] + r[1]["timings"]["predict_baseline_s"]
        for r in runs
    ]
    totals = [sum(r[1]["timings"].values()) for r in runs]

    feat_order = [
        "tenure_days",
        "ads_per_song",
        "thumbs_up_ratio",
        "thumbs_down_ratio",
        "songs_per_day",
        "total_sessions",
        "active_days",
        "downgrade_visits",
    ]
    imp_matrix = np.zeros((len(feat_order), len(runs)))
    for j, (_, d) in enumerate(runs):
        fmap = dict(d["models"]["gbt"]["top_features"])
        for i, fname in enumerate(feat_order):
            imp_matrix[i, j] = fmap.get(fname, 0.0)

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fig = plt.figure(figsize=(16, 5.4), dpi=200, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.2], wspace=0.32)

    # Panel (a): Metrik evaluasi
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(runs))
    w = 0.25
    b1 = ax1.bar(x - w, gbt_roc, width=w, label="GBT AUC-ROC", color="#1D4ED8")
    b2 = ax1.bar(x, gbt_pr, width=w, label="GBT AUC-PR", color="#0EA5E9")
    b3 = ax1.bar(x + w, gbt_f1, width=w, label="GBT F1-Churn", color="#10B981")

    ax1.plot(x - w, lr_roc, "o--", color="#1E3A8A", linewidth=1.3, markersize=4.5, label="LR AUC-ROC")
    ax1.plot(x, lr_pr, "s--", color="#0369A1", linewidth=1.3, markersize=4.5, label="LR AUC-PR")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.set_title("(a) Metrik Performa per Jendela Observasi", fontsize=10, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("Skor Metrik", fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.2, ncol=2, loc="upper right", frameon=True, facecolor="#F8FAFC")

    # Panel (b): Waktu eksekusi bertumpuk
    ax2 = fig.add_subplot(gs[1])
    ax2.bar(x, fe_t, width=0.48, label="Feature Eng.", color="#64748B")
    ax2.bar(x, gbt_t, width=0.48, bottom=fe_t, label="Train GBT", color="#2563EB")
    bot_lr = np.array(fe_t) + np.array(gbt_t)
    ax2.bar(x, lr_t, width=0.48, bottom=bot_lr, label="Train LR", color="#38BDF8")
    bot_inf = bot_lr + np.array(lr_t)
    ax2.bar(x, inf_t, width=0.48, bottom=bot_inf, label="Predict", color="#94A3B8")

    for idx, tot in enumerate(totals):
        ax2.text(
            x[idx],
            tot + 9,
            f"{tot:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax2.set_title("(b) Waktu Eksekusi Pipeline (Fraksi 1.0)", fontsize=10, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 585)
    ax2.set_ylabel("Waktu (detik)", fontsize=9)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="#F8FAFC")

    # Panel (c): Heatmap feature importance GBT
    ax3 = fig.add_subplot(gs[2])
    im = ax3.imshow(imp_matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=0.25)
    ax3.set_xticks(np.arange(len(runs)))
    ax3.set_xticklabels(["obs=0", "obs=14", "obs=30"], fontsize=8.5, fontweight="bold")
    ax3.set_yticks(np.arange(len(feat_order)))
    ax3.set_yticklabels(feat_order, fontsize=8)
    ax3.set_title("(c) GBT Feature Importance", fontsize=10, fontweight="bold", pad=10)

    for i in range(len(feat_order)):
        for j in range(len(runs)):
            val = imp_matrix[i, j]
            txt_color = "white" if val > 0.13 else "#0F172A"
            ax3.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.5, color=txt_color)

    cbar = plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("Importance", fontsize=8)

    fig.suptitle(
        "Perbandingan Eksperimen Jendela Observasi (obs=0, obs=14, obs=30 Hari) pada Dataset Penuh",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    plt.savefig("obs_window_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
