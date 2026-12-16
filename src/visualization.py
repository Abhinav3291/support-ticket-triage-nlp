"""Publication-quality Matplotlib/Seaborn visualizations for EDA, ML, and Clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.classifiers import ClassificationTaskResult
from src.semantic_clustering import ClusteringResult

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
PALETTE = ["#0284c7", "#7c3aed", "#059669", "#d97706", "#e11d48", "#0891b2", "#4f46e5", "#65a30d"]


def plot_mttr_bottlenecks(
    df: pd.DataFrame,
    eda_results: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot MTTR by category, reassignment penalty, and unresolved backlog."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    resolved = df[df["is_resolved"]].copy()
    cat_df = pd.DataFrame(eda_results["category_mttr"]).sort_values("mean", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)

    # Panel 1: Mean vs Median MTTR by Category
    y_pos = np.arange(len(cat_df))
    axes[0].barh(y_pos - 0.18, cat_df["mean"], height=0.35, color="#0284c7", label="Mean MTTR")
    axes[0].barh(y_pos + 0.18, cat_df["median"], height=0.35, color="#38bdf8", label="Median MTTR")
    axes[0].axvline(8.0, color="#e11d48", linestyle="--", linewidth=1.4, label="8h SLA Target")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cat_df["category"])
    axes[0].set_xlabel("Resolution Time (Hours)")
    axes[0].set_title("MTTR Bottlenecks by Issue Category", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel 2: MTTR vs Reassignment Hops
    resolved["hop_bucket"] = np.where(
        resolved["reassigned_count"] >= 3, "3+ Hops", resolved["reassigned_count"].astype(str) + " Hops"
    )
    hop_order = ["0 Hops", "1 Hops", "2 Hops", "3+ Hops"]
    hop_stats = (
        resolved.groupby("hop_bucket")["mttr_hours"]
        .agg(["mean", "median"])
        .reindex(hop_order)
        .reset_index()
    )
    x_pos = np.arange(len(hop_stats))
    axes[1].bar(x_pos - 0.18, hop_stats["mean"], width=0.35, color="#7c3aed", label="Mean MTTR")
    axes[1].bar(x_pos + 0.18, hop_stats["median"], width=0.35, color="#c084fc", label="Median MTTR")
    mw_p = eda_results["hypothesis_tests"]["mann_whitney_reassigned_vs_single_hop"]["p_value"]
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["0\n(Single-Hop)", "1", "2", "3+"])
    axes[1].set_ylabel("Resolution Time (Hours)")
    axes[1].set_title(f"Reassignment Penalty (Mann-Whitney p={mw_p:.2e})", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Panel 3: Resolved vs Unresolved Volume by Category (Log Scale)
    status_counts = (
        df.assign(status=np.where(df["is_resolved"], "Resolved", "Unresolved"))
        .groupby(["category", "status"])
        .size()
        .unstack(fill_value=0)
    )
    status_counts = status_counts.loc[cat_df["category"]]
    status_counts.plot(
        kind="barh",
        stacked=True,
        ax=axes[2],
        color={"Resolved": "#10b981", "Unresolved": "#f59e0b"},
    )
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Ticket Volume (Log Scale)")
    axes[2].set_ylabel("")
    axes[2].set_title("Ticket Backlog: Resolved vs Unresolved", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_classification_results(
    result: ClassificationTaskResult,
    output_path: str | Path,
    title_prefix: str = "Issue Category",
) -> Path:
    """Plot model Accuracy vs Macro F1 comparison and normalized confusion matrix."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(result.model_metrics)
    cm = np.array(result.best_confusion_matrix, dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = 100.0 * cm / row_sums

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Model Comparison
    melted = metrics_df.melt(
        id_vars="model",
        value_vars=["accuracy", "macro_f1", "weighted_f1"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "weighted_f1": "Weighted F1"}
    melted["Metric"] = melted["Metric"].map(metric_labels)

    sns.barplot(
        data=melted,
        x="model",
        y="Score",
        hue="Metric",
        ax=axes[0],
        palette=["#64748b", "#059669", "#0284c7"],
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Score (Test Split 20%)")
    axes[0].set_title(f"{title_prefix}: Classifier Benchmark", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right: Normalized Confusion Matrix
    short_labels = [lbl[:18] + ("…" if len(lbl) > 18 else "") for lbl in result.labels]
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"label": "Row Recall (%)"},
        ax=axes[1],
    )
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    axes[1].set_title(
        f"{title_prefix}: {result.best_model_name} Normalized CM (%)",
        fontweight="bold",
    )
    axes[1].set_xticklabels(short_labels, rotation=32, ha="right")
    axes[1].set_yticklabels(short_labels, rotation=0)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_semantic_clusters(
    clustering: ClusteringResult,
    output_path: str | Path,
) -> Path:
    """Plot Silhouette Score sweep and 2D PCA projection of MiniLM ticket clusters."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sil_df = pd.DataFrame(clustering.silhouette_curve)
    sub = clustering.clustered_df
    profile_map = {
        p["cluster_id"]: f"C{p['cluster_id']}: {', '.join(p['top_keywords'][:2])} ({p['size']})"
        for p in clustering.cluster_profiles
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=150, gridspec_kw={"width_ratios": [0.9, 1.45]})

    # Left: Silhouette Curve
    axes[0].plot(sil_df["k"], sil_df["silhouette_score"], marker="o", linewidth=2.2, color="#d97706")
    axes[0].axvline(
        clustering.best_k,
        color="#e11d48",
        linestyle="--",
        linewidth=1.5,
        label=f"Optimal k={clustering.best_k} (Sil={clustering.best_silhouette:.4f})",
    )
    axes[0].set_xticks(sil_df["k"])
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Cosine Silhouette Score")
    axes[0].set_title("K-Means Validation via Silhouette Score", fontweight="bold")
    axes[0].legend(loc="best", fontsize=9)

    # Right: 2D PCA Projection
    sample_plot = sub.sample(n=min(4000, len(sub)), random_state=42)
    cmap = plt.get_cmap("tab10" if clustering.best_k <= 10 else "tab20")
    for idx, cid in enumerate(sorted(sub["cluster_id"].unique())):
        pts = sample_plot[sample_plot["cluster_id"] == cid]
        axes[1].scatter(
            pts["pca_x"],
            pts["pca_y"],
            s=14,
            alpha=0.6,
            color=cmap(idx % 20),
            label=profile_map[int(cid)],
        )
    axes[1].set_xlabel("PCA Component 1 (MiniLM 384-d)")
    axes[1].set_ylabel("PCA Component 2 (MiniLM 384-d)")
    axes[1].set_title(
        f"Semantic Root-Cause Clusters (n={clustering.n_tickets:,} Unresolved & High-MTTR)",
        fontweight="bold",
    )
    axes[1].legend(
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        fontsize=8,
        markerscale=1.6,
        framealpha=0.95,
    )

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
