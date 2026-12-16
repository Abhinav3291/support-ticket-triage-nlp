"""End-to-end runner for cleaning, EDA, classification, clustering, and reporting."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import run_ticket_classification_suite
from src.data_cleaning import load_and_clean_tickets
from src.eda_stats import compute_eda_and_hypothesis_tests
from src.semantic_clustering import cluster_sla_critical_tickets
from src.visualization import (
    plot_classification_results,
    plot_mttr_bottlenecks,
    plot_semantic_clusters,
)


def main() -> None:
    t0 = time.perf_counter()
    processed_dir = ROOT / "data" / "processed"
    figures_dir = ROOT / "reports" / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading and cleaning IT support ticket logs...")
    df, cleaning_summary = load_and_clean_tickets(ROOT / "data" / "raw" / "synthetic_it_tickets.csv")
    df.to_parquet(processed_dir / "tickets_cleaned.parquet", index=False)
    print(f"      Cleaned rows: {cleaning_summary['cleaned_rows']:,} (removed {cleaning_summary['exact_dupes_removed']} exact alert dupes)")

    print("[2/5] Computing MTTR bottlenecks and SciPy hypothesis tests...")
    eda_results = compute_eda_and_hypothesis_tests(df)
    plot_mttr_bottlenecks(df, eda_results, figures_dir / "01_mttr_bottlenecks.png")

    print("[3/5] Training & evaluating supervised ML classifiers (Stratified 80/20)...")
    clf_suite = run_ticket_classification_suite(df)
    cat_res = clf_suite["category_classification"]
    queue_res = clf_suite["queue_routing"]

    plot_classification_results(
        cat_res,
        figures_dir / "02_classifier_comparison.png",
        title_prefix="Issue Category (8 Classes)",
    )
    plot_classification_results(
        queue_res,
        figures_dir / "03_queue_routing_cm.png",
        title_prefix="Routing Queue (Top 8)",
    )

    print("[4/5] Generating PyTorch MiniLM embeddings & K-Means semantic clusters...")
    clustering = cluster_sla_critical_tickets(df)
    clustering_cols = [
        "ticket_id",
        "ticket_type",
        "category",
        "subcategory",
        "assignment_group",
        "sla_cohort",
        "mttr_hours",
        "cluster_id",
        "clean_short_description",
        "pca_x",
        "pca_y",
    ]
    clustering.clustered_df[clustering_cols].to_csv(
        processed_dir / "clustered_incidents.csv", index=False
    )
    plot_semantic_clusters(clustering, figures_dir / "04_semantic_clusters.png")

    print("[5/5] Writing metrics_summary.json...")
    summary_payload = {
        "cleaning": cleaning_summary,
        "eda": eda_results,
        "classification": {
            "category_classification": {
                "n_samples": cat_res.n_samples,
                "n_train": cat_res.n_train,
                "n_test": cat_res.n_test,
                "labels": cat_res.labels,
                "best_model": cat_res.best_model_name,
                "models": cat_res.model_metrics,
                "best_per_class_report": {
                    lbl: {
                        k: round(float(v), 4)
                        for k, v in cat_res.best_classification_report[lbl].items()
                    }
                    for lbl in cat_res.labels
                },
            },
            "queue_routing": {
                "n_samples": queue_res.n_samples,
                "n_train": queue_res.n_train,
                "n_test": queue_res.n_test,
                "labels": queue_res.labels,
                "best_model": queue_res.best_model_name,
                "models": queue_res.model_metrics,
                "best_per_class_report": {
                    lbl: {
                        k: round(float(v), 4)
                        for k, v in queue_res.best_classification_report[lbl].items()
                    }
                    for lbl in queue_res.labels
                },
            },
        },
        "semantic_clustering": {
            "n_tickets_clustered": clustering.n_tickets,
            "embedding_dim": clustering.embedding_dim,
            "device": clustering.device,
            "best_k": clustering.best_k,
            "best_silhouette": clustering.best_silhouette,
            "silhouette_curve": clustering.silhouette_curve,
            "cluster_profiles": clustering.cluster_profiles,
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }

    with open(ROOT / "reports" / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Done in {summary_payload['runtime_seconds']}s.")


if __name__ == "__main__":
    main()
