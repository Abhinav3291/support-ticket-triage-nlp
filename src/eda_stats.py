"""Exploratory data analysis, MTTR bottleneck profiling, and statistical hypothesis tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _mann_whitney_summary(
    group_a: pd.Series,
    group_b: pd.Series,
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Compute two-sided Mann-Whitney U test and rank-biserial effect size."""
    a = group_a.dropna().to_numpy()
    b = group_b.dropna().to_numpy()
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    rank_biserial = 1.0 - (2.0 * u_stat) / (n1 * n2)
    return {
        "comparison": f"{label_a} vs {label_b}",
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(n1),
        "n_b": int(n2),
        "mean_a_hours": round(float(np.mean(a)), 3),
        "median_a_hours": round(float(np.median(a)), 3),
        "mean_b_hours": round(float(np.mean(b)), 3),
        "median_b_hours": round(float(np.median(b)), 3),
        "u_statistic": float(u_stat),
        "p_value": float(p_val),
        "rank_biserial_r": round(float(rank_biserial), 4),
        "significant_alpha_0_05": bool(p_val < 0.05),
    }


def compute_eda_and_hypothesis_tests(df: pd.DataFrame) -> dict[str, Any]:
    """Compute MTTR aggregations across categories/priorities and run SciPy tests."""
    resolved = df[df["is_resolved"]].copy()

    overall_mttr = {
        "resolved_count": int(len(resolved)),
        "mean_mttr_hours": round(float(resolved["mttr_hours"].mean()), 3),
        "median_mttr_hours": round(float(resolved["mttr_hours"].median()), 3),
        "p90_mttr_hours": round(float(resolved["mttr_hours"].quantile(0.90)), 3),
        "p95_mttr_hours": round(float(resolved["mttr_hours"].quantile(0.95)), 3),
        "resolved_sla_breach_rate": round(float(resolved["sla_breach"].mean()), 4),
    }

    # MTTR by category (excluding imputed UNKNOWN if tiny)
    cat_stats = (
        resolved.groupby("category", as_index=False)["mttr_hours"]
        .agg(count="count", mean="mean", median="median", std="std")
        .sort_values("mean", ascending=False)
    )
    cat_breach = (
        resolved.groupby("category", as_index=False)["sla_breach"]
        .mean()
        .rename(columns={"sla_breach": "sla_breach_rate"})
    )
    cat_stats = cat_stats.merge(cat_breach, on="category", how="left")
    cat_stats[["mean", "median", "std", "sla_breach_rate"]] = cat_stats[
        ["mean", "median", "std", "sla_breach_rate"]
    ].round(3)

    # MTTR by ticket_type (Incident vs Request)
    type_stats = (
        resolved.groupby("ticket_type", as_index=False)["mttr_hours"]
        .agg(count="count", mean="mean", median="median", std="std")
    )
    type_stats[["mean", "median", "std"]] = type_stats[["mean", "median", "std"]].round(3)

    # MTTR by reassignment status (reassigned_count > 0 vs 0)
    reassign_stats = (
        resolved.groupby("is_reassigned", as_index=False)["mttr_hours"]
        .agg(count="count", mean="mean", median="median", std="std")
    )
    reassign_stats["routing_path"] = np.where(
        reassign_stats["is_reassigned"], "Reassigned (1+ hops)", "Single-Hop (0 reassignments)"
    )
    reassign_stats[["mean", "median", "std"]] = reassign_stats[["mean", "median", "std"]].round(3)

    # Unresolved backlog breakdown
    unresolved = df[~df["is_resolved"]]
    unresolved_by_cat = unresolved["category"].value_counts().to_dict()

    # Hypothesis Test 1: Mann-Whitney U — Reassigned vs Single-Hop MTTR
    reassigned_mttr = resolved.loc[resolved["is_reassigned"], "mttr_hours"]
    single_hop_mttr = resolved.loc[~resolved["is_reassigned"], "mttr_hours"]
    mw_reassigned = _mann_whitney_summary(
        reassigned_mttr,
        single_hop_mttr,
        "Reassigned (1+ hops)",
        "Single-Hop (0 hops)",
    )

    # Hypothesis Test 2: Mann-Whitney U — Incident vs Request MTTR
    incident_mttr = resolved.loc[resolved["ticket_type"] == "Incident", "mttr_hours"]
    request_mttr = resolved.loc[resolved["ticket_type"] == "Request", "mttr_hours"]
    mw_type = _mann_whitney_summary(
        incident_mttr,
        request_mttr,
        "Incident",
        "Request",
    )

    # Hypothesis Test 3: Kruskal-Wallis across issue categories for High-Friction/Incident tickets
    high_friction = resolved[
        (resolved["ticket_type"] == "Incident") | (resolved["reassigned_count"] >= 2)
    ]
    cat_groups = [
        grp["mttr_hours"].dropna().to_numpy()
        for _, grp in high_friction.groupby("category")
        if len(grp) >= 20
    ]
    cat_names = [
        cat
        for cat, grp in high_friction.groupby("category")
        if len(grp) >= 20
    ]
    kw_stat, kw_pval = stats.kruskal(*cat_groups)

    # Pairwise Mann-Whitney U against SOFTWARE (largest baseline category) with Bonferroni
    software_hf = high_friction.loc[high_friction["category"] == "SOFTWARE", "mttr_hours"]
    pairwise_vs_software = []
    num_comparisons = max(len(cat_names) - 1, 1)
    for cat_name in cat_names:
        if cat_name == "SOFTWARE":
            continue
        other_hf = high_friction.loc[high_friction["category"] == cat_name, "mttr_hours"]
        res = _mann_whitney_summary(other_hf, software_hf, cat_name, "SOFTWARE")
        res["p_value_bonferroni"] = min(float(res["p_value"] * num_comparisons), 1.0)
        res["significant_bonferroni_0_05"] = bool(res["p_value_bonferroni"] < 0.05)
        pairwise_vs_software.append(res)

    return {
        "overall_mttr": overall_mttr,
        "category_mttr": cat_stats.to_dict(orient="records"),
        "ticket_type_mttr": type_stats.to_dict(orient="records"),
        "reassignment_mttr": reassign_stats.to_dict(orient="records"),
        "unresolved_by_category": unresolved_by_cat,
        "hypothesis_tests": {
            "mann_whitney_reassigned_vs_single_hop": mw_reassigned,
            "mann_whitney_incident_vs_request": mw_type,
            "kruskal_wallis_high_friction_categories": {
                "categories_tested": cat_names,
                "h_statistic": round(float(kw_stat), 3),
                "p_value": float(kw_pval),
                "significant_alpha_0_05": bool(kw_pval < 0.05),
            },
            "pairwise_vs_software_bonferroni": pairwise_vs_software,
        },
    }
