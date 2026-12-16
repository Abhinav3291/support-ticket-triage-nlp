"""Supervised ticket classification and operational queue routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


@dataclass
class ClassificationTaskResult:
    """Container for model comparison metrics, confusion matrix, and labels."""

    task_name: str
    target_column: str
    n_samples: int
    n_train: int
    n_test: int
    labels: list[str]
    model_metrics: list[dict[str, Any]]
    best_model_name: str
    best_confusion_matrix: list[list[int]]
    best_classification_report: dict[str, Any]
    y_test: list[str]
    y_pred_best: list[str]


def _build_models(random_state: int = 42) -> dict[str, Any]:
    """Instantiate baseline and comparative classifiers for imbalanced queues."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=2.0,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=60,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "LinearSVC": LinearSVC(
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
        ),
    }


def evaluate_classification_task(
    df: pd.DataFrame,
    text_col: str,
    target_col: str,
    task_name: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 25000,
) -> ClassificationTaskResult:
    """Run stratified 80/20 TF-IDF classification benchmark across 3 models."""
    work_df = df[[text_col, target_col]].dropna().copy()
    work_df = work_df[work_df[text_col].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        work_df[text_col],
        work_df[target_col],
        test_size=test_size,
        stratify=work_df[target_col],
        random_state=random_state,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    labels = sorted(work_df[target_col].unique().tolist())
    models = _build_models(random_state=random_state)

    model_metrics: list[dict[str, Any]] = []
    best_name = ""
    best_macro_f1 = -1.0
    best_preds: np.ndarray | None = None
    best_report: dict[str, Any] = {}
    best_cm: list[list[int]] = []

    for model_name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)

        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        macro_prec = float(precision_score(y_test, preds, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, preds, average="macro", zero_division=0))

        model_metrics.append(
            {
                "model": model_name,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "macro_precision": round(macro_prec, 4),
                "macro_recall": round(macro_rec, 4),
            }
        )

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = model_name
            best_preds = preds
            best_report = classification_report(
                y_test, preds, labels=labels, output_dict=True, zero_division=0
            )
            best_cm = confusion_matrix(y_test, preds, labels=labels).tolist()

    return ClassificationTaskResult(
        task_name=task_name,
        target_column=target_col,
        n_samples=int(len(work_df)),
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        labels=labels,
        model_metrics=model_metrics,
        best_model_name=best_name,
        best_confusion_matrix=best_cm,
        best_classification_report=best_report,
        y_test=y_test.tolist(),
        y_pred_best=best_preds.tolist() if best_preds is not None else [],
    )


def run_ticket_classification_suite(df: pd.DataFrame) -> dict[str, ClassificationTaskResult]:
    """Run both Category Classification and Top-8 Queue Routing benchmarks."""
    cat_df = df[df["category"] != "UNKNOWN"].copy()
    category_result = evaluate_classification_task(
        cat_df,
        text_col="model_text",
        target_col="category",
        task_name="Issue Category Classification (8 Imbalanced Classes)",
    )

    assigned = df[df["assignment_group"] != "UNASSIGNED"].copy()
    top_queues = assigned["assignment_group"].value_counts().head(8).index.tolist()
    queue_df = assigned[assigned["assignment_group"].isin(top_queues)].copy()
    queue_result = evaluate_classification_task(
        queue_df,
        text_col="model_text",
        target_col="assignment_group",
        task_name="Support Queue Routing (Top 8 Operational Queues)",
    )

    return {
        "category_classification": category_result,
        "queue_routing": queue_result,
    }
