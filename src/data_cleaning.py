"""Data ingestion, regex log cleaning, deduplication, and MTTR computation."""

from __future__ import annotations

import html
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HF_DATASET_REPO = "fathi24242/synthetic-it-callcenter-tickets"
HF_DATASET_FILE = "synthetic-it-call-center-tickets.csv"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LIST_ARTIFACT_RE = re.compile(r"\[\s*(?:'[^']*'|\"[^\"]*\")(?:\s*,\s*(?:'[^']*'|\"[^\"]*\"))*\s*\]")
_HEX_CODE_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_STACK_FRAME_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|File \"[^\"]+\", line \d+|\bat [A-Za-z0-9_.$]+\([^\)]*\))"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_ESCALATION_RE = re.compile(r"(?im)^\s*Escalating to\b.*$")
_MULTI_WS_RE = re.compile(r"\s+")


def ensure_raw_dataset(raw_path: str | Path) -> Path:
    """Ensure the raw CSV exists locally, downloading from Hugging Face Hub if absent."""
    path = Path(raw_path)
    if path.exists():
        return path

    from huggingface_hub import hf_hub_download

    path.parent.mkdir(parents=True, exist_ok=True)
    cached_path = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=HF_DATASET_FILE,
        repo_type="dataset",
    )
    shutil.copy(cached_path, path)
    return path


def clean_ticket_text(text: Any, *, strip_escalation: bool = False) -> str:
    """Strip HTML tags, list-literal artifacts, stack frames, hex codes, and URLs."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""

    cleaned = html.unescape(str(text))
    if strip_escalation:
        cleaned = _ESCALATION_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _LIST_ARTIFACT_RE.sub(" ", cleaned)
    cleaned = _STACK_FRAME_RE.sub(" ", cleaned)
    cleaned = _HEX_CODE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned


def load_and_clean_tickets(
    raw_path: str | Path = "data/raw/synthetic_it_tickets.csv",
    sla_threshold_hours: float = 8.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw IT support tickets, clean logs, deduplicate alerts, and compute MTTR.

    Returns:
        Tuple of (cleaned_df, cleaning_summary_dict).
    """
    csv_path = ensure_raw_dataset(raw_path)
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)

    # Standardize core operational columns
    df = raw_df.rename(
        columns={
            "number": "ticket_id",
            "date": "created_at",
            "type": "ticket_type",
        }
    ).copy()

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Parse timestamps and sort chronologically before deduplication
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["resolved_at"] = pd.to_datetime(df["resolved_at"], errors="coerce")
    df = df.sort_values("created_at", kind="mergesort").reset_index(drop=True)

    # Track noisy patterns before cleaning
    raw_combined = df["short_description"].fillna("") + "\n" + df["content"].fillna("")
    noisy_pattern_count = int(
        raw_combined.str.contains(
            r"0x[0-9a-fA-F]+|Traceback|Exception|<[a-zA-Z/][^>]*>|\['Error:",
            regex=True,
            na=False,
        ).sum()
    )
    escalation_lines_count = int(
        df["content"].fillna("").str.contains(r"(?im)^\s*Escalating to\b", regex=True).sum()
    )

    # Deduplicate exact repeated alerts on (short_description, content)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["short_description", "content"], keep="first").reset_index(
        drop=True
    )
    exact_dupes_removed = before_dedup - len(df)

    # Handle missing categorical metadata
    missing_category_count = int(df["category"].isna().sum())
    missing_subcategory_count = int(df["subcategory"].isna().sum())
    missing_assignment_count = int(df["assignment_group"].isna().sum())

    df["category"] = df["category"].fillna("UNKNOWN").astype(str).str.strip()
    df["subcategory"] = df["subcategory"].fillna("UNKNOWN").astype(str).str.strip()
    df["assignment_group"] = df["assignment_group"].fillna("UNASSIGNED").astype(str).str.strip()
    df["ticket_type"] = df["ticket_type"].fillna("Incident").astype(str).str.strip()
    df["reassigned_count"] = pd.to_numeric(df["reassigned_count"], errors="coerce").fillna(0).astype(int)

    # Clean text fields (both full clean_text and leakage-free model_text)
    df["clean_short_description"] = df["short_description"].map(
        lambda x: clean_ticket_text(x, strip_escalation=False)
    )
    df["clean_content"] = df["content"].map(
        lambda x: clean_ticket_text(x, strip_escalation=False)
    )
    df["clean_text"] = (
        df["clean_short_description"] + " — " + df["clean_content"]
    ).str.strip(" —")

    df["model_text"] = (
        df["short_description"].map(lambda x: clean_ticket_text(x, strip_escalation=True))
        + " "
        + df["content"].map(lambda x: clean_ticket_text(x, strip_escalation=True))
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    # Compute MTTR in hours from timestamps
    mttr_hours = (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 3600.0
    valid_mttr = df["resolved_at"].notna() & df["created_at"].notna() & (mttr_hours >= 0)
    df["mttr_hours"] = np.where(valid_mttr, mttr_hours, np.nan)
    df["is_resolved"] = valid_mttr
    df["is_reassigned"] = df["reassigned_count"] > 0
    df["sla_breach"] = np.where(
        df["is_resolved"], df["mttr_hours"] > sla_threshold_hours, True
    )
    df["created_hour"] = df["created_at"].dt.hour
    df["created_dayofweek"] = df["created_at"].dt.day_name()

    summary: dict[str, Any] = {
        "raw_rows": raw_rows,
        "exact_dupes_removed": exact_dupes_removed,
        "cleaned_rows": len(df),
        "unique_ticket_ids": int(df["ticket_id"].nunique()),
        "resolved_tickets": int(df["is_resolved"].sum()),
        "unresolved_tickets": int((~df["is_resolved"]).sum()),
        "missing_category_imputed": missing_category_count,
        "missing_subcategory_imputed": missing_subcategory_count,
        "missing_assignment_group_flagged": missing_assignment_count,
        "noisy_logs_cleaned": noisy_pattern_count,
        "escalation_lines_stripped_for_ml": escalation_lines_count,
        "sla_threshold_hours": sla_threshold_hours,
        "date_range_start": str(df["created_at"].min()),
        "date_range_end": str(df["created_at"].max()),
    }
    return df, summary
