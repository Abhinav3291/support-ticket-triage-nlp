"""PyTorch transformer embeddings (all-MiniLM-L6-v2) and K-Means root-cause clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ClusteringResult:
    """Container for semantic clustering metrics, cluster profiles, and 2D coordinates."""

    n_tickets: int
    embedding_dim: int
    device: str
    best_k: int
    best_silhouette: float
    silhouette_curve: list[dict[str, float]]
    cluster_profiles: list[dict[str, Any]]
    clustered_df: pd.DataFrame


def _load_transformer(model_name: str = MODEL_NAME) -> tuple[Any, Any]:
    """Load tokenizer and model, preferring local HF cache before online fetch."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
    return tokenizer, model


def encode_texts_pytorch(
    texts: list[str],
    model_name: str = MODEL_NAME,
    batch_size: int = 128,
    max_length: int = 128,
) -> tuple[np.ndarray, str]:
    """Generate L2-normalized mean-pooled embeddings using PyTorch (torch.no_grad)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = _load_transformer(model_name)
    model = model.to(device)
    model.eval()

    all_embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            outputs = model(**encoded)
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            normalized = F.normalize(mean_pooled, p=2, dim=1)
            all_embeddings.append(normalized.cpu().numpy())

    return np.vstack(all_embeddings), device


def _extract_cluster_keywords(texts: pd.Series, clusters: np.ndarray, top_n: int = 6) -> dict[int, list[str]]:
    """Extract top discriminative TF-IDF terms per cluster."""
    vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    tfidf = vec.fit_transform(texts)
    feature_names = np.array(vec.get_feature_names_out())

    keywords: dict[int, list[str]] = {}
    for cid in sorted(np.unique(clusters)):
        mask = clusters == cid
        mean_scores = np.asarray(tfidf[mask].mean(axis=0)).ravel()
        top_idx = mean_scores.argsort()[::-1][:top_n]
        keywords[int(cid)] = [str(feature_names[i]) for i in top_idx]
    return keywords


def cluster_sla_critical_tickets(
    df: pd.DataFrame,
    *,
    k_range: range = range(5, 13),
    high_mttr_quantile: float = 0.90,
    random_state: int = 42,
) -> ClusteringResult:
    """Cluster unresolved and high-MTTR tickets using MiniLM embeddings + K-Means."""
    resolved_mttr = df.loc[df["is_resolved"], "mttr_hours"]
    mttr_cutoff = float(resolved_mttr.quantile(high_mttr_quantile))

    target_mask = (~df["is_resolved"]) | (df["mttr_hours"] >= mttr_cutoff)
    sub = df.loc[target_mask].copy().reset_index(drop=True)
    sub["sla_cohort"] = np.where(~sub["is_resolved"], "Unresolved Backlog", f"High-MTTR (>=P{int(high_mttr_quantile*100)})")

    texts = sub["model_text"].fillna("").tolist()
    embeddings, device = encode_texts_pytorch(texts)

    # Sweep K to validate optimal cluster separation via Silhouette Score
    silhouette_curve: list[dict[str, float]] = []
    best_k = -1
    best_sil = -1.0
    best_kmeans: KMeans | None = None

    sample_n = min(4000, len(sub))
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(embeddings)
        sil = float(
            silhouette_score(
                embeddings,
                labels,
                metric="cosine",
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        silhouette_curve.append({"k": int(k), "silhouette_score": round(sil, 4)})
        if sil > best_sil:
            best_sil = sil
            best_k = int(k)
            best_kmeans = km

    assert best_kmeans is not None
    cluster_labels = best_kmeans.labels_
    sub["cluster_id"] = cluster_labels

    # 2D PCA coordinates for visualization
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(embeddings)
    sub["pca_x"] = coords[:, 0]
    sub["pca_y"] = coords[:, 1]

    keywords_map = _extract_cluster_keywords(sub["clean_short_description"].fillna(""), cluster_labels)
    centroids = best_kmeans.cluster_centers_

    profiles: list[dict[str, Any]] = []
    for cid in range(best_k):
        mask = cluster_labels == cid
        c_df = sub.loc[mask]
        c_emb = embeddings[mask]
        sims = cosine_similarity(c_emb, centroids[cid : cid + 1]).ravel()
        rep_idx = int(np.argmax(sims))
        rep_title = str(c_df.iloc[rep_idx]["clean_short_description"])

        resolved_sub = c_df.loc[c_df["is_resolved"], "mttr_hours"]
        mean_mttr = round(float(resolved_sub.mean()), 2) if len(resolved_sub) > 0 else None

        profiles.append(
            {
                "cluster_id": int(cid),
                "size": int(len(c_df)),
                "share_pct": round(100.0 * len(c_df) / len(sub), 2),
                "unresolved_pct": round(100.0 * (~c_df["is_resolved"]).mean(), 1),
                "mean_resolved_mttr_hours": mean_mttr,
                "dominant_category": str(c_df["category"].mode().iloc[0]),
                "top_keywords": keywords_map[cid],
                "representative_ticket": rep_title[:140],
            }
        )

    profiles.sort(key=lambda x: x["size"], reverse=True)

    return ClusteringResult(
        n_tickets=int(len(sub)),
        embedding_dim=int(embeddings.shape[1]),
        device=device,
        best_k=best_k,
        best_silhouette=round(best_sil, 4),
        silhouette_curve=silhouette_curve,
        cluster_profiles=profiles,
        clustered_df=sub,
    )
