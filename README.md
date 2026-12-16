# Enterprise Support Ticket Triage & Operational Analytics

An end-to-end Data Science & NLP pipeline that cleans noisy enterprise IT service-desk logs, uncovers SLA bottlenecks through statistical hypothesis testing, automates multi-class ticket queue routing, and clusters unresolved and high-MTTR incidents into actionable root-cause themes using PyTorch transformer embeddings.

![Architecture Diagram](docs/architecture.svg)

---

## Problem Statement & Solution Overview

Enterprise support teams process tens of thousands of unstructured incident logs and service requests. Manual triage introduces multi-hop reassignments that inflate Mean Time to Resolution (MTTR) and trigger SLA breaches, while recurring infrastructure or application issues remain buried across siloed ticket queues.

This pipeline addresses all three operational gaps:
1. **Log Hygiene & SLA Bottleneck Analytics (`src/data_cleaning.py`, `src/eda_stats.py`)**: Deduplicates repeated alerts, strips regex noise (list-literal artifacts, HTML tags, stack-trace frames, hex codes, and URLs), removes target-leakage escalation footers, and validates SLA variance with non-parametric SciPy hypothesis tests.
2. **Automated Ticket & Queue Classification (`src/classifiers.py`)**: Evaluates `LogisticRegression`, `RandomForestClassifier`, and `LinearSVC` over TF-IDF (1–2 n-grams) on stratified 80/20 splits using **Macro F1-Score**, Precision, Recall, and Confusion Matrices.
3. **Semantic Root-Cause Clustering (`src/semantic_clustering.py`)**: Encodes 8,985 unresolved and P90 high-MTTR tickets into 384-dimensional embeddings via PyTorch (`sentence-transformers/all-MiniLM-L6-v2` under `torch.no_grad()`) and validates K-Means clusters via cosine Silhouette Score.

---

## Dataset Summary

- **Source:** [`fathi24242/synthetic-it-callcenter-tickets`](https://huggingface.co/datasets/fathi24242/synthetic-it-callcenter-tickets) (Hugging Face Datasets)
- **Raw Volume:** `27,602` tickets → **`27,563` unique cleaned tickets** (`39` exact alert duplicates removed)
- **Resolution Split:** `20,643` resolved (`74.9%`) | `6,920` unresolved backlog (`6,588` `SOFTWARE`, `332` `PIV CARD`)
- **Regex Cleaning Applied:** `3,690` noisy log payloads sanitized; `2,714` `Escalating to ...` lines stripped from `model_text` to prevent classifier target leakage

---

## Step 1: Exploratory Data Analysis & Hypothesis Testing

### SLA Bottlenecks & Reassignment Penalty
- **Overall Resolved MTTR:** Mean `8.41 hrs` | Median `3.48 hrs` | P90 `13.93 hrs` | P95 `29.25 hrs` | 8h SLA Breach Rate: `20.16%`
- **Highest-MTTR Categories:** `PRINTER` (`20.52h` mean, `88.0%` >8h breach), `PIV CARD` (`18.05h` mean, `48.6%` breach), `EMAIL` (`12.36h` mean, `66.8%` breach), and `SECURITY` (`10.73h` mean).
- **Misrouting Cost:** Reassigned tickets (`1+` hops, `n=10,139`) average **`10.72 hrs`** (median `4.88 hrs`) compared to **`6.18 hrs`** (median `2.50 hrs`) for single-hop tickets (`0` reassignments, `n=10,504`).

| Hypothesis Test | Comparison | Statistic | p-value | Outcome (`α = 0.05`) |
|---|---|---:|---:|---|
| **Mann-Whitney U** | Reassigned (`1+` hops) vs. Single-Hop (`0` hops) | `U = 69,295,415.5` | `1.55e-307` | **Significant** (`r = -0.3013`) |
| **Mann-Whitney U** | Incident (`n=12,161`) vs. Request (`n=8,482`) | `U = 52,271,457.5` | `0.0982` | Not significant |
| **Kruskal-Wallis H** | High-friction tickets across 7 issue categories | `H = 372.606` | `2.16e-77` | **Significant** (`PRINTER` `p_adj=1.23e-44`, `EMAIL` `p_adj=3.30e-38` vs. `SOFTWARE`) |

![MTTR Bottlenecks and Hypothesis Tests](reports/figures/01_mttr_bottlenecks.png)

---

## Step 2: Automated Ticket Classification & Queue Routing

Because ticket categories are heavily imbalanced (`SOFTWARE` accounts for ~88.5% of volume while `NETWORK` and `HARDWARE` are <0.5%), **Macro F1-Score** is essential: `RandomForest` reaches `0.9592` accuracy on issue categories while collapsing to `0.6517` Macro F1 on minority queues, whereas `LinearSVC` with balanced class weights preserves minority-class recall.

### Task A: Issue Category Classification (8 Imbalanced Classes, `n = 27,560`, 80/20 Split)

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
|---|---:|---:|---:|---:|---:|
| `LogisticRegression` (`balanced`) | 0.9354 | 0.8232 | 0.9459 | 0.8029 | 0.8769 |
| `RandomForestClassifier` | 0.9592 | 0.6517 | 0.9566 | 0.7226 | 0.6299 |
| **`LinearSVC` (`balanced`)** | **0.9663** | **0.8339** | **0.9670** | **0.8758** | **0.8111** |

![Category Classifier Benchmark and Confusion Matrix](reports/figures/02_classifier_comparison.png)

### Task B: Operational Support Queue Routing (Top 8 `assignment_group`s, `n = 15,466`, 80/20 Split)

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
|---|---:|---:|---:|---:|---:|
| `LogisticRegression` (`balanced`) | 0.9066 | 0.8462 | 0.9068 | 0.8413 | 0.8538 |
| `RandomForestClassifier` | 0.8694 | 0.7616 | 0.8642 | 0.7747 | 0.7597 |
| **`LinearSVC` (`balanced`)** | **0.9192** | **0.8590** | **0.9181** | **0.8624** | **0.8586** |

![Queue Routing Classifier Benchmark and Confusion Matrix](reports/figures/03_queue_routing_cm.png)

---

## Step 3: Semantic Root-Cause Clustering (PyTorch + MiniLM-L6-v2)

Focusing on the **`8,985` SLA-critical tickets** (`6,920` unresolved backlog + top-decile P90 high-MTTR resolved incidents), K-Means clustering over 384-d `all-MiniLM-L6-v2` embeddings achieves an optimal cosine **Silhouette Score of `0.1277` at `k = 12`**, isolating distinct recurring operational themes:

| Cluster | Tickets | Share | Unresolved % | Mean Resolved MTTR | Top Keywords | Representative Incident |
|---:|---:|---:|---:|---:|---|---|
| **C1** | 1,329 | 14.8% | 82.7% | 48.8h | `performance, slow, data` | Performance lag with large datasets on customer dashboard |
| **C0** | 993 | 11.1% | 94.8% | 31.5h | `sync, syncing, issue` | File synchronization issues across devices |
| **C5** | 888 | 9.9% | 99.1% | 23.6h | `build, deployment, workflow` | Persistent pipeline execution errors post-integration |
| **C6** | 810 | 9.0% | 97.3% | **112.7h** | `security, update, policy` | Complex security update failure case |
| **C8** | 745 | 8.3% | 93.0% | 61.1h | `data, reports, dashboard` | Customer issue: Mismatched report and dashboard data |
| **C10** | 730 | 8.1% | 96.6% | 23.9h | `connectivity, network` | Intermittent endpoint connectivity |
| **C7** | 680 | 7.6% | 86.0% | 52.8h | `login, authentication, credentials` | Multiple failed login attempts via third-party provider |
| **C3** | 676 | 7.5% | 49.1% | 40.5h | `card, piv, request` | Request for new PIV card issuance |
| **C4** | 595 | 6.6% | 60.7% | 59.0h | `crashes, saving, files` | HR360 crashes when saving files |
| **C2** | 569 | 6.3% | 1.8% | 51.0h | `request, licenses, creation` | Request for new AgileCraft licenses for accounting |
| **C11** | 512 | 5.7% | 99.6% | 56.5h | `access, permissions, role` | Access control issues affecting user roles |
| **C9** | 458 | 5.1% | 3.5% | 49.1h | `installation, version, team` | Request for HR360 version 4.1 installation |

![Semantic Root-Cause Clusters](reports/figures/04_semantic_clusters.png)

---

## Repository Structure

```text
ticket-triage-project/
├── docs/
│   └── architecture.svg                 # End-to-end pipeline architecture diagram
├── data/
│   ├── raw/                             # Raw CSV (auto-downloaded via Hugging Face Hub)
│   └── processed/                       # Cleaned parquet & clustered_incidents.csv
├── notebooks/
│   └── ticket_triage_pipeline.ipynb     # Executed end-to-end walkthrough notebook
├── reports/
│   ├── metrics_summary.json             # Exact persisted EDA, ML, and clustering metrics
│   └── figures/                         # Generated Matplotlib/Seaborn charts
├── scripts/
│   └── run_pipeline.py                  # CLI script to run all stages reproducibly
├── src/
│   ├── data_cleaning.py                 # Regex cleaning, deduplication, leakage stripping, MTTR
│   ├── eda_stats.py                     # MTTR aggregations & SciPy hypothesis tests
│   ├── classifiers.py                   # Stratified TF-IDF + LogReg / RF / LinearSVC suite
│   ├── semantic_clustering.py           # PyTorch all-MiniLM-L6-v2 embeddings + K-Means
│   └── visualization.py                 # Publication-quality charts
├── tests/
│   └── test_pipeline.py                 # Unit tests for cleaning, stats, ML, and embeddings
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py
python -m unittest discover -s tests -v
```
