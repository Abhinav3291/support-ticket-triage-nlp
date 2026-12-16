"""Unit tests for data cleaning, MTTR calculation, classifiers, and PyTorch embeddings."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifiers import evaluate_classification_task
from src.data_cleaning import clean_ticket_text, load_and_clean_tickets
from src.eda_stats import compute_eda_and_hypothesis_tests
from src.semantic_clustering import encode_texts_pytorch


class TestTicketTriagePipeline(unittest.TestCase):
    def test_clean_ticket_text_strips_noise_and_leakage(self) -> None:
        raw = (
            "['Error: ', 'Issue: ', '\\t']<b>VPN Timeout</b> "
            "Error 0x80004005 at https://internal.example.com/logs\n"
            "Escalating to TIER 2 TEAM"
        )
        cleaned_keep = clean_ticket_text(raw, strip_escalation=False)
        self.assertNotIn("<b>", cleaned_keep)
        self.assertNotIn("0x80004005", cleaned_keep)
        self.assertNotIn("https://", cleaned_keep)
        self.assertIn("VPN Timeout", cleaned_keep)

        cleaned_no_leak = clean_ticket_text(raw, strip_escalation=True)
        self.assertNotIn("TIER 2 TEAM", cleaned_no_leak)
        self.assertNotIn("Escalating to", cleaned_no_leak)

    def test_load_and_clean_dataset_schema_and_mttr(self) -> None:
        df, summary = load_and_clean_tickets(ROOT / "data" / "raw" / "synthetic_it_tickets.csv")
        self.assertGreater(summary["cleaned_rows"], 20000)
        self.assertGreater(summary["exact_dupes_removed"], 0)
        self.assertIn("mttr_hours", df.columns)
        self.assertIn("model_text", df.columns)
        resolved = df[df["is_resolved"]]
        self.assertTrue((resolved["mttr_hours"] >= 0).all())
        self.assertGreater(df["is_resolved"].sum(), 15000)
        self.assertGreater((~df["is_resolved"]).sum(), 5000)

    def test_eda_hypothesis_tests(self) -> None:
        df, _ = load_and_clean_tickets(ROOT / "data" / "raw" / "synthetic_it_tickets.csv")
        eda = compute_eda_and_hypothesis_tests(df)
        mw = eda["hypothesis_tests"]["mann_whitney_reassigned_vs_single_hop"]
        kw = eda["hypothesis_tests"]["kruskal_wallis_high_friction_categories"]
        self.assertLess(mw["p_value"], 0.05)
        self.assertLess(kw["p_value"], 0.05)

    def test_classifier_smoke_on_synthetic_subset(self) -> None:
        rows = []
        for i in range(40):
            rows.append({"text": f"VPN router packet loss timeout {i}", "label": "NETWORK"})
            rows.append({"text": f"Printer spooler offline paper jam {i}", "label": "PRINTER"})
            rows.append({"text": f"Active Directory password reset locked {i}", "label": "ACCOUNT"})
        toy_df = pd.DataFrame(rows)
        res = evaluate_classification_task(toy_df, "text", "label", "Smoke Test")
        self.assertEqual(res.n_samples, 120)
        self.assertEqual(res.n_test, 24)
        self.assertGreaterEqual(res.model_metrics[0]["macro_f1"], 0.85)

    def test_pytorch_minilm_embeddings_shape_and_norm(self) -> None:
        emb, _ = encode_texts_pytorch(
            ["PostgreSQL connection refused on port 5432", "SSO SAML assertion expired"],
            batch_size=2,
            max_length=64,
        )
        self.assertEqual(emb.shape, (2, 384))
        norms = np.linalg.norm(emb, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
