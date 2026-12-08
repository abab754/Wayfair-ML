"""CI eval gate: checks that saved eval results meet NDCG@10 thresholds.

Reads the latest results JSON and verifies metrics don't regress below
established baselines. Validates committed result files, not live pipeline.
"""

import json
from pathlib import Path

import pytest

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

NDCG_THRESHOLD = 0.70
MRR_THRESHOLD = 0.80


def _load_latest_result():
    result_files = sorted(RESULTS_DIR.glob("sprint*_llm_pipeline.json"))
    if not result_files:
        result_files = sorted(RESULTS_DIR.glob("sprint*.json"))
    if not result_files:
        pytest.skip("No result files found in results/")
    with open(result_files[-1]) as f:
        return json.load(f)


class TestEvalGate:
    def test_best_ndcg_above_threshold(self):
        data = _load_latest_result()
        best_ndcg = max(
            v.get("ndcg@10", 0) for v in data.values() if isinstance(v, dict) and "ndcg@10" in v
        )
        assert best_ndcg >= NDCG_THRESHOLD, (
            f"Best NDCG@10={best_ndcg:.4f} below threshold {NDCG_THRESHOLD}"
        )

    def test_best_mrr_above_threshold(self):
        data = _load_latest_result()
        best_mrr = max(v.get("mrr", 0) for v in data.values() if isinstance(v, dict) and "mrr" in v)
        assert best_mrr >= MRR_THRESHOLD, f"Best MRR={best_mrr:.4f} below threshold {MRR_THRESHOLD}"

    def test_no_regression_from_baseline(self):
        data = _load_latest_result()
        if "ltr_baseline" in data and "llm_all" in data:
            baseline = data["ltr_baseline"]["ndcg@10"]
            best = data["llm_all"]["ndcg@10"]
            assert best >= baseline - 0.01, (
                f"LLM pipeline ({best:.4f}) regressed vs baseline ({baseline:.4f})"
            )
