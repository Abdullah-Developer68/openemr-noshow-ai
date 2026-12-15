"""Group I - the evaluation harness itself."""

import json

import numpy as np
import pytest

from noshow.ai.features import FEATURES, prepare, time_split
from scripts.evaluate import metric_block, rules_scores
from scripts.train import DATA, train


def run_harness(seed, out_file):
    df, _ = prepare(str(DATA))
    test = time_split(df)["test"]
    y = test["no_show"].to_numpy()
    model, _, _ = train(seed)
    ai_p = model.predict_proba(test[FEATURES])[:, 1]
    r_score, r_flag = rules_scores(test)
    assert len(ai_p) == len(r_score) == len(test)  # output for every case
    assert not np.isnan(ai_p).any()
    metrics = {
        "ai": metric_block(y, ai_p, (ai_p >= 0.35).astype(int)),
        "rules": metric_block(y, r_score, r_flag),
    }
    out_file.write_text(json.dumps(metrics, sort_keys=True))
    return metrics


@pytest.mark.slow
def test_tc38_baseline_and_ai_on_same_test_set(tmp_path):
    if not DATA.exists():
        pytest.skip("dataset missing: run python -m scripts.download_data")
    metrics = run_harness(42, tmp_path / "m.json")
    assert {"roc_auc", "pr_auc", "brier", "recall"} <= metrics["ai"].keys()
    assert (tmp_path / "m.json").exists()


@pytest.mark.slow
def test_tc39_evaluation_is_reproducible(tmp_path):
    if not DATA.exists():
        pytest.skip("dataset missing: run python -m scripts.download_data")
    first = run_harness(42, tmp_path / "a.json")
    second = run_harness(42, tmp_path / "b.json")
    assert first == second
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()
