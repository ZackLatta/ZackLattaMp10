"""Pytest suite verifying deal contracts, metric math, and edge cases."""
import deal
import numpy as np
import pytest
from harness.evaluator import benjamini_hochberg, compute_ece, evaluate


class DummyModel:
    def __init__(self, probs: np.ndarray):
        self._probs = probs

    def predict_proba(self, X):
        return self._probs


def test_gold_set_exact_metrics():
    # Reproduces the N=48 gold set confusion matrix from Section 1.1
    y_true = [0] * 14 + [1] * 12 + [2] * 12 + [3] * 10
    preds = (
        [0] * 11 + [1, 2, 3]
        + [1] * 9 + [0, 3, 3]
        + [2] * 9 + [0, 1, 3]
        + [3] * 7 + [1, 2, 3]
    )
    # Build valid probability rows matching argmax == preds
    probs = np.full((48, 4), 0.05)
    for idx, p in enumerate(preds):
        probs[idx, p] = 0.85

    res = evaluate(DummyModel(probs), list(range(48)), y_true, labels=[0, 1, 2, 3], grading_eligible=True)
    assert res["n_samples"] == 48
    assert np.isclose(res["micro_f1"], 0.7500, atol=1e-4)
    assert np.isclose(res["macro_f1"], 0.7459, atol=1e-4)
    assert np.isclose(res["weighted_f1"], 0.7534, atol=1e-4)
    assert np.sum(res["confusion_matrix"]) == 48


def test_contract_rejects_unnormalized_probabilities():
    bad_probs = np.array([[0.7, 0.7], [0.2, 0.3]])
    with pytest.raises(ValueError):
        evaluate(DummyModel(bad_probs), ["a", "b"], [0, 1], labels=[0, 1])


def test_contract_rejects_empty_input():
    with pytest.raises(deal.PreContractError):
        evaluate(DummyModel(np.empty((0, 2))), [], [], labels=[0, 1])


def test_ece_perfect_and_bh_control():
    y_true = [0, 1, 0, 1]
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert compute_ece(y_true, probs, n_bins=10) == 0.0

    bh = benjamini_hochberg([0.0001, 0.0074, 0.0148, 0.0812, 0.4420, 1.0000], alpha=0.05)
    assert bh["rejected"] == [True, True, True, False, False, False]