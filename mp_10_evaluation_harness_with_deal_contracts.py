"""MP 10 Evaluation & Calibration Harness with formal deal contracts."""
from typing import Any, Dict, Sequence
import deal
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def _probs_valid(y_proba: np.ndarray) -> bool:
    arr = np.asarray(y_proba, dtype=np.float64)
    if arr.ndim != 2 or np.isnan(arr).any() or np.isinf(arr).any():
        return False
    if np.any(arr < 0.0) or np.any(arr > 1.0 + 1e-6):
        return False
    row_sums = arr.sum(axis=1)
    return bool(np.allclose(row_sums, 1.0, atol=1e-6))


def _in_unit_interval(val: float) -> bool:
    return 0.0 <= float(val) <= 1.0


@deal.pre(lambda y_true, y_proba, n_bins=10: len(y_true) == len(y_proba) > 0)
@deal.pre(lambda y_true, y_proba, n_bins=10: _probs_valid(y_proba))
@deal.pre(lambda y_true, y_proba, n_bins=10: n_bins >= 2)
@deal.post(lambda result: _in_unit_interval(result))
def compute_ece(
    y_true: Sequence[int],
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    y_true_arr = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=np.float64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(np.clip(ece, 0.0, 1.0))


@deal.pre(lambda model, X, y, labels=None, grading_eligible=True: len(X) == len(y) > 0)
@deal.post(lambda res: all(
    _in_unit_interval(res[k])
    for k in ("accuracy", "micro_f1", "macro_f1", "weighted_f1", "macro_auc", "ece_10", "ece_15")
))
@deal.post(lambda res: int(np.sum(res["confusion_matrix"])) == res["n_samples"])
@deal.post(lambda res: np.all(np.asarray(res["confusion_matrix"]) >= 0))
def evaluate(
    model: Any,
    X: Sequence[Any],
    y: Sequence[int],
    labels: Sequence[int] | None = None,
    grading_eligible: bool = True,
) -> Dict[str, Any]:
    """Evaluate a probabilistic multi-class classifier with bounded metric contracts."""
    y_arr = np.asarray(y, dtype=int)
    y_proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    if not _probs_valid(y_proba):
        raise ValueError("Model predict_proba returned invalid or unnormalized probabilities.")

    y_pred = np.argmax(y_proba, axis=1)
    label_list = list(labels) if labels is not None else sorted(np.unique(y_arr).tolist())
    cm = confusion_matrix(y_arr, y_pred, labels=label_list)

    macro_auc = float(
        roc_auc_score(y_arr, y_proba, multi_class="ovr", average="macro", labels=label_list)
    )

    return {
        "grading_eligible": bool(grading_eligible),
        "n_samples": int(len(y_arr)),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "micro_f1": float(f1_score(y_arr, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_arr, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_arr, y_pred, average="weighted", zero_division=0)),
        "macro_auc": macro_auc,
        "ece_10": compute_ece(y_arr, y_proba, n_bins=10),
        "ece_15": compute_ece(y_arr, y_proba, n_bins=15),
        "confusion_matrix": cm.tolist(),
    }


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    """Apply Benjamini-Hochberg FDR control to a pre-registered family of p-values."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    ranks = np.arange(1, m + 1)

    q_ranked = np.minimum.accumulate((ranked_p * m / ranks)[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_values = np.empty_like(q_ranked)
    q_values[order] = q_ranked

    return {
        "alpha": float(alpha),
        "q_values": q_values.tolist(),
        "rejected": (q_values <= alpha).tolist(),
    }