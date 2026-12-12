"""Competition metric and the extra numbers used in reports."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .constants import LABEL_COLS, NUM_CLASSES, PRESENCE_IDX


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC, or NaN when a column has only one class."""
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def per_class_auc(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.array([_safe_auc(y_true[:, i], y_pred[:, i]) for i in range(y_true.shape[1])])


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted AUC: 13 location AUCs at weight 1, presence at weight 13.

    Equivalent to 0.5 * (presence AUC + mean of the 13 location AUCs). A column
    with a single class (possible in a small fold) is left out of the weighted
    mean rather than crashing; the full out-of-fold set always has both classes.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    assert y_true.shape == y_pred.shape and y_true.shape[1] == NUM_CLASSES
    aucs = per_class_auc(y_true, y_pred)
    w = np.array([1.0] * 13 + [13.0])
    ok = ~np.isnan(aucs)
    if not ok.any():
        return float("nan")
    return float(np.sum(w[ok] * aucs[ok]) / w[ok].sum())


def sensitivity_at_fpr(y: np.ndarray, p: np.ndarray, fpr_target: float) -> float:
    """Highest sensitivity reachable with a false-positive rate <= fpr_target."""
    if np.min(y) == np.max(y):
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= fpr_target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def full_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fpr_targets=(0.05, 0.10, 0.20),
) -> Dict[str, object]:
    """Every number Phase 3 asks for on one subset of series."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    aucs = per_class_auc(y_true, y_pred)
    pres_y, pres_p = y_true[:, PRESENCE_IDX], y_pred[:, PRESENCE_IDX]
    out: Dict[str, object] = {
        "n_series": int(len(y_true)),
        "n_positive": int(pres_y.sum()),
        "competition_score": competition_score(y_true, y_pred),
        "presence_auc": float(aucs[PRESENCE_IDX]),
        "mean_location_auc": float(np.nanmean(aucs[:13])) if np.isfinite(aucs[:13]).any() else float("nan"),
        "presence_pr_auc": float(average_precision_score(pres_y, pres_p)) if pres_y.min() != pres_y.max() else float("nan"),
        "per_class_auc": {LABEL_COLS[i]: float(aucs[i]) for i in range(NUM_CLASSES)},
    }
    for f in fpr_targets:
        out[f"sensitivity_at_fpr_{f:.2f}"] = sensitivity_at_fpr(pres_y, pres_p, f)
    return out


def subset_reports(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Dict[str, np.ndarray],
    min_series: int = 10,
) -> Dict[str, Optional[Dict[str, object]]]:
    """full_report per named boolean mask (e.g. per modality, per size band)."""
    res: Dict[str, Optional[Dict[str, object]]] = {}
    for name, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.sum() < min_series:
            res[name] = None
            continue
        res[name] = full_report(y_true[mask], y_pred[mask])
    return res
