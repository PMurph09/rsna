"""Evaluation numbers and figures."""

import os

import numpy as np
import pytest

from aneurysm.metrics import full_report, sensitivity_at_fpr, subset_reports

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sensitivity_at_fpr():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9, 0.4, 0.8, 0.85, 0.95])
    assert sensitivity_at_fpr(y, p, 0.0) == pytest.approx(0.25)
    assert sensitivity_at_fpr(y, p, 0.25) == pytest.approx(1.0)


def test_full_report_keys(rng):
    y = (rng.random((200, 14)) < 0.3).astype(float)
    p = rng.random((200, 14))
    r = full_report(y, p)
    for k in ("competition_score", "presence_auc", "mean_location_auc", "presence_pr_auc",
              "sensitivity_at_fpr_0.10", "per_class_auc"):
        assert k in r
    subs = subset_reports(y, p, {"a": np.arange(200) < 100, "tiny": np.arange(200) < 3})
    assert subs["tiny"] is None and subs["a"]["n_series"] == 100


def test_figures_render(tmp_path):
    from aneurysm import viz
    import json
    with open(os.path.join(ROOT, "docs", "v1_training_history.json")) as f:
        h = json.load(f)
    assert os.path.exists(viz.plot_training_curves(h, str(tmp_path / "h.png")))
    assert os.path.exists(viz.plot_architecture(str(tmp_path / "a.png")))
    hist2 = {"history": [{"epoch": e, "train_total": 1 / (e + 1), "val_score": 0.6 + 0.01 * e} for e in range(5)]}
    assert os.path.exists(viz.plot_training_curves(hist2, str(tmp_path / "h2.png")))
