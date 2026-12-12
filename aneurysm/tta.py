"""Test-time augmentation.

The cached grid has columns along the patient's left-right axis, so a flip of
the last input axis is a left/right flip. Its predictions have their sided
columns swapped back before averaging.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .constants import LR_PERM


READOUTS = ("classifier", "heatmap")


def readout_probs(out: dict, readout: str = "classifier") -> torch.Tensor:
    """Model outputs -> (B, 14) probabilities.

    "heatmap": presence is the heatmap's peak; each location is the classifier's location probability
    scaled by that peak. With the CenterNet heatmap loss this lifted fold-0 within-modality presence
    AUC from ~0.57 to 0.77-0.83 (CTA/MRA) and the competition score from 0.640 to 0.736: the pooled
    classifier does not use what the heatmap head has learned.
    """
    p = torch.sigmoid(out["cls_logits"].float())
    if readout == "classifier":
        return p
    if readout != "heatmap":
        raise ValueError(f"unknown readout {readout!r}; expected one of {READOUTS}")
    if out.get("hm_logits") is None:
        raise ValueError("readout='heatmap' needs a model with a heatmap head")
    h = torch.sigmoid(out["hm_logits"].float()).flatten(1).amax(1)          # (B,)
    q = p.clone()
    q[:, :-1] = p[:, :-1] * h[:, None]
    q[:, -1] = h
    return q


@torch.no_grad()
def predict_probs(model, x: torch.Tensor, meta: torch.Tensor, flips: Sequence[str] = ("none",),
                  readout: str | None = None) -> torch.Tensor:
    """Average probabilities over the requested views. x: (B, P, C, H, W). readout defaults to the
    model's own config (ModelConfig.readout)."""
    readout = readout or getattr(getattr(model, "cfg", None), "readout", "classifier")
    perm = torch.as_tensor(LR_PERM, device=x.device)
    acc = None
    for f in flips:
        if f == "none":
            p = readout_probs(model(x, meta), readout)
        elif f == "lr":
            p = readout_probs(model(x.flip(-1), meta), readout)[:, perm]
        else:
            raise ValueError(f"unknown TTA view {f!r}")
        acc = p if acc is None else acc + p
    return acc / len(flips)
