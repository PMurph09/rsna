"""Inference on one test series at a time (the evaluation API's contract).

Each series is processed on its own, from its own DICOM files, through the
same test-mode loader and preprocessing as training. Nothing is assumed about
series order or other series.

    from aneurysm.inference import Predictor
    predictor = Predictor(["fold0/best.pth", ...], crop_spec="cache/crop_spec.json", tta=("none", "lr"))
    probs = predictor.predict_series("/path/to/series")     # dict: label column -> probability
"""

from __future__ import annotations

import time
from dataclasses import fields
from typing import Dict, List, Sequence

import numpy as np
import torch

from .constants import DICOM_MODALITY_TO_FLAG, LABEL_COLS
from .crop import CropSpec
from .dataset import DataConfig, make_input
from .model import AneurysmNetV2, ModelConfig
from .preprocess import PreprocessConfig, preprocess_series
from .tta import predict_probs


def _dc_from(d: dict, cls):
    names = {f.name for f in fields(cls)}
    kw = {k: v for k, v in d.items() if k in names}
    for k, v in list(kw.items()):
        if isinstance(v, list):
            kw[k] = tuple(v)
    return cls(**kw)


def load_checkpoint(path: str, device: torch.device):
    """Model (eval mode, on device) and the DataConfig it was trained with."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = _dc_from(ck["model_cfg"], ModelConfig)
    mcfg.pretrained = False
    m = AneurysmNetV2(mcfg)
    m.load_state_dict(ck["model_state_dict"])
    m.to(device).eval()
    return m, _dc_from(ck["data_cfg"], DataConfig)


class Predictor:
    def __init__(self, checkpoints: Sequence[str], crop_spec: str, tta: Sequence[str] = ("none", "lr"),
                 device: str | None = None, n4: bool = True, readout: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.spec = CropSpec.load(crop_spec)
        self.tta = tuple(tta)
        self.readout = readout                  # None: each checkpoint's ModelConfig.readout
        self.pre_cfg = PreprocessConfig(n4=n4)
        self.models: List[AneurysmNetV2] = []
        self.data_cfg: DataConfig | None = None
        for p in checkpoints:
            m, dcfg = load_checkpoint(p, self.device)
            self.models.append(m)
            if self.data_cfg is None:
                self.data_cfg = dcfg
            elif dcfg.in_chans != self.data_cfg.in_chans or dcfg.image_size != self.data_cfg.image_size:
                raise ValueError("all checkpoints in one Predictor must share the input format")
        self.amp = self.device.type == "cuda"
        self.last_timing: Dict[str, float] = {}

    @torch.no_grad()
    def predict_series(self, series_dir: str) -> Dict[str, float]:
        t0 = time.perf_counter()
        res = preprocess_series(series_dir, "test", self.spec, cfg=self.pre_cfg)
        t1 = time.perf_counter()
        x, _ = make_input(res.image, res.modality, self.data_cfg, None)
        meta = np.zeros(2, np.float32)
        meta[DICOM_MODALITY_TO_FLAG.get(res.modality, 1)] = 1.0
        xt = torch.from_numpy(x)[None].to(self.device)
        mt = torch.from_numpy(meta)[None].to(self.device)
        acc = None
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            for m in self.models:
                p = predict_probs(m, xt, mt, self.tta, self.readout).float()
                acc = p if acc is None else acc + p
        probs = (acc / len(self.models))[0].cpu().numpy()
        t2 = time.perf_counter()
        self.last_timing = {"preprocess_s": t1 - t0, "model_s": t2 - t1, "total_s": t2 - t0}
        return {c: float(v) for c, v in zip(LABEL_COLS, probs)}


def kaggle_predict_fn(predictor: Predictor, fallback: float = 0.5):
    """Wrap a Predictor as the competition's predict(series_path) -> one-row polars DataFrame."""
    import polars as pl

    def predict(series_path: str):
        try:
            probs = predictor.predict_series(series_path)
        except Exception as e:                       # never crash the evaluation server
            print(f"prediction failed for {series_path}: {e}")
            probs = {c: fallback for c in LABEL_COLS}
        return pl.DataFrame({c: [probs[c]] for c in LABEL_COLS})
    return predict
