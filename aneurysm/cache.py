"""On-disk cache: one directory per series.

cache/<SeriesInstanceUID>/
    image.npy      (K, J, I) uint8 for CT, fp16 z-scores for MR
    vessel.npy     (K, J, I) uint8, LABEL_COLS index + 1 (only if a mask exists)
    heatmap.npy    (K, J/4, I/4) fp16 Gaussian (sigma 2 mm), for inspection; the
                   dataset regenerates it from the points after augmentation
    meta.json      affine, points, modality, geometry report, checks, content
                   hash, pipeline version, crop spec

.npy files are memory-mapped at training time (np.load(..., mmap_mode="r")).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from typing import Dict, Optional

import numpy as np

from . import PIPELINE_VERSION
from .crop import CropSpec
from .preprocess import PreprocessResult


def content_hash(arrays: Dict[str, Optional[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        if a is None:
            continue
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def spec_hash(spec: CropSpec) -> str:
    return hashlib.sha256(json.dumps(asdict(spec), sort_keys=True).encode()).hexdigest()[:16]


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def write_cache(cache_dir: str, res: PreprocessResult, spec: CropSpec,
                checks: Optional[list] = None, extra_meta: Optional[dict] = None) -> str:
    d = os.path.join(cache_dir, res.series_uid)
    os.makedirs(d, exist_ok=True)
    arrays = {"image": res.image, "vessel": res.vessel, "heatmap": res.heatmap}
    for name, a in arrays.items():
        p = os.path.join(d, f"{name}.npy")
        if a is None:
            if os.path.exists(p):
                os.remove(p)
            continue
        tmp = p + ".tmp.npy"
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, p)
    meta = {
        "series_uid": res.series_uid,
        "pipeline_version": PIPELINE_VERSION,
        "crop_spec": asdict(spec),
        "crop_spec_hash": spec_hash(spec),
        "content_hash": content_hash(arrays),
        "modality": res.modality,
        "shape_kji": list(res.image.shape),
        "image_dtype": str(res.image.dtype),
        "affine": res.affine,
        "spacing_ijk": np.linalg.norm(res.affine[:3, :3], axis=0),
        "points_ijk": res.points_ijk,
        "points_lps": res.points_lps,
        "point_locations": res.point_locations,
        "point_errors": res.point_errors,
        "has_vessel": res.vessel is not None,
        "mask_alignment": asdict(res.mask_alignment) if res.mask_alignment else None,
        "head": res.head.to_dict(),
        "anchor_rule": res.anchor_rule,
        "geometry": res.geometry.to_dict(),
        "head_mask_fraction": res.head_mask_fraction,
        "n_files": res.n_files,
        "n_failed": res.n_failed,
        "multiframe_files": res.multiframe_files,
        "timings": res.timings,
        "checks": checks or [],
    }
    if extra_meta:
        meta.update(extra_meta)
    tmp = os.path.join(d, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(_jsonable(meta), f, indent=1)
    os.replace(tmp, os.path.join(d, "meta.json"))
    return d


def read_meta(cache_dir: str, series_uid: str) -> dict:
    with open(os.path.join(cache_dir, series_uid, "meta.json")) as f:
        m = json.load(f)
    m["affine"] = np.array(m["affine"])
    m["points_ijk"] = np.array(m["points_ijk"], float).reshape(-1, 3)
    m["points_lps"] = np.array(m["points_lps"], float).reshape(-1, 3)
    return m


def load_arrays(cache_dir: str, series_uid: str, mmap: bool = True) -> Dict[str, Optional[np.ndarray]]:
    d = os.path.join(cache_dir, series_uid)
    out: Dict[str, Optional[np.ndarray]] = {}
    for name in ("image", "vessel", "heatmap"):
        p = os.path.join(d, f"{name}.npy")
        out[name] = np.load(p, mmap_mode="r" if mmap else None) if os.path.exists(p) else None
    return out


def verify_entry(cache_dir: str, series_uid: str, spec: Optional[CropSpec] = None) -> Dict[str, bool]:
    """Recompute the content hash and compare versions; used before training."""
    m = read_meta(cache_dir, series_uid)
    arrays = load_arrays(cache_dir, series_uid, mmap=False)
    res = {
        "hash_ok": content_hash(arrays) == m["content_hash"],
        "version_ok": m["pipeline_version"] == PIPELINE_VERSION,
    }
    if spec is not None:
        res["spec_ok"] = m["crop_spec_hash"] == spec_hash(spec)
    return res


def is_current(cache_dir: str, series_uid: str, spec: CropSpec) -> bool:
    p = os.path.join(cache_dir, series_uid, "meta.json")
    if not os.path.exists(p):
        return False
    try:
        with open(p) as f:
            m = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return m.get("pipeline_version") == PIPELINE_VERSION and m.get("crop_spec_hash") == spec_hash(spec)
