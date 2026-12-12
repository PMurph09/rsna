"""Checks that run on every cached series.

Each check returns a dict {name, passed, severity, detail}. severity "error"
blocks the series from training until it is fixed or explained; "warn" is
listed for review.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from .preprocess import PreprocessResult

# Limits (mm) for acquisition spacing.
IN_PLANE_RANGE = (0.1, 2.5)
SLICE_RANGE = (0.1, 10.0)          # thick MRI T2 (5-7 mm) is common and appears at test time
THICK_SLICE_WARN = 2.0
VESSEL_DISTANCE_MM = 4.0


def _c(name: str, passed: bool, detail: str = "", severity: str = "error") -> Dict[str, object]:
    return {"name": name, "passed": bool(passed), "severity": severity, "detail": detail}


def check_handedness(res: PreprocessResult) -> Dict[str, object]:
    det_src = res.geometry.determinant
    det_crop = float(np.linalg.det(res.affine[:3, :3]))
    diag = np.allclose(res.affine[:3, :3], np.diag(np.diag(res.affine[:3, :3])))
    ok = det_src > 0 and det_crop > 0 and diag and np.all(np.diag(res.affine[:3, :3]) > 0)
    return _c("handedness", ok, f"det(source)={det_src:.4g}, det(crop)={det_crop:.4g}, axis-aligned={diag}")


def check_spacing(res: PreprocessResult) -> List[Dict[str, object]]:
    g = res.geometry
    out = []
    ps_ok = all(IN_PLANE_RANGE[0] <= s <= IN_PLANE_RANGE[1] for s in g.pixel_spacing)
    out.append(_c("in_plane_spacing", ps_ok, f"pixel spacing {g.pixel_spacing}"))
    sl_ok = SLICE_RANGE[0] <= g.slice_spacing <= SLICE_RANGE[1]
    out.append(_c("slice_spacing", sl_ok, f"slice spacing {g.slice_spacing:.3f} mm"))
    out.append(_c("uniform_gaps", g.gaps_uniform or g.gaps_resampled,
                  f"gaps {g.gap_min:.3f}-{g.gap_max:.3f} mm"
                  + (" (resampled to uniform)" if g.gaps_resampled else ""),
                  severity="warn" if g.gaps_resampled else "error"))
    if g.gaps_resampled:
        out[-1]["passed"] = False
    thick = max(g.slice_spacing, g.slice_thickness or 0.0)
    out.append(_c("thick_slices", thick <= THICK_SLICE_WARN,
                  f"{thick:.2f} mm ({g.orientation})", severity="warn"))
    out.append(_c("orientation_reoriented", g.orientation == "axial",
                  f"acquired {g.orientation}, obliquity {g.obliquity_deg:.1f} deg", severity="warn"))
    return out


def check_mask(res: PreprocessResult) -> List[Dict[str, object]]:
    a = res.mask_alignment
    if a is None:
        return []
    out = [_c("mask_alignment", a.route != "rejected",
              f"route={a.route} corr(affine)={a.corr_affine:.3f} corr({a.best_grid_transform})={a.corr_grid:.3f}",
              severity="warn")]
    if res.vessel is None:
        return out
    out.append(_c("mask_shape", res.vessel.shape == res.image.shape,
                  f"mask {res.vessel.shape} vs image {res.image.shape}"))
    out.append(_c("mask_nonempty", bool((res.vessel > 0).any()), "vessel voxels inside the crop", severity="warn"))
    return out


def point_vessel_distances(points_ijk: np.ndarray, vessel: np.ndarray, spacing_ijk) -> np.ndarray:
    """Distance (mm) from each point to the nearest vessel voxel."""
    if len(points_ijk) == 0 or not (vessel > 0).any():
        return np.full(len(points_ijk), np.nan)
    si, sj, sk = spacing_ijk
    dist = ndimage.distance_transform_edt(vessel == 0, sampling=(sk, sj, si))
    K, J, I = vessel.shape
    out = []
    for i, j, k in points_ijk:
        ii, jj, kk = int(round(i)), int(round(j)), int(round(k))
        if 0 <= ii < I and 0 <= jj < J and 0 <= kk < K:
            out.append(float(dist[kk, jj, ii]))
        else:
            out.append(np.nan)
    return np.array(out)


def check_localizers(res: PreprocessResult, vessel_prob: Optional[np.ndarray] = None,
                     expected_points: Optional[int] = None) -> List[Dict[str, object]]:
    out = []
    K, J, I = res.image.shape
    p = res.points_ijk
    if expected_points is not None:
        out.append(_c("localizers_mapped", len(p) == expected_points and not res.point_errors,
                      f"{len(p)}/{expected_points} mapped; errors={res.point_errors[:2]}"))
    if len(p) == 0:
        return out
    inside = (p[:, 0] >= 0) & (p[:, 0] <= I - 1) & (p[:, 1] >= 0) & (p[:, 1] <= J - 1) \
        & (p[:, 2] >= 0) & (p[:, 2] <= K - 1)
    out.append(_c("localizers_inside_crop", bool(inside.all()),
                  f"{int(inside.sum())}/{len(p)} inside; outside={p[~inside].round(1).tolist()}"))
    vessel = res.vessel if res.vessel is not None else (
        (vessel_prob > 0.5).astype(np.uint8) if vessel_prob is not None else None)
    if vessel is not None:
        d = point_vessel_distances(p, vessel, np.linalg.norm(res.affine[:3, :3], axis=0))
        ok = np.nan_to_num(d, nan=np.inf) <= VESSEL_DISTANCE_MM
        out.append(_c("localizers_near_vessel", bool(ok.all()),
                      f"distances mm={np.round(d, 1).tolist()}", severity="warn"))
    return out


def check_reads(res: PreprocessResult) -> List[Dict[str, object]]:
    g = res.geometry
    return [_c("read_failures", res.n_failed == 0, f"{res.n_failed}/{res.n_files} files failed",
               severity="warn"),
            _c("dropped_frames", g.frames_dropped_implausible + g.frames_dropped_other_orientation
               + g.frames_dropped_other_shape == 0,
               f"{g.frames_dropped_implausible} blank/out-of-range, {g.frames_dropped_other_orientation} other "
               f"orientation, {g.frames_dropped_other_shape} other size", severity="warn"),
            _c("head_box", res.anchor_rule != "scan_top" and "empty_head_mask" not in res.head.flags,
               f"crop z rule {res.anchor_rule}; flags {res.head.flags}",
               severity="warn")]


def run_all(res: PreprocessResult, expected_points: Optional[int] = None) -> List[Dict[str, object]]:
    checks = [check_handedness(res)]
    checks += check_spacing(res)
    checks += check_mask(res)
    checks += check_localizers(res, expected_points=expected_points)
    checks += check_reads(res)
    return checks


def blocking_failures(checks: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return [c for c in checks if not c["passed"] and c["severity"] == "error"]
