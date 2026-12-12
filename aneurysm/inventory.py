"""Per-series inventory from headers.

Records modality, orientation, slice count, spacing, gaps, gantry tilt,
multi-frame files, where multi-frame geometry lives, and read failures, then
proposes keep / fix / exclude for each series.
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pydicom

from .dicom_io import list_series_files, read_series
from .geometry import build_volume


def _geometry_from_headers(series):
    """Run build_volume's sorting and spacing analysis without decoding pixels."""
    for f in series.frames:
        f.pixels = np.zeros((1, 1), np.float32)        # placeholder: only geometry is analysed
    _, _, rep = build_volume(series, header_only=True)
    for f in series.frames:
        f.pixels = None
    return rep


def _shared_groups_info(path: str) -> Dict[str, object]:
    """Inspect one original (unstripped) file: where does multi-frame geometry live?"""
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
    except Exception:
        return {}
    pf = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    sf = getattr(ds, "SharedFunctionalGroupsSequence", None)
    info = {"has_per_frame_fg": pf is not None, "has_shared_fg": sf is not None}
    if sf is not None and len(sf):
        s0 = sf[0]
        info["shared_has_orientation"] = "PlaneOrientationSequence" in s0
        info["shared_has_pixel_measures"] = "PixelMeasuresSequence" in s0
        try:
            info["shared_iop"] = "/".join(f"{float(v):.4f}" for v in
                                          s0.PlaneOrientationSequence[0].ImageOrientationPatient)
            info["shared_pixel_spacing"] = "/".join(f"{float(v):.4f}" for v in
                                                    s0.PixelMeasuresSequence[0].PixelSpacing)
        except (AttributeError, IndexError, KeyError):
            pass
    if pf is not None and len(pf):
        f0 = pf[0]
        info["per_frame_has_orientation"] = "PlaneOrientationSequence" in f0
        info["per_frame_has_pixel_measures"] = "PixelMeasuresSequence" in f0
    info["top_level_has_orientation"] = "ImageOrientationPatient" in ds
    return info


def inventory_series(series_dir: str, series_uid: str) -> Dict[str, object]:
    row: Dict[str, object] = {"SeriesInstanceUID": series_uid}
    files = list_series_files(series_dir)
    row["n_files"] = len(files)
    try:
        s = read_series(series_dir, test_mode=True, with_pixels=False)
    except Exception as e:
        row.update(decision="exclude", reason=f"unreadable: {e}")
        return row
    row.update(
        dicom_modality=s.modality,
        n_frames=len(s.frames),
        n_failed=len(s.failures),
        multiframe_files=s.multiframe_files,
        frame_of_reference_uids="|".join(s.frame_of_reference_uids),
        geometry_sources=";".join(f"{k}={v}" for k, v in sorted(s.geometry_sources.items())),
        first_failure=s.failures[0][1] if s.failures else "",
    )
    if s.multiframe_files and files:
        mf_file = next((f.path for f in s.frames if f.frame_index > 0), files[0])
        row.update({f"mf_{k}": v for k, v in _shared_groups_info(mf_file).items()})
    try:
        rep = _geometry_from_headers(s)
    except Exception as e:
        row.update(decision="exclude", reason=f"geometry: {e}")
        return row
    if s.multiframe_files and s.frames:
        f0 = s.frames[0]
        loaded_iop = "/".join(f"{v:.4f}" for v in f0.iop)
        loaded_ps = "/".join(f"{v:.4f}" for v in f0.pixel_spacing)
        if "mf_shared_iop" in row:
            row["mf_fallback_matches_shared"] = bool(row["mf_shared_iop"] == loaded_iop
                                                     and row.get("mf_shared_pixel_spacing") == loaded_ps)
    row.update(
        orientation=rep.orientation, obliquity_deg=round(rep.obliquity_deg, 2),
        n_slices=rep.n_slices, rows=rep.rows, cols=rep.cols,
        pixel_spacing_row=rep.pixel_spacing[0], pixel_spacing_col=rep.pixel_spacing[1],
        slice_spacing=round(rep.slice_spacing, 4), gap_min=round(rep.gap_min, 4),
        gap_max=round(rep.gap_max, 4), gaps_uniform=rep.gaps_uniform,
        tilt_deg=round(rep.tilt_deg, 3), slice_thickness=rep.slice_thickness,
        duplicates_dropped=rep.duplicates_dropped,
        dropped_other_shape=rep.frames_dropped_other_shape,
        dropped_other_orientation=rep.frames_dropped_other_orientation,
        extent_mm=round(rep.slice_spacing * (rep.n_slices - 1), 1),
    )
    decision, reasons = decide(row)
    row.update(decision=decision, reason="; ".join(reasons))
    return row


def decide(row: Dict[str, object]):
    """keep / fix / exclude. Every rule is listed so the choice can be reviewed and changed."""
    reasons: List[str] = []
    if row.get("n_frames", 0) == 0:
        return "exclude", ["no readable frames"]
    if row.get("n_slices", 0) < 10:
        return "exclude", [f"only {row.get('n_slices')} slices"]
    if row.get("slice_spacing", 0) > 10.0:          # thick T2 (5-7 mm) stays: the test set has it too
        return "exclude", [f"slice spacing {row.get('slice_spacing')} mm > 10 mm"]
    if row.get("orientation") != "axial":
        reasons.append(f"reorient {row.get('orientation')} to axial")
    if not row.get("gaps_uniform", True):
        reasons.append("resample non-uniform gaps")
    if row.get("tilt_deg", 0) > 0.5:
        reasons.append(f"gantry tilt {row.get('tilt_deg')} deg")
    if row.get("multiframe_files", 0):
        reasons.append("split multi-frame file")
    if row.get("n_failed", 0):
        reasons.append(f"{row.get('n_failed')} unreadable files dropped")
    if max(row.get("slice_spacing", 0) or 0, row.get("slice_thickness", 0) or 0) > 2.0:
        reasons.append("thick slices (> 2 mm): flag for per-thickness AUC")
    return ("fix" if reasons else "keep"), reasons or ["ok"]


def series_dirs(root: str) -> Dict[str, str]:
    return {d: os.path.join(root, d) for d in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, d))}
