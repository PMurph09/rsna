"""Test-mode DICOM loading.

Every series, in training and at inference, goes through `read_series`, which by
default deletes every tag that is not on the test-set allow-list before anything
else reads the dataset. Training therefore sees exactly the inputs the test set
provides.

Multi-frame files are split into frames. Each frame takes its position,
orientation, pixel spacing and rescale from PerFrameFunctionalGroupsSequence,
falling back to top-level tags and then to other frames of the same file.

SharedFunctionalGroupsSequence is not on the allow-list, and the release's
Enhanced MR files (SITE_11) keep orientation and pixel spacing only there. For a
multi-frame file that still lacks them:
  * orientation: the standard orientation of the patient axis the per-frame
    positions step along (axial [1,0,0,0,1,0], coronal [1,0,0,0,0,-1],
    sagittal [0,1,0,0,0,-1]). In the training files this matches the shared
    groups exactly (all 322 are axial [1,0,0,0,1,0]).
  * pixel spacing: ASSUMED_MULTIFRAME_PIXEL_SPACING (0.5 mm, the value of every
    such file in training).
Each fallback is counted in SeriesData.geometry_sources, and the inventory
compares it with the shared groups of the original file.

A file that fails to read is dropped as a whole (pixels and SOP UID together),
so slice indices and SOP UIDs can never fall out of step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset

from .constants import TEST_ALLOWED_TAGS

ASSUMED_MULTIFRAME_PIXEL_SPACING = (0.5, 0.5)
CT_FLOOR_HU = -1024.0

# Standard orientation (row cosine, column cosine) for slices stacked along x, y, z.
_STANDARD_IOP = {
    0: np.array([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]),   # sagittal
    1: np.array([1.0, 0.0, 0.0, 0.0, 0.0, -1.0]),   # coronal
    2: np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),    # axial
}


@dataclass
class Frame:
    pixels: Optional[np.ndarray]          # (rows, cols) float32 after rescale; None for header-only reads
    ipp: np.ndarray                       # ImagePositionPatient, LPS mm
    iop: np.ndarray                       # ImageOrientationPatient (row cosine, column cosine)
    pixel_spacing: np.ndarray             # [row spacing, column spacing] mm
    sop_uid: str
    frame_index: int                      # 0 for single-frame files
    slice_thickness: Optional[float]
    rows: int
    cols: int
    path: str
    # CT only, until read_series decides the rescale once per series: (slope, intercept, frame vote)
    pending_rescale: Optional[Tuple[float, float, bool]] = None


@dataclass
class SeriesData:
    series_dir: str
    frames: List[Frame]
    modality: str                         # DICOM Modality tag: "CT" or "MR" (or "" if missing)
    frame_of_reference_uids: List[str]
    n_files: int
    failures: List[Tuple[str, str]] = field(default_factory=list)
    multiframe_files: int = 0
    geometry_sources: Dict[str, int] = field(default_factory=dict)   # e.g. {"per_frame": 120}


# ---------------------------------------------------------------------------
# Tag stripping
# ---------------------------------------------------------------------------

def strip_to_allowlist(ds: Dataset, allowed: Iterable[str] = TEST_ALLOWED_TAGS) -> Dataset:
    """Delete every top-level element whose keyword is not allowed (private tags included).

    Nested items inside allowed sequences (PerFrameFunctionalGroupsSequence) are kept.
    The file meta (TransferSyntaxUID) is kept: pixel decoding needs it.
    """
    allowed = set(allowed)
    for elem in list(ds):
        kw = elem.keyword
        if not kw or kw not in allowed:
            del ds[elem.tag]
    return ds


def strip_series_copy(src_dir: str, dst_dir: str) -> int:
    """Write allow-list-only copies of every file in a series (for tests and audits)."""
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for p in list_series_files(src_dir):
        ds = pydicom.dcmread(p, force=True)
        strip_to_allowlist(ds)
        ds.save_as(os.path.join(dst_dir, os.path.basename(p)), enforce_file_format=False)
        n += 1
    return n


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_series_files(series_dir: str) -> List[str]:
    out = []
    for root, _, files in os.walk(series_dir):
        for f in files:
            if f.startswith("."):
                continue
            out.append(os.path.join(root, f))
    return sorted(out)


def _floats(v, n: int) -> Optional[np.ndarray]:
    if v is None:
        return None
    try:
        a = np.asarray([float(x) for x in v], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.size == n and np.all(np.isfinite(a)) else None


def _float(v) -> Optional[float]:
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _first(seq_owner, seq_name: str):
    seq = getattr(seq_owner, seq_name, None)
    if seq is None or len(seq) == 0:
        return None
    return seq[0]


def number_of_frames(ds: Dataset) -> int:
    """Frame count without relying on NumberOfFrames (not on the allow-list)."""
    pf = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if pf is not None and len(pf) > 0:
        return len(pf)
    nof = getattr(ds, "NumberOfFrames", None)
    if nof is not None:
        try:
            return max(1, int(nof))
        except (TypeError, ValueError):
            pass
    # Native (uncompressed) pixel data: infer from byte length.
    try:
        ts = ds.file_meta.TransferSyntaxUID
        if not ts.is_compressed and "PixelData" in ds:
            bpp = int(ds.BitsAllocated) // 8 * int(getattr(ds, "SamplesPerPixel", 1))
            per_frame = int(ds.Rows) * int(ds.Columns) * bpp
            return max(1, len(ds.PixelData) // per_frame)
    except Exception:
        pass
    return 1


def _to_gray(arr: np.ndarray, spp: int) -> np.ndarray:
    if spp == 3 or (arr.ndim >= 3 and arr.shape[-1] == 3):
        arr = arr.astype(np.float32).mean(axis=-1)
    return arr


def _decode_pixels(ds: Dataset, n_frames: int) -> np.ndarray:
    """Return (frames, rows, cols) float32 before rescale."""
    if n_frames > 1 and getattr(ds, "NumberOfFrames", None) in (None, "", 1, "1"):
        ds.NumberOfFrames = n_frames            # decoding needs it; it was stripped
    arr = ds.pixel_array
    spp = int(getattr(ds, "SamplesPerPixel", 1))
    arr = _to_gray(arr, spp).astype(np.float32)
    if n_frames == 1:
        arr = arr.reshape(1, *arr.shape[-2:])
    else:
        arr = arr.reshape(n_frames, *arr.shape[-2:])
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


# ---------------------------------------------------------------------------
# Per-file reading
# ---------------------------------------------------------------------------

AIR_HU_BAND = (-1100.0, -900.0)


def _rescale_is_bogus(raw: np.ndarray, scaled: np.ndarray) -> bool:
    """CT whose stored values are already HU but whose rescale tags are applied on top.

    Two forms in the release:
    * slope 10 / intercept -10240 or slope 8 / intercept -8192 (51 CTAs): air goes to ~-20,000.
    * intercept -1024 on values already in HU (~460 CTAs, SITE_04/07/08/09/10/18): air goes to
      ~-2,000 and brain to ~-980, so the vessel window shows only bone. Stored air near -1000
      under a -1024 intercept is physically impossible (correct storage puts air near 0).
    """
    lo_s = float(np.percentile(scaled, 1))
    mid_r, hi_r = np.percentile(raw, [50, 99])
    if lo_s < -3100 and -1100 <= mid_r <= 200 and hi_r <= 4000:
        return True
    air = (raw >= AIR_HU_BAND[0]) & (raw <= AIR_HU_BAND[1])
    return bool(air.mean() >= 0.02 and float(np.median(scaled[air])) < -1500.0)


def _frames_from_dataset(ds: Dataset, path: str, with_pixels: bool, sources: Dict[str, int]) -> List[Frame]:
    rows, cols = int(ds.Rows), int(ds.Columns)
    is_ct = str(getattr(ds, "Modality", "")).upper() == "CT"
    sop = str(getattr(ds, "SOPInstanceUID", "")) or Path(path).stem

    top_ipp = _floats(getattr(ds, "ImagePositionPatient", None), 3)
    top_iop = _floats(getattr(ds, "ImageOrientationPatient", None), 6)
    top_ps = _floats(getattr(ds, "PixelSpacing", None), 2)
    top_thk = _float(getattr(ds, "SliceThickness", None))
    top_slope = _float(getattr(ds, "RescaleSlope", None))
    top_icpt = _float(getattr(ds, "RescaleIntercept", None))

    n = number_of_frames(ds)
    pf = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    pixels = _decode_pixels(ds, n) if with_pixels else None

    ipps, iops, pss, thks, slopes, icpts = [], [], [], [], [], []
    for f in range(n):
        fg = pf[f] if pf is not None and f < len(pf) else None
        ipp = iop = ps = thk = slope = icpt = None
        if fg is not None:
            pos = _first(fg, "PlanePositionSequence")
            ori = _first(fg, "PlaneOrientationSequence")
            meas = _first(fg, "PixelMeasuresSequence")
            pvt = _first(fg, "PixelValueTransformationSequence")
            ipp = _floats(getattr(pos, "ImagePositionPatient", None), 3) if pos is not None else None
            iop = _floats(getattr(ori, "ImageOrientationPatient", None), 6) if ori is not None else None
            if meas is not None:
                ps = _floats(getattr(meas, "PixelSpacing", None), 2)
                thk = _float(getattr(meas, "SliceThickness", None))
            if pvt is not None:
                slope = _float(getattr(pvt, "RescaleSlope", None))
                icpt = _float(getattr(pvt, "RescaleIntercept", None))
            sources["per_frame_position" if ipp is not None else "missing_frame_position"] = \
                sources.get("per_frame_position" if ipp is not None else "missing_frame_position", 0) + 1
        ipps.append(ipp if ipp is not None else (top_ipp if n == 1 else None))
        iops.append(iop if iop is not None else top_iop)
        pss.append(ps if ps is not None else top_ps)
        thks.append(thk if thk is not None else top_thk)
        slopes.append(slope if slope is not None else top_slope)
        icpts.append(icpt if icpt is not None else top_icpt)

    # Fallback: take orientation / spacing from another frame of the same file.
    def _fill(vals, name):
        known = next((v for v in vals if v is not None), None)
        if known is None:
            return vals
        missing = sum(v is None for v in vals)
        if missing:
            sources[f"{name}_from_other_frame"] = sources.get(f"{name}_from_other_frame", 0) + missing
        return [v if v is not None else known for v in vals]

    iops = _fill(iops, "orientation")
    pss = _fill(pss, "pixel_spacing")

    # Multi-frame fallbacks (see module docstring).
    if n > 1 and all(v is None for v in iops) and all(v is not None for v in ipps):
        steps = np.diff(np.array(ipps), axis=0)
        step = np.median(steps, axis=0)
        if np.linalg.norm(step) > 0:
            iop = _STANDARD_IOP[int(np.argmax(np.abs(step)))]
            iops = [iop] * n
            sources["orientation_from_positions"] = sources.get("orientation_from_positions", 0) + n
    if n > 1 and all(v is None for v in pss):
        pss = [np.asarray(ASSUMED_MULTIFRAME_PIXEL_SPACING, float)] * n
        sources["pixel_spacing_assumed"] = sources.get("pixel_spacing_assumed", 0) + n

    frames = []
    for f in range(n):
        if ipps[f] is None or iops[f] is None:
            raise ValueError(f"frame {f}: no position/orientation available")
        if pss[f] is None:
            raise ValueError(f"frame {f}: no pixel spacing available")
        px, pending = None, None
        if pixels is not None:
            px = pixels[f]
            s = slopes[f] if slopes[f] is not None else 1.0
            b = icpts[f] if icpts[f] is not None else 0.0
            if is_ct:      # rescale + floor are applied in read_series, decided once for the series
                vote = (s != 1.0 or b != 0.0) and _rescale_is_bogus(px, px * np.float32(s) + np.float32(b))
                pending = (float(s), float(b), bool(vote))
            elif s != 1.0 or b != 0.0:
                px = px * np.float32(s) + np.float32(b)
        frames.append(Frame(
            pixels=px, ipp=ipps[f], iop=iops[f], pixel_spacing=pss[f], sop_uid=sop,
            frame_index=f, slice_thickness=thks[f],
            rows=rows, cols=cols, path=path,
            pending_rescale=pending if (px is not None and is_ct) else None,
        ))
    if n > 1:
        sources["multiframe_frames"] = sources.get("multiframe_frames", 0) + n
    else:
        sources["single_frame"] = sources.get("single_frame", 0) + 1
    return frames


def _finalize_ct_rescale(frames: List[Frame], sources: Dict[str, int]) -> None:
    """Apply (or ignore) the CT rescale for the whole series by majority vote of its frames, then
    floor scanner padding. Per-frame decisions left a few tissue-only slices double-offset."""
    pend = [f for f in frames if f.pending_rescale is not None]
    if not pend:
        return
    rescaled = [f for f in pend if f.pending_rescale[:2] != (1.0, 0.0)]
    ignore = bool(rescaled) and sum(f.pending_rescale[2] for f in rescaled) * 2 > len(rescaled)
    if ignore:
        sources["rescale_ignored"] = sources.get("rescale_ignored", 0) + len(rescaled)
    for f in pend:
        s, b, _ = f.pending_rescale
        px = f.pixels
        if not ignore and (s != 1.0 or b != 0.0):
            px = px * np.float32(s) + np.float32(b)
        f.pixels = np.maximum(px, np.float32(CT_FLOOR_HU))    # scanner padding (-2048, -3024, -10240)
        f.pending_rescale = None


def read_series(series_dir: str, *, test_mode: bool = True, with_pixels: bool = True) -> SeriesData:
    """Read every file of one series into frames, through the test-set allow-list.

    test_mode=True (the default) is the only mode training and validation use.
    """
    files = list_series_files(series_dir)
    frames: List[Frame] = []
    failures: List[Tuple[str, str]] = []
    modality, fors = "", set()
    mf_files = 0
    sources: Dict[str, int] = {}
    for p in files:
        try:
            ds = pydicom.dcmread(p, force=True, stop_before_pixels=not with_pixels)
            if test_mode:
                strip_to_allowlist(ds)
            if "Rows" not in ds or "Columns" not in ds:
                raise ValueError("not an image (no Rows/Columns)")
            fr = _frames_from_dataset(ds, p, with_pixels, sources)
        except Exception as e:                       # drop the whole file: pixels + SOP together
            failures.append((p, f"{type(e).__name__}: {e}"))
            continue
        if len(fr) > 1:
            mf_files += 1
        frames.extend(fr)
        if not modality:
            modality = str(getattr(ds, "Modality", "")).upper()
        f = getattr(ds, "FrameOfReferenceUID", None)
        if f:
            fors.add(str(f))
    _finalize_ct_rescale(frames, sources)
    return SeriesData(
        series_dir=str(series_dir), frames=frames, modality=modality,
        frame_of_reference_uids=sorted(fors), n_files=len(files), failures=failures,
        multiframe_files=mf_files, geometry_sources=sources,
    )
