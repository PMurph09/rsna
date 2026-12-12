"""Volume geometry: sort along the slice normal, measure spacing from positions,
build the affine, and resample onto an axial LPS-aligned grid.

Index and affine conventions (used everywhere in the package)
-------------------------------------------------------------
* Arrays are indexed [k, j, i] = [slice, row, column].
* An affine maps the column vector (i, j, k, 1) to patient LPS millimetres.
  Column 0 is the row direction cosine times the column spacing, column 1 is the
  column direction cosine times the row spacing, column 2 is the slice step.
* After `resample_to_grid` with `axial_lps_affine`, i runs toward patient Left,
  j toward Posterior and k toward Superior: every series, whatever it was
  acquired as, ends up in the same axial orientation, and the affine is a
  positive diagonal (determinant > 0, no mirroring).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .dicom_io import Frame, SeriesData


# ---------------------------------------------------------------------------
# Point mapping (tested code from the plan)
# ---------------------------------------------------------------------------

def pixel_to_patient(x, y, ipp, iop, pixel_spacing):
    """(x = column, y = row) on one slice -> patient mm (LPS)."""
    r, c = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    dr, dc = map(float, pixel_spacing)                  # [row spacing, column spacing]
    return np.asarray(ipp, float) + x * dc * r + y * dr * c


def patient_to_voxel(p_lps, affine):                    # affine of the resampled volume
    return (np.linalg.inv(affine) @ np.append(p_lps, 1.0))[:3]


def voxel_to_patient(ijk, affine):
    ijk = np.asarray(ijk, float).reshape(-1, 3)
    return (affine @ np.c_[ijk, np.ones(len(ijk))].T).T[:, :3]


# ---------------------------------------------------------------------------
# Volume containers
# ---------------------------------------------------------------------------

@dataclass
class Volume:
    array: np.ndarray            # (K, J, I)
    affine: np.ndarray           # 4x4, (i, j, k, 1) -> LPS mm

    @property
    def spacing_ijk(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def shape_ijk(self) -> Tuple[int, int, int]:
        k, j, i = self.array.shape
        return i, j, k

    def corners_lps(self) -> np.ndarray:
        i, j, k = (s - 1 for s in self.shape_ijk)
        c = np.array([[a, b, d] for a in (0, i) for b in (0, j) for d in (0, k)], float)
        return voxel_to_patient(c, self.affine)

    def bounds_lps(self) -> Tuple[np.ndarray, np.ndarray]:
        c = self.corners_lps()
        return c.min(0), c.max(0)


@dataclass
class GeometryReport:
    orientation: str = ""                 # axial / coronal / sagittal
    obliquity_deg: float = 0.0            # angle between slice normal and the nearest patient axis
    n_frames_in: int = 0
    n_slices: int = 0
    rows: int = 0
    cols: int = 0
    pixel_spacing: Tuple[float, float] = (0.0, 0.0)   # (row, column)
    slice_spacing: float = 0.0            # median gap along the normal, from positions
    gap_min: float = 0.0
    gap_max: float = 0.0
    gaps_uniform: bool = True
    gaps_resampled: bool = False
    tilt_deg: float = 0.0                 # gantry tilt: shear of positions off the normal
    slice_thickness: Optional[float] = None
    duplicates_dropped: int = 0
    frames_dropped_implausible: int = 0   # blank (constant) frames, or CT frames far outside the HU scale
    frames_dropped_other_shape: int = 0
    frames_dropped_other_orientation: int = 0
    determinant: float = 0.0
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["pixel_spacing"] = list(self.pixel_spacing)
        return d


def orientation_category(normal: np.ndarray) -> Tuple[str, float]:
    a = np.abs(normal / np.linalg.norm(normal))
    axis = int(np.argmax(a))
    name = ["sagittal", "coronal", "axial"][axis]
    obliq = float(np.degrees(np.arccos(np.clip(a[axis], -1.0, 1.0))))
    return name, obliq


# ---------------------------------------------------------------------------
# Build a volume from frames
# ---------------------------------------------------------------------------

CT_PLAUSIBLE_HU = 5000.0


def implausible_frame(pixels: np.ndarray, modality: str) -> bool:
    """A blank (constant) frame, or a CT frame whose values are far outside the HU scale.

    Seen in the release: series whose top slices are all zeros, with one slice of
    +-16,000 'HU' noise below them. Such frames are dropped like unreadable files
    and the gap they leave is handled like any missing slice.
    """
    lo, hi = np.percentile(pixels, [1, 99])
    if pixels.max() == pixels.min():
        return True
    return modality == "CT" and (lo < -CT_PLAUSIBLE_HU or hi > CT_PLAUSIBLE_HU)


def _cluster_orientation(frames: List[Frame], tol: float = 1e-2) -> List[List[int]]:
    """Group frames whose orientation cosines agree within tol."""
    clusters: List[Tuple[np.ndarray, List[int]]] = []
    for idx, f in enumerate(frames):
        for ref, members in clusters:
            if np.max(np.abs(ref - f.iop)) < tol:
                members.append(idx)
                break
        else:
            clusters.append((f.iop, [idx]))
    return [m for _, m in clusters]


def build_volume(
    series: SeriesData,
    *,
    gap_rel_tol: float = 0.05,
    gap_abs_tol: float = 0.05,
    tilt_tol_deg: float = 0.5,
    header_only: bool = False,
) -> Tuple[Volume, Dict[Tuple[str, int], Frame], GeometryReport]:
    """Group, sort and stack frames; measure spacing from positions; build the affine.

    Returns the volume in acquisition orientation (not yet reoriented), a map
    (SOPInstanceUID, frame index) -> Frame for every frame that went in (used to
    place localizers through that frame's own geometry), and a report.
    """
    rep = GeometryReport(n_frames_in=len(series.frames))
    frames = [f for f in series.frames if f.pixels is not None]
    if frames and not header_only:
        ok = [f for f in frames if not implausible_frame(f.pixels, series.modality)]
        rep.frames_dropped_implausible = len(frames) - len(ok)
        if rep.frames_dropped_implausible:
            rep.issues.append(f"dropped {rep.frames_dropped_implausible} blank or out-of-range frames")
        frames = ok
    if len(frames) < 2:
        raise ValueError(f"need at least 2 frames with pixels, got {len(frames)}")

    # Keep the dominant image size and orientation (drops scouts / localizer images).
    shape_counts = Counter((f.rows, f.cols) for f in frames)
    main_shape = shape_counts.most_common(1)[0][0]
    keep = [f for f in frames if (f.rows, f.cols) == main_shape]
    rep.frames_dropped_other_shape = len(frames) - len(keep)
    clusters = _cluster_orientation(keep)
    main = max(clusters, key=len)
    rep.frames_dropped_other_orientation = len(keep) - len(main)
    frames = [keep[i] for i in main]
    if rep.frames_dropped_other_shape or rep.frames_dropped_other_orientation:
        rep.issues.append(
            f"dropped {rep.frames_dropped_other_shape} frames of another size and "
            f"{rep.frames_dropped_other_orientation} of another orientation")

    iop = np.mean([f.iop for f in frames], axis=0)
    r = iop[:3] / np.linalg.norm(iop[:3])
    c = iop[3:] / np.linalg.norm(iop[3:])
    if abs(float(r @ c)) > 1e-3:
        rep.issues.append(f"row/column cosines not orthogonal (dot={r @ c:.4f})")
    c = c - (r @ c) * r
    c /= np.linalg.norm(c)
    n = np.cross(r, c)
    rep.orientation, rep.obliquity_deg = orientation_category(n)

    ps = np.array([f.pixel_spacing for f in frames])
    if np.max(np.abs(ps - ps[0])) > 1e-3:
        rep.issues.append("pixel spacing differs between frames; using the median")
    dr, dc = np.median(ps, axis=0)
    rep.pixel_spacing = (float(dr), float(dc))
    rep.rows, rep.cols = main_shape

    # Sort along the normal.
    ipps = np.array([f.ipp for f in frames])
    d = ipps @ n
    order = np.argsort(d, kind="stable")
    frames = [frames[o] for o in order]
    ipps, d = ipps[order], d[order]

    # Duplicates (same position): keep the first.
    keep_idx = [0]
    for t in range(1, len(d)):
        if d[t] - d[keep_idx[-1]] > 1e-2:
            keep_idx.append(t)
    rep.duplicates_dropped = len(d) - len(keep_idx)
    if rep.duplicates_dropped:
        rep.issues.append(f"dropped {rep.duplicates_dropped} duplicate-position frames")
    frames = [frames[t] for t in keep_idx]
    ipps, d = ipps[keep_idx], d[keep_idx]
    if len(frames) < 2:
        raise ValueError("fewer than 2 distinct slice positions")

    gaps = np.diff(d)
    g = float(np.median(gaps))
    rep.slice_spacing, rep.gap_min, rep.gap_max = g, float(gaps.min()), float(gaps.max())
    rep.gaps_uniform = bool(np.max(np.abs(gaps - g)) <= max(gap_rel_tol * g, gap_abs_tol))

    thk = [f.slice_thickness for f in frames if f.slice_thickness]
    rep.slice_thickness = float(np.median(thk)) if thk else None

    # Gantry tilt: in-plane drift of the origin per mm along the normal.
    inplane = (ipps - ipps[0]) - np.outer(d - d[0], n)
    drift = np.linalg.norm(inplane[-1]) / max(d[-1] - d[0], 1e-6)
    rep.tilt_deg = float(np.degrees(np.arctan(drift)))
    if rep.tilt_deg > tilt_tol_deg:
        rep.issues.append(f"gantry tilt {rep.tilt_deg:.2f} deg (handled by the sheared affine)")

    stack = np.stack([f.pixels for f in frames]).astype(np.float32)   # (K, rows, cols)

    if not rep.gaps_uniform:
        # Interpolate slices onto uniform positions (also fills missing slices).
        rep.gaps_resampled = True
        rep.issues.append(f"non-uniform gaps ({rep.gap_min:.3f}-{rep.gap_max:.3f} mm), "
                          f"resampled to {g:.3f} mm")
        new_d = d[0] + g * np.arange(int(np.floor((d[-1] - d[0]) / g + 1e-6)) + 1)
        pos = np.interp(new_d, d, np.arange(len(d)))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(d) - 1)
        w = (pos - lo).astype(np.float32)[:, None, None]
        stack = stack[lo] * (1 - w) + stack[hi] * w
        ipps = np.stack([np.interp(new_d, d, ipps[:, a]) for a in range(3)], axis=1)
        d = new_d

    k_count = stack.shape[0]
    step = (ipps[-1] - ipps[0]) / (k_count - 1)
    affine = np.eye(4)
    affine[:3, 0] = r * dc
    affine[:3, 1] = c * dr
    affine[:3, 2] = step
    affine[:3, 3] = ipps[0]
    rep.determinant = float(np.linalg.det(affine[:3, :3]))
    if rep.determinant <= 0:
        rep.issues.append("affine determinant is not positive (mirrored)")
    rep.n_slices = k_count

    frame_map = {(f.sop_uid, f.frame_index): f for f in series.frames}
    return Volume(stack, affine), frame_map, rep


# ---------------------------------------------------------------------------
# Reorientation and resampling
# ---------------------------------------------------------------------------

def axial_lps_affine(origin_lps: Sequence[float], spacing_xyz: Sequence[float]) -> np.ndarray:
    """Axis-aligned affine: i -> +x (Left), j -> +y (Posterior), k -> +z (Superior)."""
    a = np.diag([*map(float, spacing_xyz), 1.0])
    a[:3, 3] = np.asarray(origin_lps, float)
    return a


def box_grid(box_min_lps: Sequence[float], size_mm: Sequence[float], spacing_xyz: Sequence[float]):
    """Affine and (K, J, I) shape of an axial grid whose voxel centres tile a physical box."""
    size = np.asarray(size_mm, float)
    sp = np.asarray(spacing_xyz, float)
    n_ijk = np.maximum(1, np.round(size / sp).astype(int))
    origin = np.asarray(box_min_lps, float) + sp / 2.0
    return axial_lps_affine(origin, sp), (int(n_ijk[2]), int(n_ijk[1]), int(n_ijk[0]))


def _kji(m4: np.ndarray) -> np.ndarray:
    """Convert an (i, j, k) homogeneous transform to array (k, j, i) order."""
    p = np.eye(4)[[2, 1, 0, 3]]
    return p @ m4 @ p


def resample_to_grid(
    vol: Volume,
    target_affine: np.ndarray,
    target_shape_kji: Tuple[int, int, int],
    *,
    order: int = 1,
    cval: float = 0.0,
    out_dtype=np.float32,
) -> Volume:
    """Resample `vol` onto a target grid (any orientation) with trilinear (order=1) or nearest (0)."""
    m = _kji(np.linalg.inv(vol.affine) @ target_affine)       # target index -> source index
    src = vol.array
    if order == 0:
        out = ndimage.affine_transform(
            src, m[:3, :3], offset=m[:3, 3], output_shape=target_shape_kji,
            order=0, mode="constant", cval=cval, prefilter=False,
        ).astype(out_dtype)
    else:
        out = ndimage.affine_transform(
            src.astype(np.float32, copy=False), m[:3, :3], offset=m[:3, 3],
            output_shape=target_shape_kji, order=order, mode="constant", cval=cval,
            prefilter=False,
        ).astype(out_dtype)
    return Volume(out, target_affine.copy())


def reorient_axial(vol: Volume, spacing_xyz: Sequence[float] = (1.0, 1.0, 1.0),
                   *, order: int = 1, cval: float = 0.0) -> Volume:
    """Resample a whole volume onto an axial LPS grid covering its bounding box."""
    lo, hi = vol.bounds_lps()
    sp = np.asarray(spacing_xyz, float)
    size = hi - lo + sp
    aff, shape = box_grid(lo - sp / 2, size, sp)
    return resample_to_grid(vol, aff, shape, order=order, cval=cval)


# ---------------------------------------------------------------------------
# Cross-check against SimpleITK
# ---------------------------------------------------------------------------

def sitk_volume(series_dir: str) -> Volume:
    """Read a single-frame series with SimpleITK's ImageSeriesReader (reference implementation)."""
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(str(series_dir))
    reader.SetFileNames(names)
    img = reader.Execute()
    arr = sitk.GetArrayFromImage(img).astype(np.float32)        # (k, j, i)
    direction = np.array(img.GetDirection()).reshape(3, 3)      # columns = axis directions
    aff = np.eye(4)
    aff[:3, :3] = direction * np.array(img.GetSpacing())[None, :]
    aff[:3, 3] = img.GetOrigin()
    return Volume(arr, aff)


def compare_volumes_physical(a: Volume, b: Volume, spacing=(1.0, 1.0, 1.0)) -> Dict[str, float]:
    """Resample both onto the same axial grid and compare (robust to slice order and direction)."""
    ra = reorient_axial(a, spacing)
    rb = resample_to_grid(b, ra.affine, ra.array.shape)
    inner = (slice(2, -2),) * 3
    diff = np.abs(ra.array[inner] - rb.array[inner])
    scale = float(np.abs(ra.array).max() or 1.0)
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()), "rel_max": float(diff.max() / scale)}
