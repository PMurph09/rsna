"""Figures for checks, reviews and reports.

Style follows one system: categorical colours in a fixed slot order (never
cycled), a single y-axis per panel, thin marks, recessive grid, text in text
inks rather than series colours, and direct labels where there are few series.
Every function writes a PNG and returns its path.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from .constants import LR_PAIRS, SHORT_NAMES  # noqa: E402

# Reference palette (light mode).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
NEUTRAL = "#bdbdbd"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "font.size": 9, "lines.linewidth": 2.0,
    "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
})

# 13 vessel classes for overlays: categorical slots, then the same hues for the
# opposite side (left = slot, right = same slot; side is told apart by position).
VESSEL_COLORS = [SERIES[i % len(SERIES)] for i in range(13)]


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _note(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, ha="left", va="top", color=TEXT_2, fontsize=8)


def _end_label(ax, x, y, text, color_dot, dy: float = 0.0):
    ax.plot([x], [y], "o", color=color_dot, ms=5, mec=SURFACE, mew=1.5, zorder=5)
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                color=TEXT, fontsize=8)


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(history: dict, path: str, title: str = "Training history",
                         score_label: str = "Validation AUC", note: Optional[str] = None) -> str:
    """v1 format {train_losses, val_losses, val_aucs} or v2 format {history: [...]}."""
    if "history" in history:
        h = history["history"]
        ep = np.array([r["epoch"] for r in h]) + 1
        tr = np.array([r.get("train_total", r.get("train_cls", np.nan)) for r in h])
        va = None
        sc = np.array([r["val_score"] for r in h])
        score_label = "Validation competition score"
    else:
        tr = np.array(history["train_losses"])
        va = np.array(history["val_losses"])
        sc = np.array(history["val_aucs"])
        ep = np.arange(1, len(tr) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(ep, tr, color=SERIES[0])
    sep = 0.0
    if va is not None:
        # nudge the two end labels apart when the curves end close together
        span = np.nanmax(np.r_[tr, va]) - np.nanmin(np.r_[tr, va])
        sep = 6.0 if abs(tr[-1] - va[-1]) < 0.05 * span else 0.0
    _end_label(ax, ep[-1], tr[-1], "train", SERIES[0], dy=sep if (va is None or tr[-1] >= va[-1]) else -sep)
    if va is not None:
        ax.plot(ep, va, color=SERIES[1])
        _end_label(ax, ep[-1], va[-1], "validation", SERIES[1], dy=-sep if tr[-1] >= va[-1] else sep)
        spikes = np.where(va > np.median(va) * 1.3)[0]
        for s in spikes[:3]:
            ax.annotate(f"{va[s]:.2f}", (ep[s], va[s]), xytext=(4, 4), textcoords="offset points",
                        color=TEXT_2, fontsize=7)
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_xlim(ep[0] - 0.5, ep[-1] + 6)

    ax = axes[1]
    ax.plot(ep, sc, color=SERIES[0])
    b = int(np.nanargmax(sc))
    ax.plot([ep[b]], [sc[b]], "o", color=SERIES[0], ms=7, mec=SURFACE, mew=1.5)
    ax.annotate(f"best {sc[b]:.3f} (epoch {ep[b]})", (ep[b], sc[b]), xytext=(0, 10),
                textcoords="offset points", ha="center", color=TEXT, fontsize=8,
                bbox=dict(fc=SURFACE, ec="none", pad=1.5))
    ax.set_ylim(top=np.nanmax(sc) + 0.15 * (np.nanmax(sc) - min(np.nanmin(sc), 0.5)))
    ax.axhline(0.5, color=NEUTRAL, lw=1, ls="--")
    ax.annotate("chance", (ep[-1], 0.5), xytext=(4, 0), textcoords="offset points",
                va="center", color=TEXT_2, fontsize=7)
    ax.set_title(score_label)
    ax.set_xlabel("Epoch")
    ax.set_xlim(ep[0] - 0.5, ep[-1] + 4)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if note:
        _note(fig, note)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Geometry overlays
# ---------------------------------------------------------------------------

def _vessel_rgba(lab2d: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*lab2d.shape, 4), np.float32)
    for c in range(1, 14):
        m = lab2d == c
        if m.any():
            rgba[m] = (*matplotlib.colors.to_rgb(VESSEL_COLORS[c - 1]), 0.45)
    return rgba


def plot_overlays(image: np.ndarray, spacing_ijk: Sequence[float], points_ijk: np.ndarray, path: str,
                  vessel: Optional[np.ndarray] = None, title: str = "",
                  heatmap: Optional[np.ndarray] = None, vmin=None, vmax=None,
                  point_labels: Optional[List[str]] = None) -> str:
    """Axial, coronal and sagittal views through each localizer (Phase 1 review)."""
    img = np.asarray(image, np.float32)
    K, J, I = img.shape
    si, sj, sk = spacing_ijk
    pts = np.asarray(points_ijk, float).reshape(-1, 3)
    if len(pts) == 0:
        pts = np.array([[I / 2, J / 2, K / 2]])
        point_labels = ["(no localizer: centre)"]
    vmin = np.percentile(img, 1) if vmin is None else vmin
    vmax = np.percentile(img, 99.5) if vmax is None else vmax
    n = len(pts)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.8 * n), squeeze=False)
    for r, (i, j, k) in enumerate(pts):
        ii, jj, kk = (int(np.clip(round(v), 0, m - 1)) for v, m in ((i, I), (j, J), (k, K)))
        views = [
            ("Axial", img[kk], (0, I * si, J * sj, 0), (i * si, j * sj),
             vessel[kk] if vessel is not None else None, "patient left →", "posterior ↓"),
            ("Coronal", img[:, jj, :][::-1], (0, I * si, 0, K * sk), (i * si, k * sk),
             vessel[:, jj, :][::-1] if vessel is not None else None, "patient left →", "superior ↑"),
            ("Sagittal", img[:, :, ii][::-1], (0, J * sj, 0, K * sk), (j * sj, k * sk),
             vessel[:, :, ii][::-1] if vessel is not None else None, "posterior →", "superior ↑"),
        ]
        for c, (name, sl, ext, (px, py), vs, xl, yl) in enumerate(views):
            ax = axes[r, c]
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, extent=ext, interpolation="nearest")
            if vs is not None:
                ax.imshow(_vessel_rgba(vs), extent=ext, interpolation="nearest")
            ax.axhline(py, color=SERIES[3], lw=0.8, alpha=0.8)
            ax.axvline(px, color=SERIES[3], lw=0.8, alpha=0.8)
            ax.plot([px], [py], "o", ms=12, mfc="none", mec=SERIES[7], mew=1.8)
            ax.grid(False)
            ax.set_xlabel(f"mm, {xl}")
            ax.set_ylabel(f"mm, {yl}")
            lab = point_labels[r] if point_labels and r < len(point_labels) else f"point {r}"
            ax.set_title(f"{name} · {lab}", fontsize=9)
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_reorientation(acq: np.ndarray, acq_title: str, axial: np.ndarray, spacing_axial, path: str,
                       title: str = "Coronal acquisition reoriented to axial") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    axes[0].imshow(acq[acq.shape[0] // 2], cmap="gray")
    axes[0].set_title(acq_title)
    K, J, I = axial.shape
    si, sj, sk = spacing_axial
    axes[1].imshow(axial[K // 2], cmap="gray", extent=(0, I * si, J * sj, 0))
    axes[1].set_title("After reorientation: middle axial slice")
    axes[1].set_xlabel("mm, patient left →")
    axes[1].set_ylabel("mm, posterior ↓")
    for ax in axes:
        ax.grid(False)
    axes[0].set_xlabel("columns (acquisition)")
    axes[0].set_ylabel("rows (acquisition)")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Crop fitting and scale
# ---------------------------------------------------------------------------

def plot_crop_fit(rel_points: np.ndarray, size_mm, offset_mm, path: str, coverage: Optional[float] = None,
                  note: Optional[str] = None) -> str:
    """Localizers relative to the head anchor, with the fitted box, in three projections."""
    rel = np.asarray(rel_points, float).reshape(-1, 3)
    size, off = np.asarray(size_mm), np.asarray(offset_mm)
    proj = [(0, 1, "x: right ← → left (mm)", "y: anterior ← → posterior (mm)"),
            (0, 2, "x: right ← → left (mm)", "z: below vertex (mm)"),
            (1, 2, "y: anterior ← → posterior (mm)", "z: below vertex (mm)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (a, b, xl, yl) in zip(axes, proj):
        ax.scatter(rel[:, a], rel[:, b], s=10, color=SERIES[0], alpha=0.55, lw=0)
        lo = off - size / 2
        ax.add_patch(Rectangle((lo[a], lo[b]), size[a], size[b], fill=False, ec=SERIES[1], lw=2))
        ax.annotate(f"{size[a]:.0f} × {size[b]:.0f} mm box", (lo[a], lo[b] + size[b]),
                    xytext=(2, 4), textcoords="offset points", color=TEXT, fontsize=8)
        ax.plot([0], [0], "+", color=TEXT, ms=10, mew=1.5)
        ax.annotate("anchor", (0, 0), xytext=(4, -10), textcoords="offset points", color=TEXT_2, fontsize=8)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_aspect("equal", adjustable="datalim")
    t = "Localizers relative to the head box, and the fixed crop"
    if coverage is not None:
        t += f" · coverage {coverage * 100:.1f}% of {len(rel)} points"
    fig.suptitle(t, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_scale_comparison(v1_slice: np.ndarray, v1_point_xy, v2_slice: np.ndarray, v2_point_xy,
                          aneurysm_mm: float, v1_px_mm: float, v2_px_mm: float, path: str,
                          note: Optional[str] = None) -> str:
    """Same aneurysm as v1 sees it (whole head at 224) and as v2 sees it (fixed crop)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, sl, (x, y), name, pxmm in ((axes[0], v1_slice, v1_point_xy, "v1: whole slice → 224 × 224", v1_px_mm),
                                       (axes[1], v2_slice, v2_point_xy,
                                        f"v2: fixed crop → {v2_slice.shape[1]} × {v2_slice.shape[0]}", v2_px_mm)):
        ax.imshow(sl, cmap="gray")
        r = aneurysm_mm / pxmm
        ax.add_patch(plt.Circle((x, y), max(r * 2.2, 4), fill=False, ec=SERIES[1], lw=1.8))
        ax.set_title(f"{name}\n{aneurysm_mm:.0f} mm aneurysm ≈ {r:.1f} px across ({pxmm:.2f} mm/px)", fontsize=9)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Why the fixed physical crop", x=0.01, ha="left", color=TEXT, fontsize=12,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if note:
        _note(fig, note)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Augmentation, inputs and targets
# ---------------------------------------------------------------------------

def plot_flip_check(before: np.ndarray, after: np.ndarray, labels_before, labels_after,
                    vessel_before=None, vessel_after=None, path: str = "flip.png",
                    title: str = "Left/right flip") -> str:
    fig = plt.figure(figsize=(12, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1])
    for c, (img, ves, t) in enumerate(((before, vessel_before, "Original"),
                                       (after, vessel_after, "Left/right flip"))):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(img, cmap="gray")
        if ves is not None:
            ax.imshow(_vessel_rgba(ves))
        ax.set_title(t)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("patient right ← columns → patient left", color=TEXT_2)
    ax = fig.add_subplot(gs[0, 2])
    sided = [i for p in LR_PAIRS for i in p]
    y = np.arange(len(sided))
    lb = np.asarray(labels_before)[sided]
    la = np.asarray(labels_after)[sided]
    ax.barh(y + 0.2, lb, height=0.36, color=SERIES[0], label="original")
    ax.barh(y - 0.2, la, height=0.36, color=SERIES[1], label="after flip")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[i] for i in sided])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 1])
    ax.set_title("Sided labels swap with the image")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_25d_input(x: np.ndarray, position: int, path: str, channel_names: Optional[List[str]] = None,
                   title: str = "2.5D input: one position, three channels") -> str:
    """x: (P, C, H, W) normalized network input."""
    C = x.shape[1]
    names = channel_names or [f"channel {c}" for c in range(C)]
    fig, axes = plt.subplots(1, C + 1, figsize=(3.2 * (C + 1), 3.6))
    for c in range(C):
        axes[c].imshow(x[position, c], cmap="gray")
        axes[c].set_title(names[c], fontsize=9)
    rgb = x[position, :3].transpose(1, 2, 0) if C >= 3 else np.repeat(x[position, :1].transpose(1, 2, 0), 3, 2)
    rgb = (rgb - rgb.min()) / (np.ptp(rgb) + 1e-6)
    axes[C].imshow(rgb)
    axes[C].set_title("as the backbone's RGB", fontsize=9)
    for ax in axes:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


def plot_targets(image2d: np.ndarray, seg_q: Optional[np.ndarray], hm_q: Optional[np.ndarray], path: str,
                 title: str = "Auxiliary targets at ¼ resolution") -> str:
    """image2d (H, W); seg_q (13, h, w) one-hot; hm_q (h, w)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    axes[0].imshow(image2d, cmap="gray")
    axes[0].set_title(f"Input slice ({image2d.shape[1]} px)")
    if seg_q is not None:
        lab = np.zeros(seg_q.shape[1:], np.int16)
        for c in range(13):
            lab[seg_q[c] > 0] = c + 1
        axes[1].imshow(np.full(lab.shape, 0.96), cmap="gray", vmin=0, vmax=1)
        rgba = _vessel_rgba(lab)
        rgba[..., 3] = np.where(lab > 0, 1.0, 0.0)
        axes[1].imshow(rgba)
        present = [SHORT_NAMES[c] for c in range(13) if seg_q[c].any()]
        axes[1].set_title(f"Vessel target ({lab.shape[1]} px)\n" + ", ".join(present[:4]), fontsize=9)
    if hm_q is not None:
        cmap = ListedColormap(["#ffffff"] + SEQ_BLUE)
        im = axes[2].imshow(hm_q, cmap=cmap, vmin=0, vmax=1)
        axes[2].set_title(f"Aneurysm heatmap target (σ = 2 mm), max {hm_q.max():.2f}", fontsize=9)
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def plot_roc_pr(y: np.ndarray, p_by_run: Dict[str, np.ndarray], path: str, title: str = "Aneurysm present",
                note: Optional[str] = None) -> str:
    from sklearn.metrics import auc, precision_recall_curve, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for n, (name, p) in enumerate(list(p_by_run.items())[:3]):
        col = SERIES[n]
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=col, lw=2)
        a = auc(fpr, tpr)
        yk = 0.08 + 0.08 * (len(p_by_run) - 1 - n)
        axes[0].plot([0.62], [yk], "s", color=col, ms=7, transform=axes[0].transAxes)
        axes[0].text(0.65, yk, f"{name}  AUC {a:.3f}", transform=axes[0].transAxes, va="center",
                     color=TEXT, fontsize=8)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=col, lw=2, label=name)
    axes[0].plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("Sensitivity")
    axes[0].set_title("ROC")
    axes[1].axhline(np.mean(y), color=NEUTRAL, lw=1, ls="--")
    axes[1].annotate(f"prevalence {np.mean(y):.2f}", (1.0, np.mean(y)), xytext=(-4, 4),
                     textcoords="offset points", ha="right", color=TEXT_2, fontsize=7)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall")
    if len(p_by_run) > 1:
        axes[1].legend(loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_per_class_auc(aucs_by_run: Dict[str, Sequence[float]], path: str, title: str = "AUC per label",
                       note: Optional[str] = None) -> str:
    runs = list(aucs_by_run.items())[:3]
    n = len(runs)
    y = np.arange(14)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for r, (name, a) in enumerate(runs):
        a = np.asarray(a, float)
        ax.barh(y + (r - (n - 1) / 2) * h, np.nan_to_num(a - 0.5), left=0.5, height=h * 0.9,
                color=SERIES[r], label=name)
        if n == 1:
            for yi, v in zip(y, a):
                if np.isfinite(v):
                    ax.annotate(f"{v:.3f}", (v, yi), xytext=(3, 0), textcoords="offset points",
                                va="center", color=TEXT, fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(SHORT_NAMES)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC (bars start at chance, 0.5)")
    ax.axhline(12.5, color=GRID, lw=1)
    if n > 1:
        ax.legend(loc="lower right")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_subset_scores(subsets: Dict[str, Optional[dict]], path: str, metric: str = "competition_score",
                       title: str = "Score by subset", note: Optional[str] = None) -> str:
    names = [k for k, v in subsets.items() if v is not None]
    vals = [subsets[k][metric] for k in names]
    ns = [subsets[k]["n_series"] for k in names]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(names) + 1.4))
    y = np.arange(len(names))
    ax.barh(y, np.array(vals) - 0.5, left=0.5, color=SERIES[0], height=0.6)
    for yi, v, nn in zip(y, vals, ns):
        ax.annotate(f"{v:.3f}  (n={nn})", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.05)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(title, loc="left")
    fig.tight_layout()
    if note:
        _note(fig, note)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# Data overview
# ---------------------------------------------------------------------------

def plot_fold_balance(folds, path: str, note: Optional[str] = None) -> str:
    """Series per fold by modality, plus positive rate per fold."""
    mods = sorted(folds["Modality"].unique())[:4]
    fk = sorted(folds["fold"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bottom = np.zeros(len(fk))
    for m, mod in enumerate(mods):
        v = np.array([((folds["fold"] == f) & (folds["Modality"] == mod)).sum() for f in fk])
        axes[0].bar(fk, v, bottom=bottom, color=SERIES[m], width=0.6, label=mod,
                    edgecolor=SURFACE, linewidth=2)
        bottom += v
    axes[0].set_xticks(fk)
    axes[0].set_xticklabels(["holdout" if f < 0 else f"fold {f}" for f in fk])
    axes[0].set_title("Series per fold, by modality")
    axes[0].legend(ncol=min(4, len(mods)), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    rate = [folds.loc[folds["fold"] == f, "Aneurysm Present"].mean() for f in fk]
    axes[1].bar(fk, rate, color=SERIES[0], width=0.6)
    for f, r in zip(fk, rate):
        axes[1].annotate(f"{r:.3f}", (f, r), xytext=(0, 3), textcoords="offset points", ha="center",
                         color=TEXT, fontsize=8)
    axes[1].set_xticks(fk)
    axes[1].set_xticklabels(["holdout" if f < 0 else f"fold {f}" for f in fk])
    axes[1].set_title("Aneurysm-present rate per fold")
    axes[1].set_ylim(0, max(rate) * 1.25 + 1e-6)
    fig.tight_layout()
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_inventory(inv, path: str, note: Optional[str] = None) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    cnt = inv["orientation"].fillna("unreadable").value_counts()
    axes[0].bar(cnt.index, cnt.values, color=SERIES[0], width=0.6)
    for x, v in zip(cnt.index, cnt.values):
        axes[0].annotate(str(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                         color=TEXT, fontsize=8)
    axes[0].set_title("Acquisition orientation")
    sp = inv["slice_spacing"].dropna()
    axes[1].hist(sp, bins=np.linspace(0, max(3.0, sp.max() if len(sp) else 3), 31), color=SERIES[0],
                 edgecolor=SURFACE, linewidth=1)
    axes[1].axvline(2.0, color=NEUTRAL, ls="--", lw=1)
    axes[1].annotate("2 mm: thick-slice flag", (2.0, axes[1].get_ylim()[1] * 0.9), xytext=(4, 0),
                     textcoords="offset points", color=TEXT_2, fontsize=7)
    axes[1].set_title("Slice spacing from positions (mm)")
    dec = inv["decision"].value_counts().reindex(["keep", "fix", "exclude"]).fillna(0)
    axes[2].bar(dec.index, dec.values, color=SERIES[0], width=0.6)
    for x, v in zip(dec.index, dec.values):
        axes[2].annotate(str(int(v)), (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                         color=TEXT, fontsize=8)
    axes[2].set_title("Proposed decision")
    fig.tight_layout()
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_benchmark(rows: List[dict], path: str, note: Optional[str] = None) -> str:
    """rows: {image_size, sec_per_step, max_mem_gb, est_hours_per_fold}."""
    sizes = [r["image_size"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key, t, fmt in ((axes[0], "sec_per_step", "Seconds per training step", "{:.2f}"),
                            (axes[1], "max_mem_gb", "Peak GPU memory (GB)", "{:.1f}"),
                            (axes[2], "est_hours_per_fold", "Estimated hours per fold", "{:.1f}")):
        v = [r.get(key, np.nan) for r in rows]
        ax.bar([str(s) for s in sizes], v, color=SERIES[0], width=0.55)
        for x, y in zip([str(s) for s in sizes], v):
            if np.isfinite(y):
                ax.annotate(fmt.format(y), (x, y), xytext=(0, 3), textcoords="offset points",
                            ha="center", color=TEXT, fontsize=8)
        ax.set_title(t)
        ax.set_xlabel("Input pixels across the crop")
    if any("max_mem_gb" in r for r in rows):
        axes[1].axhline(24, color=NEUTRAL, ls="--", lw=1)
        axes[1].annotate("24 GB (RTX 4090)", (0, 24), xytext=(0, 3), textcoords="offset points",
                         color=TEXT_2, fontsize=7)
    fig.tight_layout()
    if note:
        _note(fig, note)
    return _save(fig, path)


def plot_architecture(path: str) -> str:
    """The v2 architecture as a diagram."""
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fill="#f3f7fd", edge=SERIES[0]):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec=edge, lw=1.4))
        ax.text(x + 0.18, y + h - 0.2, title, ha="left", va="top", color=TEXT, fontsize=9.5,
                fontweight="bold")
        ax.text(x + 0.18, y + h - 0.55, sub, ha="left", va="top", color=TEXT_2, fontsize=8, linespacing=1.5)

    def arrow(x1, y1, x2, y2, text="", tx=None, ty=None):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=TEXT_2, lw=1.2))
        if text:
            ax.text(tx if tx is not None else (x1 + x2) / 2, ty if ty is not None else (y1 + y2) / 2,
                    text, color=TEXT_2, fontsize=7.5, va="center", ha="center",
                    bbox=dict(fc=SURFACE, ec="none", pad=1.5))

    main_x, w, h, gap = 0.4, 5.4, 1.15, 0.45
    rows = [
        ("Fixed physical crop", "~120 × 120 × 100 mm box, 0.375 mm pixels, 1 mm slices\nreoriented to axial LPS, resampled"),
        ("2.5D slices", "slice −1 mm, 0, +1 mm as 3 channels\npositions every 2 mm → ~50 per volume"),
        ("2D backbone per slice", "pretrained EfficientNet, features_only, strides 4–32\nchunked + gradient checkpointing, bf16"),
        ("3D aggregation", "Conv3d + GroupNorm + SE (×2)\naverage ⊕ max pooling"),
        ("Classifier + metadata", "CT / MR flag from the DICOM Modality tag\n→ 14 scores (13 locations + present)"),
    ]
    ys = [8.4 - h - n * (h + gap) for n in range(len(rows))]
    for y, (t, s_) in zip(ys, rows):
        box(main_x, y, w, h, t, s_)
    for y1, y2 in zip(ys[:-1], ys[1:]):
        arrow(main_x + w / 2, y1, main_x + w / 2, y2 + h)
    aux_x, aw = 7.3, 4.8
    y_dec = ys[2] + 0.25
    box(aux_x, y_dec, aw, 1.75, "Auxiliary decoder (training)",
        "FPN-style, ¼ resolution (80 × 80 for 320 input, ~1.5 mm)\n• vessel segmentation: 13 arteries, Dice + BCE\n"
        "• aneurysm heatmap: Gaussian σ 2 mm at localizers", fill="#fff4ee", edge=SERIES[1])
    arrow(main_x + w, ys[2] + h * 0.7, aux_x, y_dec + 1.3, "multi-scale features", tx=6.55, ty=ys[2] + 1.25)
    arrow(aux_x, y_dec + 0.25, main_x + w, ys[3] + h * 0.6, "heatmap gate: f × (1 + a)", tx=6.55, ty=ys[3] + 1.05)
    box(aux_x, ys[4] + 0.2, aw, 1.15, "Subtype head (auxiliary)", "predicts CTA / MRA / T2 / T1 post\nfrom the image: not an input",
        fill="#eefaf6", edge=SERIES[2])
    arrow(main_x + w, ys[3] + 0.3, aux_x, ys[4] + 0.85)
    ax.text(0.4, 0.25, "Inputs are only what test-set DICOMs carry: no age, no sex, Modality is CT or MR.",
            color=TEXT_2, fontsize=8.5)
    ax.set_title("v2 architecture", loc="left", color=TEXT, fontsize=13, fontweight="bold")
    return _save(fig, path)
