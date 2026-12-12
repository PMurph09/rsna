"""Geometry, crop, normalization, labels, masks, splits, cache and checks."""

import os

import numpy as np
import pytest

from aneurysm.cache import load_arrays, read_meta, verify_entry, write_cache
from aneurysm.checks import blocking_failures, run_all
from aneurysm.constants import LABEL_COLS, SEGMENTATION_LABEL_MAPPING
from aneurysm.crop import CropSpec, coverage, find_head, fit_crop_spec
from aneurysm.dicom_io import read_series
from aneurysm.geometry import (build_volume, compare_volumes_physical, patient_to_voxel,
                               pixel_to_patient, reorient_axial, voxel_to_patient)
from aneurysm.inventory import inventory_series
from aneurysm.localizers import downsample_points, gaussian_heatmap, heatmap_planes, localizer_to_lps
from aneurysm.normalize import ct_to_uint8, mr_window01, uint8_to_hu
from aneurysm.preprocess import PreprocessConfig, preprocess_series
from aneurysm.segmentation import align_mask_to_image, image_path_for_mask, load_nifti_lps, remap_labels
from aneurysm.checks import point_vessel_distances

from conftest import TEST_SPEC

NO_N4 = PreprocessConfig(n4=False)
REAL = ["ct_masked", "mra", "mr_multiframe"]


def _local_max(arr, ijk, radius_vox=2):
    i, j, k = np.round(ijk).astype(int)
    r = radius_vox
    return float(arr[max(k - r, 0):k + r + 1, max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1].max())


# --- geometry -------------------------------------------------------------------

def test_pixel_to_patient_round_trip():
    iop = [1, 0, 0, 0, 1, 0]
    p = pixel_to_patient(10, 20, [-100, -50, 30], iop, [0.5, 0.25])      # row 0.5 mm, column 0.25 mm
    np.testing.assert_allclose(p, [-100 + 10 * 0.25, -50 + 20 * 0.5, 30])
    aff = np.diag([0.25, 0.5, 2.0, 1.0])
    aff[:3, 3] = [-100, -50, 30]
    np.testing.assert_allclose(patient_to_voxel(p, aff), [10, 20, 0])


@pytest.mark.parametrize("name", REAL)
def test_localizers_land_on_bright_vessel_and_volume_is_right_handed(name, request):
    """CTA contrast and TOF flow make aneurysms bright: every localizer must sit on bright signal."""
    t = request.getfixturevalue(name)
    s = read_series(t.series_dir)
    vol, fmap, rep = build_volume(s)
    assert rep.determinant > 0
    lo, hi = np.percentile(vol.array, [50, 99.5])
    for rec in t.records:
        ijk = patient_to_voxel(localizer_to_lps(rec, fmap), vol.affine)
        assert np.all(ijk >= -0.5) and np.all(ijk <= np.array(vol.shape_ijk) - 0.5)
        peak = _local_max(vol.array, ijk)
        assert peak > lo + 0.4 * (hi - lo), (rec.location, peak, lo, hi)


def _mask_on(series):
    vol, fmap, _ = build_volume(read_series(series.series_dir))
    nimg = load_nifti_lps(image_path_for_mask(series.mask_path), dtype=np.float32)
    on_img, rec = align_mask_to_image(load_nifti_lps(series.mask_path), vol, nimg)
    return vol, fmap, on_img, rec


def test_localizer_sits_near_its_labelled_artery(ct_masked):
    """The vessel label map and the localizer agree through two independent routes."""
    vol, fmap, on_img, rec = _mask_on(ct_masked)
    lab = remap_labels(on_img.array)
    for r in ct_masked.records:
        ijk = patient_to_voxel(localizer_to_lps(r, fmap), vol.affine)
        d = point_vessel_distances(ijk[None], lab, vol.spacing_ijk)[0]
        assert d <= 6.0, (r.location, d)


def test_non_axial_series_reoriented_to_axial(non_axial):
    vol, _, rep = build_volume(read_series(non_axial.series_dir))
    assert rep.orientation in ("coronal", "sagittal")
    ax = reorient_axial(vol, (1.0, 1.0, 1.0), cval=float(vol.array.min()))
    assert np.allclose(ax.affine[:3, :3], np.eye(3))
    lo, hi = vol.bounds_lps()
    np.testing.assert_allclose(ax.bounds_lps()[0], lo, atol=1.0)


def test_cross_check_with_simpleitk(ct_masked):
    pytest.importorskip("SimpleITK")
    from aneurysm.geometry import sitk_volume
    ours, _, _ = build_volume(read_series(ct_masked.series_dir))
    ref = sitk_volume(ct_masked.series_dir)
    np.testing.assert_allclose(ours.spacing_ijk, ref.spacing_ijk, atol=1e-3)
    np.testing.assert_allclose(ours.bounds_lps()[0], ref.bounds_lps()[0], atol=1e-2)
    diff = compare_volumes_physical(ours, ref, (2.0, 2.0, 2.0))
    assert diff["mean_abs"] < 1.0


# --- crop ---------------------------------------------------------------------------

def test_head_box_and_anchor(ct_masked):
    vol, _, _ = build_volume(read_series(ct_masked.series_dir))
    info, _, mask = find_head(vol, "CT")
    size = info.hi - info.lo
    assert 120 < size[0] < 220 and 140 < size[1] < 260            # a human head, not the table
    assert mask.sum() > 0


def test_fit_crop_spec_reaches_coverage(rng):
    pts = rng.normal([0, -5, -80], [12, 15, 14], (2000, 3))
    spec, stats = fit_crop_spec(pts, target_coverage=0.995)
    assert spec.coverage >= 0.995
    assert stats["coverage_with_margin"] >= 0.995
    assert all(s >= m for s, m in zip(spec.size_mm, (120, 120, 100)))
    spec2 = CropSpec(spec.size_mm, spec.offset_mm)
    assert coverage(spec2, pts) == pytest.approx(spec.coverage)


def test_crop_spec_round_trip(tmp_path):
    p = str(tmp_path / "spec.json")
    TEST_SPEC.save(p)
    assert CropSpec.load(p) == TEST_SPEC
    sx, sy, sz = TEST_SPEC.size_mm
    assert TEST_SPEC.shape_kji == (round(sz / 1.0), round(sy / 0.75), round(sx / 0.75))


# --- full preprocessing ----------------------------------------------------------------

@pytest.mark.parametrize("name", REAL)
def test_preprocess_places_localizers_in_the_crop(name, request):
    t = request.getfixturevalue(name)
    res = preprocess_series(t.series_dir, t.uid, TEST_SPEC, records=t.records, cfg=NO_N4)
    assert res.image.shape == TEST_SPEC.shape_kji
    assert len(res.points_ijk) == len(t.records) and not res.point_errors
    K, J, I = res.image.shape
    for (i, j, k), lps in zip(res.points_ijk, res.points_lps):
        np.testing.assert_allclose(voxel_to_patient([[i, j, k]], res.affine)[0], lps, atol=1e-6)
        assert 0 <= i < I and 0 <= j < J and 0 <= k < K
    # heatmap peak at a point (1/4 in-plane)
    hm = res.heatmap.astype(np.float32)
    kk, jj, ii = np.unravel_index(np.argmax(hm), hm.shape)
    q = downsample_points(res.points_ijk, 4)
    assert np.min(np.abs(q - [ii, jj, kk]).max(1)) <= 1
    checks = run_all(res, expected_points=len(t.records))
    assert not blocking_failures(checks), blocking_failures(checks)


def test_n4_and_zscore_for_mr(mra):
    pytest.importorskip("SimpleITK")
    res = preprocess_series(mra.series_dir, mra.uid, TEST_SPEC, cfg=PreprocessConfig(n4=True))
    assert res.image.dtype == np.float16
    assert not any("N4 failed" in s for s in res.geometry.issues)
    u = mr_window01(res.image)
    assert 0 <= u.min() and u.max() <= 1


def test_ct_uint8_round_trip():
    hu = np.array([-1000, -100, 0, 400, 900, 2000], np.float32)
    back = uint8_to_hu(ct_to_uint8(hu))
    np.testing.assert_allclose(back[1:5], hu[1:5], atol=2.0)
    assert back[0] == pytest.approx(-100) and back[-1] == pytest.approx(900)


# --- labels and masks -----------------------------------------------------------------------

def test_remap_follows_dataset_csv_order():
    nifti = np.array(list(SEGMENTATION_LABEL_MAPPING))
    out = remap_labels(nifti)
    for n, o in zip(nifti, out):
        assert o - 1 == SEGMENTATION_LABEL_MAPPING[n]
    assert LABEL_COLS[remap_labels(np.array([10]))[0] - 1] == "Left Middle Cerebral Artery"


def test_mask_placed_by_matching_its_image(ct_masked):
    vol, _, on_img, rec = _mask_on(ct_masked)
    assert rec.route.startswith("grid:") and rec.corr_grid > 0.99      # voxel-exact match
    assert vol.array[on_img.array > 0].mean() > 150                   # contrast-filled arteries (HU)


def test_misoriented_image_is_detected(ct_masked):
    """A left/right flipped label map + image pair no longer matches exactly: caught, and undone."""
    from aneurysm.geometry import Volume
    vol, _, _ = build_volume(read_series(ct_masked.series_dir))
    nimg = load_nifti_lps(image_path_for_mask(ct_masked.mask_path), dtype=np.float32)
    mask = load_nifti_lps(ct_masked.mask_path)
    _, good = align_mask_to_image(mask, vol, nimg)
    flip = lambda v: Volume(np.ascontiguousarray(v.array[:, :, ::-1]), v.affine)
    _, rec = align_mask_to_image(flip(mask), vol, flip(nimg))
    assert rec.route.startswith("grid:") and rec.best_grid_transform != good.best_grid_transform
    assert rec.corr_grid > 0.99


def test_gaussian_heatmap_peak_and_sigma():
    hm = gaussian_heatmap(np.array([[10.0, 12.0, 5.0]]), (11, 25, 25), (1.0, 1.0, 1.0), sigma_mm=2.0)
    assert hm[5, 12, 10] == pytest.approx(1.0)
    assert hm[5, 12, 12] == pytest.approx(np.exp(-4 / 8), rel=1e-5)
    planes = heatmap_planes(np.array([[10.0, 12.0, 5.0]]), [5.0, 7.0], (25, 25), (1, 1, 1), 2.0)
    # the 3D map is truncated at 3 sigma (values < 0.011); the planes are not
    np.testing.assert_allclose(planes[0], hm[5], atol=0.012)
    np.testing.assert_allclose(planes[1], hm[7], atol=0.012)
    assert planes[0][12, 10] == pytest.approx(1.0)


def test_downsample_points_cell_centres():
    q = downsample_points(np.array([[1.5, 5.5, 3.0]]), 4)
    np.testing.assert_allclose(q, [[0.0, 1.0, 3.0]])


# --- inventory, splits, cache -----------------------------------------------------------------

def test_inventory_decisions(ct_masked, mr_multiframe):
    r = inventory_series(ct_masked.series_dir, ct_masked.uid)
    assert r["decision"] in ("keep", "fix") and r["n_failed"] == 0
    r = inventory_series(mr_multiframe.series_dir, mr_multiframe.uid)
    assert r["multiframe_files"] == 1 and r["mf_fallback_matches_shared"]
    assert "split multi-frame file" in r["reason"]


def test_cache_round_trip_and_hash(ct_masked, tmp_path):
    res = preprocess_series(ct_masked.series_dir, ct_masked.uid, TEST_SPEC, records=ct_masked.records,
                            mask_path=ct_masked.mask_path, cfg=NO_N4)
    cache = str(tmp_path / "cache")
    uid = ct_masked.uid
    write_cache(cache, res, TEST_SPEC, run_all(res, len(ct_masked.records)))
    m = read_meta(cache, uid)
    a = load_arrays(cache, uid)
    np.testing.assert_array_equal(a["image"], res.image)
    np.testing.assert_array_equal(a["vessel"], res.vessel)
    np.testing.assert_allclose(m["points_ijk"], res.points_ijk)
    assert all(verify_entry(cache, uid, TEST_SPEC).values())
    img = np.load(os.path.join(cache, uid, "image.npy"))
    img[0, 0, 0] ^= 1
    np.save(os.path.join(cache, uid, "image.npy"), img)
    assert not verify_entry(cache, uid)["hash_ok"]
    # the localizers sit within a few mm of the cropped vessel labels
    d = point_vessel_distances(res.points_ijk, res.vessel, np.linalg.norm(res.affine[:3, :3], axis=0))
    assert np.all(d <= 6.0), d


# --- data quirks found in the release ---------------------------------------------------------

BOGUS_RESCALE_CT = "1.2.826.0.1.3680043.8.498.10843288560910004558081082597234683103"   # slope 10, icpt -10240
PADDED_BOGUS_CT = "1.2.826.0.1.3680043.8.498.88470921398186621059437334583794632704"    # same, -10240 padding
BLANK_TOP_CT = "1.2.826.0.1.3680043.8.498.70243202242722756546202582478829903758"       # zero slices + noise slice
HU_WITH_ICPT_CT = "1.2.826.0.1.3680043.8.498.25749566243799256459250628035160239847"    # SITE_07: HU + icpt -1024
MIXED_VOTE_CT = "1.2.826.0.1.3680043.8.498.57801812352381826359139772986642310003"      # SITE_13: some frames no air


def _release_series(uid):
    from conftest import DATA_DIR, HAVE_DATA
    d = os.path.join(DATA_DIR, "series", uid)
    if not HAVE_DATA or not os.path.isdir(d):
        pytest.skip("release not available")
    return d


@pytest.mark.parametrize("uid", [BOGUS_RESCALE_CT, PADDED_BOGUS_CT, HU_WITH_ICPT_CT, MIXED_VOTE_CT])
def test_bogus_ct_rescale_is_ignored(uid):
    s = read_series(_release_series(uid))
    assert s.geometry_sources.get("rescale_ignored") == len(s.frames)
    vol, _, _ = build_volume(s)
    lo, mid, hi = np.percentile(vol.array, [1, 50, 99.5])
    assert -1024 <= lo < -900 and -1100 < mid < 100 and 500 < hi < 3100   # air, then contrast/bone in HU
    tissue = vol.array[(vol.array > -100) & (vol.array < 100)]
    assert tissue.size > 0.1 * vol.array.size and 0 < np.median(tissue) < 60   # brain at ~+30 HU, every slice


def test_blank_and_garbage_frames_are_dropped():
    s = read_series(_release_series(BLANK_TOP_CT))
    vol, _, rep = build_volume(s)
    assert rep.frames_dropped_implausible + rep.frames_dropped_other_orientation == 14   # 12 blank, 1 noise, 1 reformat
    assert all(sl.std() > 0 and np.percentile(sl, 99) < 5000 for sl in vol.array)
