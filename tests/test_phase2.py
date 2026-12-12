"""dataset, model, losses, TTA."""

import numpy as np
import pandas as pd
import pytest
import torch

from aneurysm.cache import write_cache
from aneurysm.checks import run_all
from aneurysm.constants import LABEL_COLS, LR_PERM
from aneurysm.dataset import AneurysmCacheDataset, DataConfig, make_input, position_indices
from aneurysm.losses import LossConfig, MultiTaskLoss, focal_loss
from aneurysm.model import AneurysmNetV2, ModelConfig
from aneurysm.preprocess import PreprocessConfig, preprocess_series
from aneurysm.tta import predict_probs

from conftest import TEST_SPEC

LMCA, RMCA = LABEL_COLS.index("Left Middle Cerebral Artery"), LABEL_COLS.index("Right Middle Cerebral Artery")


@pytest.fixture(scope="module")
def cache_dir(ct_masked, tmp_path_factory):
    d = str(tmp_path_factory.mktemp("cache"))
    res = preprocess_series(ct_masked.series_dir, ct_masked.uid, TEST_SPEC, records=ct_masked.records,
                            mask_path=ct_masked.mask_path, cfg=PreprocessConfig(n4=False))
    write_cache(d, res, TEST_SPEC, run_all(res, len(ct_masked.records)))
    return d


@pytest.fixture(scope="module")
def frame(ct_masked):
    row = {"SeriesInstanceUID": ct_masked.uid, "Modality": ct_masked.modality}
    row.update({c: int(v) for c, v in zip(LABEL_COLS, ct_masked.labels)})
    return pd.DataFrame([row])


def test_positions_cover_the_stack():
    p = position_indices(100, 2)
    assert len(p) == 50 and p[0] >= 0 and p[-1] <= 99 and np.all(np.diff(p) == 2)


def test_dataset_item_shapes_and_targets(cache_dir, frame):
    cfg = DataConfig(cache_dir=cache_dir, image_size=128, augment=False)
    item = AneurysmCacheDataset(frame, cfg, train=False)[0]
    P = TEST_SPEC.shape_kji[0] // 2
    assert item["x"].shape == (P, 3, 128, 128)
    assert item["seg"].shape == (13, P, 32, 32) and item["hm"].shape == (P, 32, 32)
    assert item["has_seg"] and item["has_hm"] and item["subtype"] == 0
    assert item["meta"].tolist() == [1.0, 0.0]
    assert 0.3 < float(item["x"].std()) < 3.0
    assert float(item["hm"].max()) > 0.4                       # the localizer's Gaussian is sampled
    assert item["seg"].sum() > 0                               # real vessel labels inside the crop


def test_flip_moves_heatmap_mask_and_labels_together(cache_dir, frame):
    cfg = DataConfig(cache_dir=cache_dir, image_size=128, augment=True,
                     aug=dict(p_flip=1.0, p_affine=0.0, p_intensity=0.0, p_noise=0.0))
    ds = AneurysmCacheDataset(frame, cfg, train=True)
    a = AneurysmCacheDataset(frame, DataConfig(cache_dir=cache_dir, image_size=128, augment=False), train=False)[0]
    b = ds[0]
    assert b["flipped"]
    torch.testing.assert_close(b["labels"], a["labels"][LR_PERM])
    torch.testing.assert_close(b["x"], a["x"].flip(-1))
    torch.testing.assert_close(b["hm"], a["hm"].flip(-1), atol=1e-4, rtol=0)
    seg_a, seg_b = a["seg"].numpy(), b["seg"].numpy()
    # Nearest-neighbour resizing (crop width -> 128 here) is not exactly mirror-symmetric, so a
    # handful of edge cells may differ by one pixel; at native resolution there is no resize.
    expect = np.stack([seg_a[LR_PERM[c]][..., ::-1] for c in range(13)])
    assert (seg_b != expect).mean() < 1e-3
    assert int(seg_b.sum()) == pytest.approx(int(expect.sum()), rel=0.05)


def test_augmented_heatmap_tracks_point(cache_dir, frame):
    cfg = DataConfig(cache_dir=cache_dir, image_size=128, augment=True,
                     aug=dict(p_flip=0.0, p_affine=1.0, max_angle=15, p_intensity=0.0, p_noise=0.0))
    ds = AneurysmCacheDataset(frame, cfg, train=True, seed=5)
    item = ds[0]
    hm = item["hm"].numpy()
    x = item["x"].numpy()[:, 1]
    p, j, i = np.unravel_index(np.argmax(hm), hm.shape)
    # contrast (> ~150 HU) under the heatmap peak after the same transform, within one cell
    from aneurysm.dataset import INPUT_MEAN, INPUT_STD
    patch = x[max(p - 1, 0): p + 2, max(j - 1, 0) * 4: j * 4 + 8, max(i - 1, 0) * 4: i * 4 + 8]
    assert patch.max() > (250 / 600 - INPUT_MEAN) / INPUT_STD


def test_make_input_channels_for_windows_and_single_slice():
    img = np.random.default_rng(0).integers(0, 255, (20, 64, 64), dtype=np.uint8)
    x, pos = make_input(img, "CT", DataConfig(image_size=64, ct_windows=("vessel", "soft", "wide")))
    assert x.shape == (10, 9, 64, 64)
    x1, _ = make_input(img, "CT", DataConfig(image_size=64, context=0))
    assert x1.shape == (10, 1, 64, 64)


def _tiny(**kw):
    return AneurysmNetV2(ModelConfig(backbone="resnet18", pretrained=False, in_chans=3, chunk_size=4,
                                     channels_last=False, **kw))


def test_model_forward_backward_shapes():
    torch.manual_seed(0)
    m = _tiny()
    B, P, H = 2, 6, 64
    x = torch.randn(B, P, 3, H, H)
    meta = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    out = m(x, meta)
    assert out["cls_logits"].shape == (B, 14)
    assert out["seg_logits"].shape == (B, 13, P, 16, 16)
    assert out["hm_logits"].shape == (B, P, 16, 16)
    assert out["subtype_logits"].shape == (B, 4)
    batch = {"labels": torch.zeros(B, 14), "seg": torch.zeros(B, 13, P, 16, 16), "has_seg": torch.tensor([True, False]),
             "hm": torch.zeros(B, P, 16, 16), "has_hm": torch.tensor([True, True]), "subtype": torch.tensor([0, -1])}
    loss, parts = MultiTaskLoss(LossConfig())(out, batch)
    assert set(parts) == {"cls", "seg", "hm", "subtype", "total"} and torch.isfinite(loss)
    loss.backward()
    assert m.backbone.conv1.weight.grad is not None


def test_ablation_switches():
    m = _tiny(use_seg_head=False, use_heatmap_head=False, use_subtype_head=False, pool="avg")
    out = m(torch.randn(1, 4, 3, 64, 64), torch.tensor([[1.0, 0.0]]))
    assert out["seg_logits"] is None and out["hm_logits"] is None and out["subtype_logits"] is None


def test_heatmap_gate_is_residual():
    """A heatmap of zeros leaves features unchanged (f * (1 + 0)), never zeroes them."""
    m = _tiny().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        m.hm_head.weight.zero_()
        m.hm_head.bias.fill_(-1e4)                         # sigmoid(-1e4) = 0
        m.cfg.heatmap_gate = True
        gated, _, _ = m._slice_pass(x)
        m.cfg.heatmap_gate = False
        plain, _, _ = m._slice_pass(x)
    torch.testing.assert_close(gated, plain)


def test_focal_loss_class_balance():
    z = torch.zeros(4)
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])
    l = focal_loss(z, y, alpha=0.75, gamma=0.0)
    assert float(l) == pytest.approx(float(np.log(2)) * (0.75 + 0.75 + 0.25 + 0.25) / 4, rel=1e-5)


def test_tta_swaps_sides_back():
    class LeftDetector(torch.nn.Module):
        """Says 'left MCA' when the right half of the columns (patient left) is bright."""
        def forward(self, x, meta):
            W = x.shape[-1]
            left = x[..., W // 2:].mean(dim=(1, 2, 3, 4))
            right = x[..., : W // 2].mean(dim=(1, 2, 3, 4))
            logits = torch.full((x.shape[0], 14), -5.0)
            logits[:, LMCA] = 10 * (left - right)
            logits[:, RMCA] = 10 * (right - left)
            return {"cls_logits": logits}
    x = torch.zeros(1, 2, 3, 8, 8)
    x[..., 4:] = 1.0                                      # bright on patient left
    p = predict_probs(LeftDetector(), x, torch.zeros(1, 2), ("none", "lr"))
    assert p[0, LMCA] > 0.99 and p[0, RMCA] < 0.01      # both views agree after swapping back
    assert sorted(LR_PERM) == list(range(14))


def test_heatmap_loss_does_not_reward_an_empty_map():
    """With ~0.01% positive cells, predicting zero everywhere must still cost a lot."""
    from aneurysm.losses import heatmap_loss
    target = torch.zeros(1, 40, 80, 80)
    target[0, 20, 40, 40] = 1.0
    target[0, 20, 40, 41] = target[0, 20, 41, 40] = 0.6
    empty = torch.full_like(target, -8.0)
    right = torch.logit(target.clamp(3e-4, 1 - 3e-4))                       # the BCE optimum
    assert float(heatmap_loss(empty, target)) > float(heatmap_loss(right, target)) + 3.0
    assert float(heatmap_loss(empty, torch.zeros_like(target))) < 0.01      # negatives: background only


def test_centernet_heatmap_loss_punishes_firing_off_the_peak():
    """Firing on a 'vessel' 10 cells away costs far more than firing at the aneurysm itself."""
    from aneurysm.losses import centernet_heatmap_loss
    target = torch.zeros(1, 20, 40, 40)
    target[0, 10, 20, 20] = 0.9
    target[0, 10, 20, 21] = target[0, 10, 21, 20] = 0.5
    base = torch.full_like(target, -6.0)
    at_peak = base.clone(); at_peak[0, 10, 20, 20] = 4.0
    off_peak = base.clone(); off_peak[0, 10, 20, 30] = 4.0; off_peak[0, 10, 30, 20] = 4.0
    l_at, l_off = float(centernet_heatmap_loss(at_peak, target)), float(centernet_heatmap_loss(off_peak, target))
    assert l_at < 0.1 and l_off > 10 * l_at
    assert float(centernet_heatmap_loss(base, torch.zeros_like(target))) < 0.01      # quiet negative


def test_heatmap_readout():
    from aneurysm.tta import readout_probs
    out = {"cls_logits": torch.zeros(2, 14), "hm_logits": torch.full((2, 3, 4, 4), -10.0)}
    out["hm_logits"][0, 1, 2, 2] = 10.0                     # series 0 has a confident peak
    p = readout_probs(out, "heatmap")
    assert p[0, -1] > 0.99 and p[1, -1] < 0.01              # presence = heatmap peak
    assert torch.allclose(p[0, :13], torch.full((13,), 0.5), atol=1e-3)   # 0.5 x ~1
    assert torch.all(p[1, :13] < 0.01)
    assert torch.equal(readout_probs(out, "classifier"), torch.sigmoid(out["cls_logits"]))
