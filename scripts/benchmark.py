"""Hardware budget: measure before committing.

Times training steps and records peak GPU memory at several input sizes, then
estimates hours per fold. Uses random inputs of the real shape, so it needs no
cache.

    python scripts/benchmark.py --sizes 256 320 384 --steps 50 --train-series 3500
"""

from __future__ import annotations

import argparse
import json
import os
import time

import _common  # noqa: F401
import torch

from aneurysm.losses import LossConfig, MultiTaskLoss
from aneurysm.model import AneurysmNetV2, ModelConfig


def bench(size: int, args, device) -> dict:
    cfg = ModelConfig(backbone=args.backbone, pretrained=False, in_chans=3, chunk_size=args.chunk)
    model = AneurysmNetV2(cfg).to(device)
    if device.type == "cuda":
        model.backbone.to(memory_format=torch.channels_last)
        torch.cuda.reset_peak_memory_stats()
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    loss_fn = MultiTaskLoss(LossConfig()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    B, P, q = args.batch_size, args.positions, size // 4
    batch = {
        "x": torch.randn(B, P, 3, size, size, device=device),
        "meta": torch.tensor([[1.0, 0.0]] * B, device=device),
        "labels": (torch.rand(B, 14, device=device) > 0.9).float(),
        "seg": (torch.rand(B, 13, P, q, q, device=device) > 0.99).to(torch.uint8),
        "has_seg": torch.ones(B, dtype=torch.bool, device=device),
        "hm": torch.rand(B, P, q, q, device=device) * 0.01,
        "has_hm": torch.ones(B, dtype=torch.bool, device=device),
        "subtype": torch.zeros(B, dtype=torch.long, device=device),
    }
    amp = device.type == "cuda"
    model.train()
    times = []
    for step in range(args.warmup + args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(batch["x"], batch["meta"])
        loss, _ = loss_fn(out, batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step >= args.warmup:
            times.append(time.perf_counter() - t0)
    sec = sum(times) / len(times)
    steps_per_epoch = args.train_series / B
    row = {"image_size": size, "sec_per_step": sec, "batch_size": B, "positions": P,
           "est_hours_per_epoch": sec * steps_per_epoch / 3600,
           "est_hours_per_fold": sec * steps_per_epoch * args.epochs / 3600 * 1.15}   # +15% for validation
    if device.type == "cuda":
        row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(row))
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 320, 384])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--positions", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--backbone", default="efficientnet_b3")
    ap.add_argument("--train-series", type=int, default=3500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default="reports/benchmark.json")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("warning: no GPU; timings are CPU timings and say nothing about the 4090")
    rows = [bench(s, args, device) for s in args.sizes]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"device": str(device), "rows": rows, "args": vars(args)}, f, indent=1)
    from aneurysm.viz import plot_benchmark
    note = None if device.type == "cuda" else "CPU timings: not representative of the RTX 4090."
    print(plot_benchmark(rows, os.path.join(args.figures, "benchmark.png"), note=note))


if __name__ == "__main__":
    main()
