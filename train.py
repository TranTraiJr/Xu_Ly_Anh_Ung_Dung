"""Train the Retinex-guided U-Net.

    python train.py --config configs/v2_lolv1.yaml
    python train.py --config configs/v2_lolv1.yaml --set iters=500 val_every=250 name=smoke
    python train.py --config configs/v2_lolv1.yaml --resume checkpoints/v2_lolv1/last.pth

Iteration based (not epoch based) so runs on different datasets are easy to
compare. Keeps an EMA copy of the weights, which is what gets evaluated.
Checkpoint selection: score = PSNR - 20 * LPIPS on the validation set, so a
blurry "average" output with high PSNR does not win.
"""
import argparse
import copy
import csv
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets import PairDataset
from src.losses import RestorationLoss
from src.metrics import LPIPSMetric, psnr, ssim
from src.utils import build_model, ensure_dir, get_device, load_config, set_seed


@torch.no_grad()
def validate(model, loader, device, lp):
    model.eval()
    ps, ss, ls = [], [], []
    for low, high, _ in loader:
        low, high = low.to(device), high.to(device)
        out, _ = model(low)
        ls.append(lp.batch(out, high))
        o = out[0].permute(1, 2, 0).cpu().numpy()
        g = high[0].permute(1, 2, 0).cpu().numpy()
        ps.append(psnr(o, g))
        ss.append(ssim(o, g))
    return float(np.mean(ps)), float(np.mean(ss)), float(np.mean(ls))


def lr_at(it, cfg):
    warm = cfg.get("warmup", 1000)
    if it < warm:
        return cfg["lr"] * (it + 1) / warm
    t = (it - warm) / max(1, cfg["iters"] - warm)
    return cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    out_dir = ensure_dir(os.path.join(cfg.get("out_dir", "checkpoints"), cfg["name"]))
    print(f"[{cfg['name']}] device={device}", flush=True)

    train_set = PairDataset(cfg["train_roots"], "train", crop=cfg["crop"], val_ratio=cfg["val_ratio"],
                            cache=cfg.get("cache", False), p_identity=cfg.get("p_identity", 0.0),
                            exposure=cfg.get("exposure"))
    val_set = PairDataset(cfg["train_roots"], "val", val_ratio=cfg["val_ratio"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=cfg.get("workers", 4), pin_memory=device.type == "cuda",
                              persistent_workers=cfg.get("workers", 4) > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    print(f"train={len(train_set)} val={len(val_set)}", flush=True)

    model = build_model(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad = False
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params}", flush=True)

    criterion = RestorationLoss(**cfg["loss"]).to(device)
    # use every GPU for the forward pass (Kaggle gives 2x T4)
    fwd = torch.nn.DataParallel(model) if device.type == "cuda" and torch.cuda.device_count() > 1 else model
    if fwd is not model:
        print(f"DataParallel on {torch.cuda.device_count()} GPUs", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.99),
                            weight_decay=cfg.get("weight_decay", 1e-4))
    use_amp = device.type == "cuda" and cfg.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lp = LPIPSMetric(device)

    it, best = 0, -1e9
    log_path = os.path.join(out_dir, "log.csv")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        it, best = ck["iter"], ck.get("best", best)
        print(f"resumed at iter {it}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "loss", "val_psnr", "val_ssim", "val_lpips", "score", "lr", "sec"])

    ema_decay = cfg.get("ema", 0.999)
    t0, run_loss = time.time(), []
    model.train()
    while it < cfg["iters"]:
        for low, high, _ in train_loader:
            if it >= cfg["iters"]:
                break
            low, high = low.to(device, non_blocking=True), high.to(device, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(it, cfg)
            with torch.autocast("cuda", enabled=use_amp):
                out, L = fwd(low)
            loss, _ = criterion(out.float(), high, None if L is None else L.float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                d = min(ema_decay, (1 + it) / (10 + it))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            run_loss.append(loss.item())
            it += 1

            if it % cfg.get("log_every", 200) == 0:
                print(f"it {it} loss {np.mean(run_loss[-200:]):.4f} lr {lr_at(it, cfg):.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)

            if it % cfg["val_every"] == 0 or it == cfg["iters"]:
                vp, vs, vl = validate(ema, val_loader, device, lp)
                score = vp - 20 * vl
                dt = time.time() - t0
                print(f"== it {it} val PSNR {vp:.2f} SSIM {vs:.4f} LPIPS {vl:.4f} score {score:.2f}", flush=True)
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([it, np.mean(run_loss), vp, vs, vl, score, lr_at(it, cfg), dt])
                run_loss = []
                state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "iter": it, "best": max(best, score), "cfg": cfg}
                torch.save(state, os.path.join(out_dir, "last.pth"))
                if score > best:
                    best = score
                    torch.save({"ema": ema.state_dict(), "model": ema.state_dict(), "iter": it, "cfg": cfg,
                                "val": {"psnr": vp, "ssim": vs, "lpips": vl}},
                               os.path.join(out_dir, "best.pth"))
                model.train()

    print(f"done, best score {best:.2f} -> {out_dir}/best.pth", flush=True)


if __name__ == "__main__":
    main()
