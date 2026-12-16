"""Train DCE-Net on LOL.

    python train_dce.py --config configs/ours.yaml
    python train_dce.py --config configs/zerodce.yaml --set epochs=5 name=debug
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets import LOLDataset
from src.losses import TotalLoss
from src.metrics import psnr, ssim
from src.models.dce_net import DCENet, count_params
from src.utils import ensure_dir, get_device, load_config, set_seed


def evaluate(model, loader, device):
    model.eval()
    ps, ss = [], []
    with torch.no_grad():
        for low, high, _ in loader:
            out, _ = model(low.to(device))
            out = out[0].permute(1, 2, 0).cpu().numpy()
            gt = high[0].permute(1, 2, 0).numpy()
            ps.append(psnr(out, gt))
            ss.append(ssim(out, gt))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. epochs=10")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    name = cfg["name"]
    out_dir = ensure_dir(os.path.join(cfg.get("out_dir", "checkpoints"), name))
    print(f"[{name}] device={device}")

    train_set = LOLDataset(cfg["data_root"], "train", crop=cfg["crop"], val_ratio=cfg["val_ratio"])
    val_set = LOLDataset(cfg["data_root"], "val", val_ratio=cfg["val_ratio"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg.get("workers", 2), drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    print(f"train={len(train_set)} val={len(val_set)}")

    model = DCENet(n_iter=cfg["n_iter"]).to(device)
    print(f"params={count_params(model)}")
    criterion = TotalLoss(**cfg["loss"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01)
    use_gt = cfg["loss"].get("w_l1", 0) > 0 or cfg["loss"].get("w_ssim", 0) > 0

    log_path = os.path.join(out_dir, "log.csv")
    best = -1
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "val_psnr", "val_ssim", "lr", "time"])

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        losses = []
        pbar = tqdm(train_loader, desc=f"ep {epoch}", leave=False)
        for low, high, _ in pbar:
            low, high = low.to(device), high.to(device)
            enh, A = model(low)
            loss, parts = criterion(enh, low, A, high if use_gt else None)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()

        vp, vs = evaluate(model, val_loader, device)
        dt = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        print(f"ep {epoch:3d} loss {np.mean(losses):.4f} val PSNR {vp:.2f} SSIM {vs:.4f} ({dt:.0f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, np.mean(losses), vp, vs, lr, dt])

        state = {"model": model.state_dict(), "n_iter": cfg["n_iter"], "epoch": epoch, "cfg": cfg}
        torch.save(state, os.path.join(out_dir, "last.pth"))
        if vp > best:
            best = vp
            torch.save(state, os.path.join(out_dir, "best.pth"))

    print(f"done, best val PSNR {best:.2f} -> {out_dir}/best.pth")


if __name__ == "__main__":
    main()
