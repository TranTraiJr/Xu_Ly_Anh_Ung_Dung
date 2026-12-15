import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred, gt):
    return peak_signal_noise_ratio(gt, pred, data_range=1.0)


def ssim(pred, gt):
    return structural_similarity(gt, pred, data_range=1.0, channel_axis=2)


class LPIPSMetric:
    """Learned perceptual distance (lower is better). Lazy-loaded since it
    downloads AlexNet weights on first use."""

    def __init__(self, device="cpu"):
        import lpips
        self.device = device
        self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, pred, gt):
        t = lambda x: torch.from_numpy(x.transpose(2, 0, 1))[None].float().to(self.device) * 2 - 1
        return self.fn(t(pred), t(gt)).item()


def brightness_stats(img):
    """Simple no-reference stats: mean brightness and RMS contrast."""
    gray = img.mean(axis=2)
    return float(gray.mean()), float(gray.std())


def entropy(img):
    gray = np.clip(img.mean(axis=2) * 255, 0, 255).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
