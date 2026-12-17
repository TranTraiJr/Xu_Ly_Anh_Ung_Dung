import os

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")


def psnr(pred, gt):
    return peak_signal_noise_ratio(gt, pred, data_range=1.0)


def ssim(pred, gt):
    return structural_similarity(gt, pred, data_range=1.0, channel_axis=2)


class LPIPSMetric:
    """Learned perceptual distance (lower is better).

    The AlexNet backbone is loaded from weights/alexnet_features.pth, the
    linear calibration layers ship with the lpips package, so nothing is
    downloaded at run time.
    """

    def __init__(self, device="cpu"):
        import lpips
        self.device = device
        fn = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False)
        feats = torch.load(os.path.join(WEIGHTS_DIR, "alexnet_features.pth"), map_location="cpu")
        # lpips splits alexnet.features into slice1..slice5 but keeps the
        # original layer index as the module name
        own = {}
        for name, _ in fn.net.named_parameters():
            _, idx, kind = name.split(".")
            own[name] = feats[f"{idx}.{kind}"]
        fn.net.load_state_dict(own, strict=True)
        self.fn = fn.to(device).eval()

    @torch.no_grad()
    def __call__(self, pred, gt):
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float().to(self.device) * 2 - 1
        return self.fn(t(pred), t(gt)).item()

    @torch.no_grad()
    def batch(self, pred, gt):
        """pred, gt: torch tensors in [0,1], NCHW, already on device."""
        return self.fn(pred * 2 - 1, gt * 2 - 1).mean().item()


def brightness_stats(img):
    """Mean brightness and RMS contrast of the gray image."""
    gray = img.mean(axis=2)
    return float(gray.mean()), float(gray.std())


def levels(img):
    """1st and 99th percentile of luminance: where the blacks and whites sit."""
    y = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return float(np.percentile(y, 1)), float(np.percentile(y, 99))


def colorfulness(img):
    """Hasler & Suesstrunk (2003) colorfulness, higher = more saturated."""
    r, g, b = img[..., 0] * 255, img[..., 1] * 255, img[..., 2] * 255
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def entropy(img):
    gray = np.clip(img.mean(axis=2) * 255, 0, 255).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def psnr_gt_mean(pred, gt):
    """PSNR after scaling the prediction so its mean brightness equals the
    ground truth's. Removes the global brightness error (the "right" exposure
    of the reference is not unique) and keeps color / structure / noise errors."""
    k = gt.mean() / max(float(pred.mean()), 1e-6)
    return psnr(np.clip(pred * k, 0, 1).astype(np.float32), gt)
