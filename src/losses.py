"""Loss functions.

Non-reference losses follow Zero-DCE: spatial consistency, exposure control,
color constancy and illumination smoothness. On top of that we add a
supervised term (L1 + SSIM) because LOL provides paired ground truth.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialConsistencyLoss(nn.Module):
    def __init__(self, patch=4):
        super().__init__()
        self.pool = nn.AvgPool2d(patch)
        # difference with left, right, up, down neighbours
        k = torch.zeros(4, 1, 3, 3)
        k[0, 0, 1, 0], k[0, 0, 1, 1] = -1, 1
        k[1, 0, 1, 2], k[1, 0, 1, 1] = -1, 1
        k[2, 0, 0, 1], k[2, 0, 1, 1] = -1, 1
        k[3, 0, 2, 1], k[3, 0, 1, 1] = -1, 1
        self.register_buffer("kernel", k)

    def forward(self, enh, org):
        org = self.pool(org.mean(1, keepdim=True))
        enh = self.pool(enh.mean(1, keepdim=True))
        d_org = F.conv2d(org, self.kernel, padding=1)
        d_enh = F.conv2d(enh, self.kernel, padding=1)
        return ((d_org - d_enh) ** 2).sum(1).mean()


class ExposureLoss(nn.Module):
    def __init__(self, patch=16, level=0.6):
        super().__init__()
        self.pool = nn.AvgPool2d(patch)
        self.level = level

    def forward(self, enh):
        m = self.pool(enh.mean(1, keepdim=True))
        return ((m - self.level) ** 2).mean()


class ColorConstancyLoss(nn.Module):
    def forward(self, enh):
        r, g, b = enh.mean((2, 3)).split(1, dim=1)
        d = (r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2
        return d.mean()


class IlluminationSmoothLoss(nn.Module):
    """Total variation on the curve parameter maps."""

    def forward(self, A):
        h_tv = (A[:, :, 1:, :] - A[:, :, :-1, :]).pow(2).mean()
        w_tv = (A[:, :, :, 1:] - A[:, :, :, :-1]).pow(2).mean()
        return h_tv + w_tv


def _gaussian_window(size=11, sigma=1.5, channels=3, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(channels, 1, size, size).contiguous()


def ssim_torch(x, y, size=11, sigma=1.5):
    c = x.shape[1]
    w = _gaussian_window(size, sigma, c, x.device)
    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return s.mean()


class TotalLoss(nn.Module):
    """Weighted sum of all terms. Set a weight to 0 to disable a term
    (that is how the ablation study is run)."""

    def __init__(self, w_spa=1.0, w_exp=10.0, w_col=5.0, w_tv=200.0,
                 w_l1=0.0, w_ssim=0.0, exp_level=0.6):
        super().__init__()
        self.w = dict(spa=w_spa, exp=w_exp, col=w_col, tv=w_tv, l1=w_l1, ssim=w_ssim)
        self.spa = SpatialConsistencyLoss()
        self.exp = ExposureLoss(level=exp_level)
        self.col = ColorConstancyLoss()
        self.tv = IlluminationSmoothLoss()

    def forward(self, enh, low, A, gt=None):
        terms = {}
        if self.w["spa"] > 0:
            terms["spa"] = self.spa(enh, low)
        if self.w["exp"] > 0:
            terms["exp"] = self.exp(enh)
        if self.w["col"] > 0:
            terms["col"] = self.col(enh)
        if self.w["tv"] > 0:
            terms["tv"] = self.tv(A)
        if gt is not None and self.w["l1"] > 0:
            terms["l1"] = F.l1_loss(enh, gt)
        if gt is not None and self.w["ssim"] > 0:
            terms["ssim"] = 1 - ssim_torch(enh, gt)

        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: v.item() for k, v in terms.items()}
