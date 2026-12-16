"""Loss functions.

Non-reference losses follow Zero-DCE: spatial consistency, exposure control,
color constancy and illumination smoothness. On top of that we add a
supervised term (L1 + SSIM) because LOL provides paired ground truth.
"""
import os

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


def _gaussian_1d(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def _blur(x, g):
    # separable gaussian: one horizontal and one vertical 1D pass
    c, k = x.shape[1], g.numel()
    gh = g.view(1, 1, 1, k).expand(c, 1, 1, k)
    gv = g.view(1, 1, k, 1).expand(c, 1, k, 1)
    x = F.conv2d(x, gh, padding=(0, k // 2), groups=c)
    return F.conv2d(x, gv, padding=(k // 2, 0), groups=c)


def ssim_torch(x, y, size=11, sigma=1.5):
    g = _gaussian_1d(size, sigma, x.device)
    mu_x, mu_y = _blur(x, g), _blur(y, g)
    sxx = _blur(x * x, g) - mu_x ** 2
    syy = _blur(y * y, g) - mu_y ** 2
    sxy = _blur(x * y, g) - mu_x * mu_y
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


# ---------------------------------------------------------------------------
# Losses for the Retinex-guided U-Net (supervised restoration)
# ---------------------------------------------------------------------------
WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")


def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((x - y) ** 2 + eps ** 2).mean()


class VGGPerceptual(nn.Module):
    """L1 distance between VGG16 features (relu1_2, relu2_2, relu3_3).

    Weights are loaded from weights/vgg16_relu3_3.pth (first 16 layers of the
    ImageNet VGG16) so no download is needed at train time.
    """

    def __init__(self, layer_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        from torchvision.models import vgg16
        feats = vgg16(weights=None).features[:16]
        feats.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, "vgg16_relu3_3.pth"), map_location="cpu"))
        self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16]])
        for p in self.parameters():
            p.requires_grad = False
        self.lw = layer_weights
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        loss = 0
        for w, s in zip(self.lw, self.slices):
            x, y = s(x), s(y)
            loss = loss + w * F.l1_loss(x, y)
        return loss


def color_angle_loss(x, y, eps=1e-6):
    """1 - cos(angle) between RGB vectors per pixel: penalises hue/saturation
    errors independently of brightness."""
    cos = (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1) + eps)
    return (1 - cos.clamp(-1, 1)).mean()


def luminance_stats_loss(x, y, patch=32):
    """Match local mean and std of luminance: keeps blacks black, whites white
    and local contrast close to the ground truth."""
    wts = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    lx, ly = (x * wts).sum(1, keepdim=True), (y * wts).sum(1, keepdim=True)
    mx, my = F.avg_pool2d(lx, patch), F.avg_pool2d(ly, patch)
    sx = (F.avg_pool2d(lx ** 2, patch) - mx ** 2).clamp(min=0).add(1e-6).sqrt()
    sy = (F.avg_pool2d(ly ** 2, patch) - my ** 2).clamp(min=0).add(1e-6).sqrt()
    return F.l1_loss(mx, my) + F.l1_loss(sx, sy)


def chroma_loss(x, y):
    """L1 on the Cb, Cr channels (YCbCr): directly penalises washed out or
    over saturated colors, which the angle loss only sees indirectly."""
    def cbcr(t):
        r, g, b = t[:, 0], t[:, 1], t[:, 2]
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.stack([cb, cr], 1)
    return F.l1_loss(cbcr(x), cbcr(y))


def illumination_tv(L):
    if L is None:
        return None
    return (L[:, :, 1:] - L[:, :, :-1]).abs().mean() + (L[:, :, :, 1:] - L[:, :, :, :-1]).abs().mean()


class RestorationLoss(nn.Module):
    def __init__(self, w_char=1.0, w_ssim=0.5, w_vgg=0.1, w_angle=0.5, w_stat=0.5, w_tvL=0.01, w_chroma=0.0):
        super().__init__()
        self.w = dict(char=w_char, ssim=w_ssim, vgg=w_vgg, angle=w_angle, stat=w_stat, tvL=w_tvL,
                      chroma=w_chroma)
        self.vgg = VGGPerceptual() if w_vgg > 0 else None

    def forward(self, out, gt, L=None):
        t = {}
        if self.w["char"] > 0:
            t["char"] = charbonnier(out, gt)
        if self.w["ssim"] > 0:
            t["ssim"] = 1 - ssim_torch(out, gt)
        if self.vgg is not None:
            # VGG in half precision on GPU: ~3x faster on T4, accuracy is fine for a loss
            with torch.autocast("cuda", enabled=out.is_cuda):
                t["vgg"] = self.vgg(out, gt).float()
        if self.w["angle"] > 0:
            t["angle"] = color_angle_loss(out, gt)
        if self.w["stat"] > 0:
            t["stat"] = luminance_stats_loss(out, gt)
        if self.w["chroma"] > 0:
            t["chroma"] = chroma_loss(out, gt)
        if self.w["tvL"] > 0 and L is not None:
            t["tvL"] = illumination_tv(L)
        total = sum(self.w[k] * v for k, v in t.items())
        return total, {k: v.item() for k, v in t.items()}
