"""Retinex-guided U-Net for low-light enhancement.

Pipeline
    1. Illumination prior  L0 = max_c I            (same as LIME)
    2. Smooth it and let a small CNN refine it within x0.5 .. x2
    3. Retinex estimate      R0 = I / L             (bright but noisy, wrong colors)
    4. U-Net takes [I, R0, L] and predicts a per-pixel, per-channel log-gain
       g and a residual r:
           out = R0 * exp(g) + r
       Brightness changes are multiplicative (keeps the ratio between R, G, B
       so colors do not turn gray), r removes noise and fixes details. At
       init g = r = 0, so training starts from the classical Retinex result.

With use_prior=False the model is a plain residual U-Net on the input
(used for the ablation study).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // r, 1), nn.ReLU(inplace=True),
            nn.Conv2d(ch // r, ch, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
            ChannelAttention(ch),
        )

    def forward(self, x):
        return x + self.body(x)


def stage(ch, n):
    return nn.Sequential(*[ResBlock(ch) for _ in range(n)])


class IlluminationNet(nn.Module):
    def __init__(self, nf=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, nf, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, 1, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        L0 = x.max(dim=1, keepdim=True)[0]
        # smooth prior: local max (so I / L stays <= 1) then local average
        Lp = F.avg_pool2d(F.max_pool2d(L0, 8, ceil_mode=True), 3, 1, 1, count_include_pad=False)
        Lp = F.interpolate(Lp, size=(h, w), mode="bilinear", align_corners=False)
        # learned correction, bounded to x0.5 .. x2 of the prior so the branch
        # cannot drift away from a real illumination estimate
        xs = F.avg_pool2d(torch.cat([x, L0], 1), 8, ceil_mode=True)
        dL = F.interpolate(self.net(xs), size=(h, w), mode="bilinear", align_corners=False)
        return (Lp * torch.exp(0.7 * torch.tanh(dL))).clamp(0.02, 1.0)


class RetinexUNet(nn.Module):
    def __init__(self, nf=32, blocks=(2, 2, 2), mid_blocks=2, use_prior=True):
        super().__init__()
        self.use_prior = use_prior
        in_ch = 7 if use_prior else 3
        if use_prior:
            self.illum = IlluminationNet()

        self.head = nn.Conv2d(in_ch, nf, 3, 1, 1)
        self.enc1 = stage(nf, blocks[0])
        self.down1 = nn.Conv2d(nf, nf * 2, 4, 2, 1)
        self.enc2 = stage(nf * 2, blocks[1])
        self.down2 = nn.Conv2d(nf * 2, nf * 4, 4, 2, 1)
        self.enc3 = stage(nf * 4, blocks[2])
        self.down3 = nn.Conv2d(nf * 4, nf * 8, 4, 2, 1)
        self.mid = stage(nf * 8, mid_blocks)

        self.up3 = nn.Conv2d(nf * 8, nf * 4, 3, 1, 1)
        self.fuse3 = nn.Conv2d(nf * 8, nf * 4, 1)
        self.dec3 = stage(nf * 4, blocks[2])
        self.up2 = nn.Conv2d(nf * 4, nf * 2, 3, 1, 1)
        self.fuse2 = nn.Conv2d(nf * 4, nf * 2, 1)
        self.dec2 = stage(nf * 2, blocks[1])
        self.up1 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.fuse1 = nn.Conv2d(nf * 2, nf, 1)
        self.dec1 = stage(nf, blocks[0])
        # 3 channels log-gain (multiplicative, keeps color ratios) + 3 channels residual
        self.tail = nn.Conv2d(nf, 6, 3, 1, 1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    @staticmethod
    def _up(x, conv, ref):
        x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return conv(x)

    def forward(self, x):
        if self.use_prior:
            L = self.illum(x)
            base = (x / L).clamp(0, 1)
            feat_in = torch.cat([x, base, L], 1)
        else:
            # no illumination branch; return the raw prior only so the output
            # format is the same (needed by DataParallel), it gets no gradient
            L = x.max(dim=1, keepdim=True)[0].detach()
            base = x
            feat_in = x

        # pad to a multiple of 8 so arbitrary image sizes work
        h, w = x.shape[-2:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:
            feat_in = F.pad(feat_in, (0, pw, 0, ph), mode="reflect")

        e1 = self.enc1(self.head(feat_in))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        m = self.mid(self.down3(e3))
        d3 = self.dec3(self.fuse3(torch.cat([self._up(m, self.up3, e3), e3], 1)))
        d2 = self.dec2(self.fuse2(torch.cat([self._up(d3, self.up2, e2), e2], 1)))
        d1 = self.dec1(self.fuse1(torch.cat([self._up(d2, self.up1, e1), e1], 1)))
        g, res = self.tail(d1)[..., :h, :w].chunk(2, dim=1)

        out = (base * torch.exp(g) + res).clamp(0, 1)
        return out, L
