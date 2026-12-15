import torch
import torch.nn as nn
import torch.nn.functional as F


class DCENet(nn.Module):
    """Deep Curve Estimation network (Guo et al., CVPR 2020).

    7 conv layers with symmetric skip connections. The last layer predicts
    n_iter curve-parameter maps A_n (3 channels each, range [-1, 1]).
    Enhancement is done by applying the quadratic curve
        LE(x) = x + a * x * (1 - x)
    n_iter times, pixel-wise.
    """

    def __init__(self, n_iter=8, nf=32):
        super().__init__()
        self.n_iter = n_iter
        conv = lambda cin, cout: nn.Conv2d(cin, cout, 3, 1, 1, bias=True)
        self.e1 = conv(3, nf)
        self.e2 = conv(nf, nf)
        self.e3 = conv(nf, nf)
        self.e4 = conv(nf, nf)
        self.e5 = conv(nf * 2, nf)
        self.e6 = conv(nf * 2, nf)
        self.e7 = conv(nf * 2, 3 * n_iter)

    def forward(self, x):
        x1 = F.relu(self.e1(x))
        x2 = F.relu(self.e2(x1))
        x3 = F.relu(self.e3(x2))
        x4 = F.relu(self.e4(x3))
        x5 = F.relu(self.e5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e6(torch.cat([x2, x5], 1)))
        A = torch.tanh(self.e7(torch.cat([x1, x6], 1)))

        out = x
        for a in torch.split(A, 3, dim=1):
            out = out + a * (out - out * out)
        return out.clamp(0, 1), A


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
