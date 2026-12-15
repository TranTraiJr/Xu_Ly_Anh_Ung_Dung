"""Traditional (non-learning) enhancement baselines.

All functions take / return float32 RGB images in [0, 1].
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _to_u8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def gamma_correction(img, gamma=0.4):
    return np.power(img, gamma)


def histogram_equalization(img):
    """Global HE on the V channel of HSV (keeps hue unchanged)."""
    hsv = cv2.cvtColor(_to_u8(img), cv2.COLOR_RGB2HSV)
    hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0


def clahe(img, clip=2.0, grid=8):
    """Contrast Limited Adaptive HE on the L channel of Lab."""
    lab = cv2.cvtColor(_to_u8(img), cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


# ---------------------------------------------------------------- LIME
# Guo et al., "LIME: Low-light Image Enhancement via Illumination Map
# Estimation", TIP 2017. Retinex model I = R * T, we estimate T and get
# R = I / T. Refinement uses the exact solver with strategy-III weights.

def _diff_ops(h, w):
    n = h * w
    # forward differences with circular boundary, like the paper's FFT version
    ex = np.ones(n)
    Dx = sparse.spdiags([-ex, ex], [0, 1], n, n).tolil()
    Dy = sparse.spdiags([-ex, ex], [0, w], n, n).tolil()
    for r in range(h):  # no wrap across rows
        Dx[r * w + w - 1, :] = 0
    for c in range(w):
        Dy[(h - 1) * w + c, :] = 0
    return Dx.tocsr(), Dy.tocsr()


def _lime_weights(T_hat, sigma=2.0, eps=1e-3):
    gx = np.zeros_like(T_hat)
    gy = np.zeros_like(T_hat)
    gx[:, :-1] = T_hat[:, 1:] - T_hat[:, :-1]
    gy[:-1, :] = T_hat[1:, :] - T_hat[:-1, :]
    ksize = int(2 * round(3 * sigma) + 1)
    gauss_x = cv2.GaussianBlur(gx, (ksize, ksize), sigma)
    gauss_y = cv2.GaussianBlur(gy, (ksize, ksize), sigma)
    norm = cv2.GaussianBlur(np.ones_like(T_hat), (ksize, ksize), sigma)
    wx = norm / (np.abs(gauss_x) + eps)
    wy = norm / (np.abs(gauss_y) + eps)
    return wx, wy


def refine_illumination(T_hat, alpha=0.15, sigma=2.0, max_side=400):
    """Solve  min_T ||T - T_hat||^2 + alpha * sum_d W_d (D_d T)^2.

    Solved on a downscaled map for speed, then upsampled.
    """
    H, W = T_hat.shape
    s = min(1.0, max_side / max(H, W))
    t = cv2.resize(T_hat, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else T_hat
    h, w = t.shape
    wx, wy = _lime_weights(t, sigma)
    Dx, Dy = _diff_ops(h, w)
    Wx = sparse.diags(wx.ravel())
    Wy = sparse.diags(wy.ravel())
    A = sparse.identity(h * w) + alpha * (Dx.T @ Wx @ Dx + Dy.T @ Wy @ Dy)
    T = spsolve(A.tocsc(), t.ravel()).reshape(h, w)
    if s < 1:
        T = cv2.resize(T.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(T, 1e-3, 1).astype(np.float32)


def lime(img, alpha=0.15, gamma=0.8, sigma=2.0, return_map=False):
    T_hat = img.max(axis=2)
    T = refine_illumination(T_hat, alpha, sigma)
    T = np.power(T, gamma)
    out = np.clip(img / np.maximum(T, 1e-3)[..., None], 0, 1).astype(np.float32)
    return (out, T) if return_map else out


METHODS = {
    "gamma": gamma_correction,
    "he": histogram_equalization,
    "clahe": clahe,
    "lime": lime,
}
