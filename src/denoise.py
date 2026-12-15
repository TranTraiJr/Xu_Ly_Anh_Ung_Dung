"""Post-processing denoising.

Brightening a dark image multiplies the sensor noise too, and the noise is
amplified the most where the image was brightened the most. So instead of
denoising the whole image uniformly we blend the denoised result back with a
weight map computed from the local gain (gain-guided denoising).
"""
import cv2
import numpy as np


def _u8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def nlm(img, h=10, h_color=10, template=7, search=21):
    out = cv2.fastNlMeansDenoisingColored(_u8(img), None, h, h_color, template, search)
    return out.astype(np.float32) / 255.0


def bilateral(img, d=9, sigma_color=50, sigma_space=7):
    out = cv2.bilateralFilter(_u8(img), d, sigma_color, sigma_space)
    return out.astype(np.float32) / 255.0


def gain_weight(enhanced, low, g_ref=4.0, blur=5):
    """Weight from the local amplification factor g = I_enh / I_low.

    If a pixel was brightened g times, its noise std is also scaled ~g times.
    w = clip(log g / log g_ref, 0, 1): no denoising where g <= 1 (untouched
    regions), full denoising where g >= g_ref.
    """
    y_low = cv2.GaussianBlur(low.mean(axis=2), (0, 0), blur)
    y_enh = cv2.GaussianBlur(enhanced.mean(axis=2), (0, 0), blur)
    g = (y_enh + 1e-3) / (y_low + 1e-3)
    w = np.clip(np.log(g) / np.log(g_ref), 0, 1)
    return w[..., None].astype(np.float32)


def guided_denoise(enhanced, low, method="nlm", strength=10, g_ref=4.0, uniform=False):
    if method == "nlm":
        den = nlm(enhanced, h=strength, h_color=strength)
    elif method == "bilateral":
        den = bilateral(enhanced, sigma_color=strength * 5)
    else:
        raise ValueError(method)
    if uniform:
        return den
    w = gain_weight(enhanced, low, g_ref)
    return w * den + (1 - w) * enhanced
