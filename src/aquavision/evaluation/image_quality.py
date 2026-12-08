"""Mesures RGB sur les mêmes pixels uint8 que les PNG exportés."""

import math

import cv2
import numpy as np
from scipy.ndimage import sobel
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity


def classic_restore(rgb, gray, clahe):
    means = rgb.mean(axis=(0, 1))
    gains = np.divide(means.mean(), means, out=np.ones_like(means),
                      where=means >= gray["min_channel_mean"])
    balanced = np.rint(rgb * gains.clip(gray["gain_min"], gray["gain_max"]))
    lab = cv2.cvtColor(balanced.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    equalizer = cv2.createCLAHE(clipLimit=clahe["clip_limit"], tileGridSize=tuple(clahe["grid"]))
    lab[:, :, 0] = equalizer.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def uciqe(rgb, config):
    """Yang–Sowmya, Lab D65 avec L*, a*, b* divisés uniformément par 100."""
    light, a, b = np.moveaxis(rgb2lab(rgb) / 100, -1, 0)
    chroma = np.hypot(a, b)
    norm = np.hypot(chroma, light)
    saturation = np.divide(chroma, norm, out=np.zeros_like(chroma), where=norm > 0)
    low, high = np.quantile(light, config["luminance_quantiles"])
    return float(np.dot(config["weights"], (chroma.std(), high - low, saturation.mean())))


def tiles(array, block=10):
    h, w = (dimension // block for dimension in array.shape[:2])
    trim = array[:h * block, :w * block]
    return trim.reshape(h, block, w, block, -1).transpose(0, 2, 1, 3, 4)


def uiqm(rgb, config):
    """Convention UIQM FUnIE-GAN (Michelson ordinaire, sans PLIP)."""
    image = rgb.astype(np.float64)
    r, g, b = np.moveaxis(image, -1, 0)
    opponent = np.stack(((r - g).ravel(), ((r + g) / 2 - b).ravel()))
    n = opponent.shape[1]
    trimmed = np.sort(opponent, axis=1)[:, math.ceil(0.1 * n) + 1:n - math.floor(0.1 * n)]
    center = trimmed.sum(axis=1) / (n - math.ceil(0.1 * n) - math.floor(0.1 * n))
    variance = np.mean((opponent - center[:, None]) ** 2, axis=1)
    color = -0.0268 * np.linalg.norm(center) + 0.1586 * np.sqrt(variance.sum())

    sharpness = 0.0
    for channel, weight in zip((r, g, b), (0.299, 0.587, 0.144)):
        edge = np.hypot(sobel(channel, axis=0), sobel(channel, axis=1))
        if edge.max() > 0:
            blocks = tiles(channel * edge * (255 / edge.max()), config["tile_size"])
            high, low = blocks.max(axis=(2, 3, 4)), blocks.min(axis=(2, 3, 4))
            ratio = np.divide(high, low, out=np.ones_like(high), where=low > 0)
            sharpness += weight * 2 * np.log(ratio).mean()

    blocks = tiles(image, config["tile_size"])
    high, low = blocks.max(axis=(2, 3, 4)), blocks.min(axis=(2, 3, 4))
    ratio = np.divide(high - low, high + low, out=np.zeros_like(high), where=(high + low) > 0)
    contrast = -(ratio * np.log(np.where(ratio > 0, ratio, 1))).mean()
    return float(np.dot(config["weights"], (color, sharpness, contrast)))


def score_image(image, reference, config):
    if image.shape != reference.shape or image.dtype != np.uint8 or reference.dtype != np.uint8:
        raise ValueError("Les deux images doivent avoir la même géométrie RGB uint8.")
    mse = np.square(image.astype(np.float64) - reference).mean()
    return {
        "psnr": 10 * math.log10(config["psnr"]["data_range"] ** 2 / mse) if mse else math.inf,
        "ssim": float(structural_similarity(reference, image, **config["ssim"])),
        "uiqm": uiqm(image, config["uiqm"]),
        "uciqe": uciqe(image, config["uciqe"]),
    }
