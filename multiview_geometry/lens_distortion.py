"""One-term radial distortion, normalized by the sensor half-diagonal."""

from functools import lru_cache

import cv2
import numpy as np


K1_MIN = -0.10
K1_MAX = 0.20


def validate_k1(value):
    k1 = float(value)
    if not K1_MIN <= k1 <= K1_MAX:
        raise ValueError("Radial k1 must be between -0.10 and 0.20.")
    return k1


def distort_pixels(pixels, size, k1):
    pixels = np.asarray(pixels)
    if not k1 or not pixels.size:
        return pixels
    center = np.asarray(size) / 2
    offset = pixels - center
    radius_squared = np.sum((offset / np.linalg.norm(center)) ** 2, axis=-1, keepdims=True)
    # Extend beyond the image without letting distant projections fold back in.
    return center + offset * (1 + k1 * np.minimum(radius_squared, 1.25 ** 2))


def undistort_pixels(pixels, size, k1):
    pixels = np.asarray(pixels)
    if not k1 or not pixels.size:
        return pixels
    center = np.asarray(size) / 2
    radius_scale = np.linalg.norm(center)
    offset = pixels - center
    distorted = np.linalg.norm(offset, axis=-1, keepdims=True) / radius_scale
    low, high = np.zeros_like(distorted), np.full_like(distorted, 1.25)
    for _ in range(28):
        mid = (low + high) / 2
        below = mid * (1 + k1 * mid ** 2) < distorted
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    radius = (low + high) / 2
    return center + offset / (1 + k1 * radius ** 2)


@lru_cache(maxsize=6)
def rectification_maps(width, height, k1):
    # OpenCV uses the supplied focal scale to normalize the radial offset.
    radius = np.hypot(width, height) / 2
    matrix = np.array([[radius, 0., width / 2], [0., radius, height / 2], [0., 0., 1.]])
    coefficients = np.array([k1, 0., 0., 0., 0.])
    return cv2.initUndistortRectifyMap(matrix, coefficients, None, matrix,
                                       (width, height), cv2.CV_16SC2)


def rectify(image, k1):
    if not k1:
        return image
    height, width = image.shape[:2]
    map_x, map_y = rectification_maps(width, height, k1)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
