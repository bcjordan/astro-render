"""Colour spaces and array helpers shared by the grading and checking code.

Array functions accept NumPy or CuPy arrays and return the same kind."""

from __future__ import annotations

import numpy as np

# OKLab (Ottosson 2020): linear sRGB -> cone response -> lightness and two opponent axes.
_RGB_TO_LMS = np.float32(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LMS_TO_LAB = np.float32(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_LAB_TO_LMS = np.linalg.inv(_LMS_TO_LAB).astype("f4")
_LMS_TO_RGB = np.linalg.inv(_RGB_TO_LMS).astype("f4")

#: Rec. 709 luminance weights for linear light.
LUMA = np.float32([0.2126, 0.7152, 0.0722])


def namespace(a):
    """The array module that owns ``a``: cupy for GPU arrays, numpy otherwise."""
    if type(a).__module__.split(".")[0] == "cupy":
        import cupy

        return cupy
    return np


def matmul3(v, matrix):
    """Apply a 3 x 3 matrix to the last axis. Written out so that CuPy needs no BLAS library."""
    rows = [v[..., 0] * float(r[0]) + v[..., 1] * float(r[1]) + v[..., 2] * float(r[2]) for r in matrix]
    return namespace(v).stack(rows, -1)


def dot3(v, weights):
    """Weighted sum over the last axis."""
    return v[..., 0] * float(weights[0]) + v[..., 1] * float(weights[1]) + v[..., 2] * float(weights[2])


def peak3(v):
    """Largest channel per RGB pixel without a reduction over many tiny rows."""
    maximum = namespace(v).maximum
    return maximum(maximum(v[..., 0], v[..., 1]), v[..., 2])[..., None]


def to_linear(v):
    """sRGB display values to linear light."""
    xp = namespace(v)
    return xp.where(v <= 0.04045, v / 12.92, ((xp.maximum(v, 0) + 0.055) / 1.055) ** 2.4)


def to_display(v):
    """Linear light to sRGB display values."""
    xp = namespace(v)
    return xp.where(v <= 0.0031308, v * 12.92, 1.055 * xp.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)


def linear_to_oklab(rgb):
    return matmul3(namespace(rgb).cbrt(matmul3(rgb, _RGB_TO_LMS)), _LMS_TO_LAB)


def oklab_to_linear(lab):
    return matmul3(matmul3(lab, _LAB_TO_LMS) ** 3, _LMS_TO_RGB)


def oklch(display_rgb):
    """Lightness (0 to 1), chroma and hue in degrees from display RGB in 0 to 1."""
    xp = namespace(display_rgb)
    lab = linear_to_oklab(to_linear(display_rgb))
    chroma = xp.hypot(lab[..., 1], lab[..., 2])
    hue = xp.degrees(xp.arctan2(lab[..., 2], lab[..., 1])) % 360
    return lab[..., 0], chroma, hue
