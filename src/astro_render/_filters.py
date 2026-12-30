"""Blurs, masks and light effects shared by the automatic grade and the styles. NumPy and SciPy only."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps

import numpy as np
from scipy import ndimage

from ._color import LUMA, dot3, oklab_to_linear

_WORKERS = max(1, min(8, os.cpu_count() or 1))


def row_slices(run, shape):
    """Call run(slice) on disjoint horizontal strips, writing into a shared output."""
    if shape[0] * shape[1] < 256_000 or _WORKERS == 1:
        run(slice(None))
        return
    rows = max(1, 65536 // shape[1])
    with ThreadPoolExecutor(_WORKERS) as pool:
        list(pool.map(run, (slice(i, i + rows) for i in range(0, shape[0], rows))))


def pointwise(fn):
    """Process large NumPy pictures in row strips, keeping temporaries small and local to a core.

    Only for transforms independent of neighbouring pixels, with scalar settings per picture.
    Leave device arrays, small pictures and non-image inputs to the original function.
    """

    @wraps(fn)
    def apply(*args, **kwargs):
        if not args:
            return fn(**kwargs)
        image, *args = args
        if (
            not isinstance(image, np.ndarray)
            or image.ndim < 2
            or image.shape[0] * image.shape[1] < 256_000
            or _WORKERS == 1
        ):
            return fn(image, *args, **kwargs)
        rows = max(1, 65536 // image.shape[1])

        def run(start):
            return fn(image[start : start + rows], *args, **kwargs)

        with ThreadPoolExecutor(_WORKERS) as pool:
            chunks = pool.map(run, range(0, len(image), rows))
            return np.concatenate(list(chunks))

    return apply


def smoothstep(a, b, x):
    """0 below a, 1 above b, and a smooth S between them."""
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def ray(degrees):
    """Unit vector for a hue in the plane of the two OKLab colour axes."""
    return np.float32([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


def _strips(run, a, axis):
    """Apply run() to strips of ``a`` cut across the other image axis, on several threads."""
    if a.shape[0] * a.shape[1] < 200_000:
        return run(a)
    other = 1 - axis
    with ThreadPoolExecutor(_WORKERS) as pool:
        return np.concatenate(list(pool.map(run, np.array_split(a, _WORKERS, other))), other)


def blur(a, sigma, sigma_x=None):
    """Gaussian blur of the first two axes; the edge is mirrored. sigma_x is for a stretched blur."""
    a = np.asarray(a, "f4")
    for axis, s in ((0, sigma), (1, sigma if sigma_x is None else sigma_x)):
        if s > 0:
            a = _strips(lambda q, s=s, ax=axis: ndimage.gaussian_filter1d(q, s, ax, mode="mirror"), a, axis)
    return a


@lru_cache(maxsize=32)
def gaussian_responses(n, sigmas):
    """Eigenvalues of the sampled, three-sigma Gaussians on a reflected axis.

    Half-sample reflection makes each filter diagonal in the DCT-II basis.
    Fold weights modulo 2*n so even a kernel wider than the axis is exact.
    Include the Nyquist bin for the real FFT implementation on the device.
    """
    from scipy.fft import rfft

    rows = []
    for sigma in sigmas:
        radius = int(3 * sigma + 0.5)
        x = np.arange(-radius, radius + 1)
        w = np.exp((-0.5 / (sigma * sigma)) * x**2)
        folded = np.bincount(x % (2 * n), w / w.sum(), minlength=2 * n)
        rows.append(rfft(folded).real)
    return np.array(rows, dtype="f4")


def contrast_detail(log, sigmas, weights):
    """Sum the high-pass responses before a single inverse transform."""
    from scipy.fft import dctn, idctn

    h, w = log.shape
    vertical = gaussian_responses(h, sigmas)[:, :h]
    horizontal = gaussian_responses(w, sigmas)[:, :w]
    spectrum = dctn(log, workers=_WORKERS, overwrite_x=True)

    def apply(rows):
        response = 0
        for y, x, weight in zip(vertical, horizontal, weights):
            response += weight * (1 - y[rows, None] * x)
        spectrum[rows] *= response

    row_slices(apply, log.shape)
    return idctn(spectrum, workers=_WORKERS, overwrite_x=True)


def _enlarge(a, shape, k):
    """Linear interpolation from blocks of k x k pixels back to single pixels."""
    for axis in (0, 1):
        x = (np.arange(shape[axis], dtype="f4") + 0.5) / k - 0.5
        i = np.floor(x).astype("i4")
        f = (x - i).reshape((-1, 1) if axis == 0 else (1, -1))
        f = f[..., None] if a.ndim == 3 else f
        m = a.shape[axis] - 1
        a = np.take(a, i.clip(0, m), axis) * (1 - f) + np.take(a, (i + 1).clip(0, m), axis) * f
    return a.astype("f4")


def wide_blur(a, sigma, sigma_x=None):
    """Like blur(), but wide ones run on a reduced copy. The difference cannot be seen."""
    a = np.asarray(a, "f4")
    sigma_x = sigma if sigma_x is None else sigma_x
    k = int(min(sigma, sigma_x) / 3)
    if k < 2:
        return blur(a, sigma, sigma_x)
    h, w = a.shape[:2]
    p = np.pad(a, ((0, -h % k), (0, -w % k)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    small = p.reshape(p.shape[0] // k, k, p.shape[1] // k, k, *a.shape[2:]).mean((1, 3))
    return _enlarge(blur(small, sigma / k, sigma_x / k), (h, w), k)


def disc(radius):
    """Round mask of 2 * radius + 1 pixels."""
    y = np.arange(-radius, radius + 1)
    return abs(y)[None] <= np.round(np.sqrt(radius * radius - y * y))[:, None]


def fill_from_rim(a, hole, scales=(2, 4, 8, 16, 32, 64)):
    """Replace the masked pixels by an average of the sound ones around them, as near as possible."""
    sound = np.isfinite(a) & ~hole
    v, w = np.where(sound, a, 0).astype("f4"), sound.astype("f4")
    found = np.full(a.shape, np.nan, "f4")
    for s in scales:
        need = hole & ~np.isfinite(found)
        if not need.any():
            break
        near = blur(w, s)
        found = np.where(need & (near > 0.02), blur(v, s) / np.maximum(near, 1e-6), found)
    return np.where(hole, found, a)


def small_gaps(bad, largest=0.0015):
    """The connected parts of a mask that each cover less than this share of the picture."""
    label, n = ndimage.label(bad, np.ones((3, 3)))
    if not n:
        return np.zeros_like(bad)
    small = np.bincount(label.ravel()) < largest * bad.size
    small[0] = False
    return small[label]


def fit_gamut(lab, top=0.997, steps=14):
    """OKLab to linear RGB inside the display cube.

    Colour that a screen cannot show loses chroma at the same lightness and hue, so nothing clips."""
    lab = np.concatenate([lab[..., :1].clip(0, 0.995), lab[..., 1:]], -1).astype("f4")
    rgb = oklab_to_linear(lab)
    bad = (rgb.max(-1) > top) | (rgb.min(-1) < -1e-4)
    if bad.any():
        q = lab[bad]
        low, high = np.zeros(len(q), "f4"), np.ones(len(q), "f4")
        for _ in range(steps):
            m = (low + high) / 2
            t = oklab_to_linear(np.stack([q[:, 0], q[:, 1] * m, q[:, 2] * m], -1))
            fits = (t.max(-1) <= top) & (t.min(-1) >= -1e-4)
            low, high = np.where(fits, m, low), np.where(fits, high, m)
        rgb[bad] = oklab_to_linear(np.stack([q[:, 0], q[:, 1] * low, q[:, 2] * low], -1))
    return rgb.clip(0, top)


# --------------------------------------------------------------------------- lens and film
def glow(light, threshold, strength, knee=0.35, falloff=2.2, octaves=6, reach=1.0):
    """Lens glow. Light above the threshold is spread over a halo that falls as 1 / r^falloff.

    The light in the halo is taken out of the bright spot, so the total stays the same."""
    y = dot3(light, LUMA)
    over = np.maximum(y - threshold, 0)
    hot = light * (over * over / (over + knee) / np.maximum(y, 1e-6))[..., None]
    share = 2.0 ** (np.arange(octaves) * (2 - falloff))
    first = 1 + max(0, round(float(np.log2(max(reach, 1)))))
    halo = 0
    for i, w in enumerate(share / share.sum()):
        halo = halo + float(w) * wide_blur(hot, float(np.sqrt(1.47 * (4.0 ** (i + first) - 1))))
    halo = halo * (hot.sum((0, 1)) / np.maximum(halo.sum((0, 1)), 1e-9))
    return light - hot * strength + halo * strength


def red_halo(light, threshold, strength, radius, tint=(1.0, 0.30, 0.10)):
    """Light that crosses a film, comes back from its base and exposes the red layer around bright spots."""
    hot = np.maximum(dot3(light, LUMA) - threshold, 0)
    hot = hot / (1 + hot / 24)
    ring = wide_blur(hot, radius) * 1.25 - wide_blur(hot, radius * 0.45) * 0.25
    return light + (np.maximum(ring, 0) * strength)[..., None] * np.float32(tint)


def grain(shape, seed, size=1.1):
    """Noise of unit variance with a correlation length in pixels."""
    g = blur(np.random.default_rng(seed).standard_normal(shape[:2], dtype="f4"), size * 0.5)
    return g / g.std()


def bright_peaks(light, share, limit, floor=0.0, spacing=9):
    """Rows of (y, x, value): local maxima inside the brightest share of all pixels, brightest first."""
    cut = max(float(np.percentile(light, 100 * (1 - share))), floor)
    y, x = np.nonzero((light >= cut) & (light == ndimage.maximum_filter(light, spacing)))
    v = light[y, x]
    i = np.argsort(-v)[:limit]
    return np.stack([y[i], x[i], v[i]], 1).astype("f4")
