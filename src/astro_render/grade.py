"""Ramps, asinh stretch, four tone curves (ratio, AgX, filmic, Lupton) and a color limiter.

    from astro_render.grade import colorize, develop, stretch, to8
    one = colorize(stretch(image, lo, hi), "silver_gold_darkroom")
    many = develop([(gas, "gas"), (xray, "accent")], "obsidian_copper_synchrotron")
    picture, levels = grade_bands([(short, "accent"), (middle, "core"), (long, "gas")])
    picture, levels = grade_bands([short, middle, long], palette="natural")

Pictures are display-referred RGB in 0 to 1. Every array function accepts NumPy or CuPy
arrays. The results are for looking at: the mapping from flux to color is not invertible."""

from __future__ import annotations

import functools
import struct
from pathlib import Path

import numpy as np

from ._color import (
    LUMA,
    dot3,
    linear_to_oklab,
    matmul3,
    namespace,
    oklab_to_linear,
    oklch,
    peak3,
    to_display,
    to_linear,
)
from ._filters import _strips, contrast_detail, pointwise, row_slices
from .palettes import PALETTES, Palette, _ink  # noqa: F401
from .qa import load_rgb

__all__ = [
    "PALETTES",
    "Palette",
    "PinnedGrade",
    "agx",
    "colorize",
    "develop",
    "filmic",
    "finish",
    "grade_bands",
    "grade_fused_cuda",
    "load_rgb",
    "local_contrast",
    "lupton",
    "lut",
    "normalize",
    "oklch",
    "ratio",
    "recipe",
    "restrain",
    "stretch",
    "to8",
    "to16",
    "write_png",
]

#: Brightest display value any curve here produces, so highlights keep a little room.
CEILING = 0.985


# --------------------------------------------------------------------------- ramps
def _planck_xyz(kelvin):
    """CIE 1931 color of a black body, with the analytic matching functions of Wyman et al. (2013)."""
    w = np.arange(380.0, 781.0, 2.0)
    radiance = w**-5.0 / np.expm1(1.438777e7 / (w * kelvin))

    def lobe(peak, below, above):
        return np.exp(-0.5 * ((w - peak) * np.where(w < peak, below, above)) ** 2)

    x = (
        1.056 * lobe(599.8, 0.0264, 0.0323)
        + 0.362 * lobe(442.0, 0.0624, 0.0374)
        - 0.065 * lobe(501.1, 0.0490, 0.0382)
    )
    y = 0.821 * lobe(568.8, 0.0213, 0.0247) + 0.286 * lobe(530.9, 0.0613, 0.0322)
    z = 1.217 * lobe(437.0, 0.0845, 0.0278) + 0.681 * lobe(459.0, 0.0385, 0.0725)
    return np.array([(radiance * q).sum() for q in (x, y, z)])


def _blackbody_ramp(x):
    """OKLab ramp whose color runs from 1300 K to 5000 K while lightness rises evenly."""
    xyz_to_rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    kelvin = 1300 * (5000 / 1300) ** x
    white = np.maximum(xyz_to_rgb @ _planck_xyz(6500), 0)
    knots = np.linspace(0, len(x) - 1, 33).astype(int)
    tint = []
    for i in knots:
        rgb = np.maximum(xyz_to_rgb @ _planck_xyz(kelvin[i]), 0) / white
        q = linear_to_oklab(np.float32(rgb / (rgb @ LUMA)))
        tint.append(q[1:] / q[0])  # color per unit lightness
    lightness = 0.965 * x**0.92
    ab = np.stack([np.interp(x, x[knots], np.array(tint)[:, i]) for i in (0, 1)], 1)
    chroma = np.hypot(*ab.T) * lightness
    ab *= (0.135 * np.tanh(chroma / 0.135) / np.maximum(chroma, 1e-6))[:, None]
    return np.c_[lightness, ab * lightness[:, None]]


def _node_ramp(x, nodes):
    """OKLab ramp through the nodes, lightly smoothed so that no node shows as a kink."""
    p, lightness, chroma, hue = np.array(nodes).T
    h = np.radians(hue)
    lab = [np.interp(x, p, v) for v in (lightness, chroma * np.cos(h), chroma * np.sin(h))]
    k = max(len(x) // 40, 1)
    kernel = np.hanning(2 * k + 1)
    kernel /= kernel.sum()

    def smooth(v):
        padded = np.r_[2 * v[0] - v[k:0:-1], v, 2 * v[-1] - v[-2 : -k - 2 : -1]]
        return np.convolve(padded, kernel, "valid")

    return np.stack([smooth(v) for v in lab], 1)


@functools.cache
def _lut(name, n):
    if name not in PALETTES:
        raise KeyError(f"unknown palette {name!r}; choose from {', '.join(PALETTES)}")
    x = np.linspace(0, 1, n)
    nodes = PALETTES[name].ramp
    lab = _node_ramp(x, nodes) if nodes else _blackbody_ramp(x)
    lab[0] = 0
    return to_display(oklab_to_linear(np.float32(lab)).clip(0, 1)).clip(0, CEILING).astype("f4")


def lut(name, n=1024):
    """n x 3 table of display RGB. Position 0 is true black; position 1 stays below clipping."""
    return _lut(name, n).copy()


@pointwise
def colorize(x, name):
    """Map values in 0 to 1 through a palette, interpolating between entries. NaN becomes black."""
    xp = namespace(x)
    table = xp.asarray(_lut(name, 1024))
    if xp is not np and x.dtype == np.float32:
        from . import _cuda

        return _cuda.colorize(x, table)
    v = xp.fmin(xp.fmax(x, 0), 1) * 1023
    i = xp.minimum(v.astype("i4"), 1022)
    f = (v - i)[..., None].astype("f4")
    return table[i] * (1 - f) + table[i + 1] * f


def normalize(x, lo, hi):
    """Straight line that takes lo to 0 and hi to 1, cut off below 0 and open above 1."""
    if not hi > lo:
        raise ValueError("hi must be greater than lo")
    return namespace(x).maximum((x - lo) / (hi - lo), 0)


@pointwise
def stretch(x, lo, hi, k=8.0, gamma=1.0):
    """asinh stretch that takes lo to 0 and hi to 1. Above hi values keep rising slowly.

    k sets how strongly faint light is lifted: small values approach a straight line."""
    if not hi > lo:
        raise ValueError("hi must be greater than lo")
    xp = namespace(x)
    if xp is not np and x.dtype == np.float32:
        from . import _cuda

        return _cuda.stretch(x, lo, hi - lo, k, np.arcsinh(k), gamma)
    y = xp.arcsinh(xp.maximum((x - lo) / (hi - lo), 0) * k) / np.arcsinh(k)
    y = xp.where(y > 1, 1 + xp.tanh((y - 1) * 0.8) * 0.9, y)
    return y if gamma == 1 else y**gamma


# --------------------------------------------------------------------------- tone curves
_AGX_IN = np.float32(
    [
        [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
        [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
        [0.0423756549057051, 0.0784336, 0.879142973793104],
    ]
)
_AGX_OUT = np.linalg.inv(_AGX_IN).astype("f4")


@pointwise
def agx(rgb, exposure=0.0, saturation=1.0):
    """AgX display transform: linear light in, display RGB out.

    The transform is by Troy Sobotka; the polynomial for its curve is by Benjamin Wrensch.
    Bright saturated color fades toward white instead of pinning one channel at its limit."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype == np.float32:
        from . import _cuda

        return _cuda.agx(rgb, exposure, saturation)
    v = matmul3(xp.maximum(rgb * 2.0**exposure, 0).astype("f4", copy=False), _AGX_IN)
    x = xp.clip((xp.log2(xp.maximum(v, 1e-10)) + 12.47393) / 16.5, 0, 1)
    y = (((((15.5 * x - 40.14) * x + 31.96) * x - 6.868) * x + 0.4298) * x + 0.1191) * x - 0.00232
    grey = dot3(y, LUMA)[..., None]
    y = grey + (y - grey) * saturation
    return xp.clip(matmul3(xp.maximum(y, 0), _AGX_OUT), 0, 1) * CEILING


@pointwise
def filmic(rgb, exposure=0.0, gamma=1.72, saturation=1.05, floor=(0, 0, 0)):
    """Exponential shoulder, half on brightness and half per channel; highlights roll to warm ivory.

    floor is an 8-bit RGB value for black, normally zero."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype == np.float32:
        from . import _cuda

        return _cuda.filmic(rgb, exposure, gamma, saturation, floor)
    x = xp.maximum(rgb * 2.0**exposure, 0).astype("f4", copy=False)
    grey = dot3(x, (0.25, 0.60, 0.15))[..., None]
    x = xp.maximum(grey + (x - grey) * saturation, 0)
    peak = peak3(x) + 1e-6
    y = 0.5 * x * (1 - xp.exp(-1.25 * peak)) / peak + 0.5 * (1 - xp.exp(-1.25 * x))
    warm = xp.clip((peak - 1.4) / 2.8, 0, 1) ** 1.3
    ivory = peak3(y) * xp.asarray(np.float32([1, 0.955, 0.86]))
    y = y + (ivory - y) * warm * 0.65
    base = xp.asarray(np.float32(floor)) / 255
    return base + (1 - base) * xp.clip(y, 0, 1) ** (1 / gamma) * CEILING


@pointwise
def lupton(rgb, exposure=0.0, stretch=0.5, Q=8.0):
    """The curve of Lupton et al. (2004): one factor per pixel, so the ratios between channels survive.

    The same arithmetic as astropy's make_lupton_rgb with stretch and Q, scaled to CEILING and
    kept as floating point. Give it linear light: a curve applied to each band beforehand would
    already have changed the ratios."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype == np.float32:
        from . import _cuda

        return _cuda.lupton(rgb, exposure, stretch, Q)
    x = xp.maximum(rgb * 2.0**exposure, 0).astype("f4", copy=False)
    mean = ((x[..., 0] + x[..., 1] + x[..., 2]) / 3)[..., None]
    slope = 0.1 / np.arcsinh(0.1 * Q)
    y = x * (xp.arcsinh(mean * (Q / stretch)) * slope / xp.maximum(mean, 1e-20))
    return y / xp.maximum(peak3(y), 1) * CEILING


@pointwise
def ratio(rgb, exposure=0.0, softening=60.0, gamma=1.5, shadow=4.0):
    """One brightness factor per pixel, then display encoding: the default for several bands.

    The total light goes through an asinh curve (softening, gamma) that sets the OKLab lightness of
    the pixel. All channels get the same factor, so a mix of inks keeps its color, and with it the
    ratio between bands, from faint gas to bright cores. Two exceptions: light too bright for its
    color moves toward white at the same brightness, and shadow strengthens color in dark pixels,
    where the eye and the screen lose it. shadow=0 turns that off."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype == np.float32:
        from . import _cuda

        return _cuda.ratio(rgb, exposure, softening, gamma, shadow, _TOP)
    x = xp.maximum(rgb, 0).astype("f4", copy=False)
    x *= 2.0**exposure
    y = dot3(x, LUMA)[..., None]
    light = _TOP * xp.tanh((xp.arcsinh(softening * y) / np.arcsinh(softening)) ** gamma / _TOP)
    want = light**3  # OKLab lightness to luminance
    x = x * (want / xp.maximum(y, 1e-12))
    x = xp.maximum(want + (x - want) * (1 + shadow * xp.maximum(1 - light / 0.5, 0) ** 2), 0)
    x = x * (want / xp.maximum(dot3(x, LUMA)[..., None], 1e-12))
    peak = peak3(x)
    x = xp.where(peak > 1, want + (x - want) * ((1 - want) / xp.maximum(peak - want, 1e-6)), x)
    return (to_display(x) * CEILING).astype("f4")


_TOP = 0.93  # OKLab lightness that ratio() approaches for very bright light
_TONES = dict(ratio=ratio, agx=agx, filmic=filmic, lupton=lupton)


def local_contrast(rgb, amount=0.4, scales=((1, 0.45), (3, 0.38), (12, 0.28), (48, 0.15)), ref=1.0):
    """Multi-scale contrast on brightness only, so structure sharpens and hue stays put.

    ref is image width divided by 2560; it keeps the scales the same share of the picture."""
    xp = namespace(rgb)
    filters = [(max(size * 4 * ref, 0.5), weight) for size, weight in scales]
    # A Fourier transform would spread even a single NaN over the entire frame.
    # Keep spatial filtering for missing data and for small or narrow kernels.
    spectral = (
        rgb.ndim == 3
        and rgb.shape[2] == 3
        and rgb.shape[0] * rgb.shape[1] >= 16384
        and sum(s for s, _ in filters) >= 16
    )
    if spectral:
        sigmas, weights = zip(*filters)
        if xp is not np and rgb.dtype == np.float32:
            from . import _cuda

            result = _cuda.local_contrast(rgb, amount, sigmas, weights)
            if result is not None:
                return result
    log = xp.log(dot3(rgb, (0.25, 0.60, 0.15)) + 0.03).astype("f4")
    if spectral and xp is np and np.isfinite(log).all():
        detail = contrast_detail(log, sigmas, weights)
        return rgb * np.exp(np.clip(amount * detail, -0.9, 0.75))[..., None]
    if xp is np:
        from scipy.ndimage import gaussian_filter1d

        def gaussian_filter(a, sigma, truncate):
            for axis in (0, 1):
                a = _strips(lambda strip: gaussian_filter1d(strip, sigma, axis, truncate=truncate), a, axis)
            return a
    else:
        from cupyx.scipy.ndimage import gaussian_filter
    detail = 0
    for sigma, weight in filters:
        detail = detail + weight * (log - gaussian_filter(log, sigma, truncate=3))
    return rgb * xp.exp(xp.clip(amount * detail, -0.9, 0.75))[..., None]


def _mix_cpu(layers):
    """Tint same-sized planes, reusing a single plane of scratch space per strip."""
    light = np.empty((*layers[0][0].shape, 3), "f4")

    def mix(rows):
        out = light[rows]
        work = np.empty(out.shape[:2], "f4")
        for i, (a, ink) in enumerate(layers):
            if a.dtype == np.float32:
                plane = np.fmax(a[rows], 0)
                np.minimum(plane, np.finfo("f4").max, out=plane)
            else:
                plane = np.nan_to_num(np.maximum(a[rows], 0), copy=False).astype("f4", copy=False)
            for c in range(3):
                if i:
                    np.multiply(plane, ink[c], out=work)
                    out[..., c] += work
                else:
                    np.multiply(plane, ink[c], out=out[..., c])

    row_slices(mix, light.shape)
    return light


def develop(layers, palette, tone="ratio", exposure=0.0, detail=0.0, **tone_options):
    """Tint each layer of light with an ink, add them, then apply one tone curve.

    layers is a list of (2-D array of non-negative light, ink). An ink is one of the palette's
    names (gas, core, accent, dust) or a linear RGB triple. tone is one of

    - "ratio" (options: softening, gamma, shadow): one factor per pixel, so the tinted sum keeps its
      color at every brightness. Use normalize() on the layers, not stretch().
    - "agx" (options: saturation) or "filmic" (gamma, saturation, floor): gentle highlights, but
      bright regions fade toward white, so color no longer gives the ratio between bands.
    - "lupton" (stretch, Q): one factor per pixel too, exactly as in Lupton et al. (2004). Use
      normalize() on the layers and leave detail at 0."""
    if not layers:
        raise ValueError("no layers")
    if tone not in _TONES:
        raise ValueError(f"tone must be one of {', '.join(_TONES)}")
    inks = PALETTES[palette].inks
    layers = [(a, np.float32(inks[ink] if isinstance(ink, str) else ink)) for a, ink in layers]
    xp = namespace(layers[0][0])
    same = all(a.shape == layers[0][0].shape and ink.shape == (3,) for a, ink in layers)
    if xp is np and same and layers[0][0].ndim == 2:
        light = _mix_cpu(layers)
    elif xp is not np and same:
        from . import _cuda

        light = _cuda.mix(layers)
    else:
        light = 0
        for a, ink in layers:
            plane = xp.nan_to_num(xp.maximum(a, 0), copy=False).astype("f4", copy=False)
            light = light + plane[..., None] * xp.asarray(ink)
    if detail:
        light = local_contrast(light, detail, ref=light.shape[1] / 2560)
    return _TONES[tone](light, exposure, **tone_options)


def finish(light, tone="ratio", exposure=0.0, limit=0.076, **tone_options):
    """Tone curve and restrain() for an H x W x 3 array of linear light."""
    if tone not in _TONES:
        raise ValueError(f"tone must be one of {', '.join(_TONES)}")
    return restrain(_TONES[tone](light, exposure, **tone_options), limit)


def _tone_of(palette):
    """The tone curve that belongs to a palette when none is asked for; None for a style of its own."""
    from .styles import STYLES

    return None if palette in STYLES else "lupton" if palette in ("rgb", "natural") else "ratio"


def recipe(several, tone=None, palette=None):
    """The default settings of grade_bands, for one band or for several. The benchmarks use these too."""
    if palette is not None and palette not in PALETTES:
        raise ValueError(f"unknown palette {palette!r}; choose from {', '.join(PALETTES)}")
    if tone is None and _tone_of(palette) is None:
        from .styles import settings

        return settings(palette)
    if not several:
        return dict(palette=palette or "silver_gold_darkroom", lo=5, hi=99.5, softening=8, gamma=1.0)
    tone = tone or _tone_of(palette)
    out = dict(palette=palette or "obsidian_copper_synchrotron", lo=20, hi=99.7, gain=1.0)
    if palette == "natural":
        out |= dict(limit=0.070)
    if tone == "ratio":
        return out | dict(gain=2.3, softening=60, gamma=1.5, shadow=4.0, limit=0.076)
    if tone != "lupton":
        out |= dict(softening=20, gamma=2.2, gain=0.6)
    if tone == "agx":
        out |= dict(saturation=1.8)  # AgX alone is pale
    return out


def percentile_levels(image, lo, hi):
    """Black and white points from percentiles of the measured pixels."""
    xp = namespace(image)
    if xp is not np and image.dtype == np.float32 and image.size < 2**31:
        from . import _cuda

        a, b = _cuda.levels(image, lo, hi)
    else:
        good = image[xp.isfinite(image)]
        if not good.size:
            raise ValueError("the image holds no measured pixels")
        a, b = xp.percentile(good, [lo, hi], overwrite_input=True)
    if not b > a:
        raise ValueError("the image is flat between those percentiles; change lo or hi")
    return float(a), float(b)


def _paired(bands):
    """[(array, ink), ...]. Plain arrays get their inks by their place, short band to long band."""
    named = [isinstance(q, (tuple, list)) and len(q) == 2 and np.ndim(q[0]) == 2 for q in bands]
    if all(named):
        return [tuple(q) for q in bands]
    places = {1: ("gas",), 2: ("accent", "gas"), 3: ("accent", "core", "gas")}
    if any(named) or len(bands) not in places:
        raise ValueError(
            "give up to three arrays from the short band to the long one, or a list of (array, ink)"
        )
    return list(zip(bands, places[len(bands)]))


def grade_bands(bands, tone=None, detail=0.0, **settings):
    """The recipe behind ``astro-render grade``, with the same defaults. Returns (picture, levels).

    bands is one 2-D array, or a list of (array, ink) on the same pixels. A list of two or three bare
    arrays, from the shortest wavelength to the longest, gets the inks accent, core and gas.

    palette is a name in PALETTES. "mineral" is the default for several bands. "rgb" gives blue,
    green and red with the Lupton curve, as vivid as the data make it, and "natural" is the same
    followed by restrain(). The names in styles.STYLES print in a style of their own, whose settings
    are listed in styles.render().

    Each band is scaled between two percentiles of its own values, and every band gets the same gain.
    ratio and lupton get the linear values, which keeps the ratios between the scaled bands. agx and
    filmic bend each band with an asinh stretch first. Multiply an array beforehand to weight one band.
    The ratio tone ends with restrain(), whose limit is a setting here; None leaves it out. Naming a
    tone always gives that curve with the inks of the palette.

    settings replace the defaults, which recipe() lists: palette, lo, hi, softening, gamma, gain,
    and for several bands any option of the tone curve. levels are the black and white points."""
    several = isinstance(bands, (list, tuple)) or np.ndim(bands) == 3
    pairs = _paired(list(bands)) if several else [(bands, None)]
    palette = settings.get("palette")
    q = recipe(several, tone, palette) | settings
    if tone is None and _tone_of(palette) is None:
        from .styles import render

        return render(pairs if several else bands, detail=detail, **q)
    tone = tone or _tone_of(palette)
    palette, lo, hi = (q.pop(k) for k in ("palette", "lo", "hi"))
    levels = [percentile_levels(a, lo, hi) for a, _ in pairs]
    return _render_bands(pairs, several, palette, tone, detail, levels, q)


def _can_fuse(pairs, tone, q):
    keys = {
        "ratio": {"softening", "gamma", "shadow"},
        "agx": {"softening", "gamma", "saturation"},
        "lupton": {"stretch", "Q"},
    }
    return (
        tone in keys
        and 0 < len(pairs) <= 8
        and q.keys() <= keys[tone] | {"gain", "limit", "exposure"}
        and q["gain"] >= 0
        and (q.get("limit") or 0) >= 0
        and all(
            namespace(a) is not np
            and a.dtype == np.float32
            and a.ndim == 2
            and a.shape == pairs[0][0].shape
            and a.size
            and (isinstance(ink, str) or np.shape(ink) == (3,))
            for a, ink in pairs
        )
    )


def grade_fused_cuda(bands, tone=None, *, bits=10, transfer=None, frame=0, **settings):
    """Grade up to eight float32 CuPy bands into full-range 10- or 16-bit RGB.

    Uses the same multi-band settings and levels as grade_bands. The output
    is display RGB unless transfer is "pq" or "hlg", which converts the
    display picture back to linear light and then to BT.2020 at default
    diffuse white. frame indexes the 64-frame dither cycle. Returns codes
    and levels. No local contrast or style passes are applied.
    """
    from .hdr import _check_bits

    bits = _check_bits(bits)
    if not bits or transfer not in (None, "pq", "hlg"):
        raise ValueError("expected bits=10 or 16 and transfer=None, pq or hlg")
    pairs = _paired(list(bands))
    palette = settings.get("palette")
    tone = tone or _tone_of(palette)
    q = recipe(True, tone, palette) | settings
    if not _can_fuse(pairs, tone, {k: v for k, v in q.items() if k not in ("lo", "hi", "palette")}):
        raise ValueError("expected equal float32 CuPy bands and a ratio, agx or lupton recipe")
    from . import _cuda

    palette, lo, hi = (q.pop(k) for k in ("palette", "lo", "hi"))
    levels = [percentile_levels(a, lo, hi) for a, _ in pairs]
    return _cuda.grade_fused_cuda(
        pairs, levels, palette, tone, q, bits=bits, transfer=transfer, frame=frame
    ), levels


def _render_bands(pairs, several, palette, tone, detail, levels, q):
    if several and not detail and _can_fuse(pairs, tone, q):
        from . import _cuda

        return _cuda.grade_fused_cuda(pairs, levels, palette, tone, q), levels
    if several and tone in ("lupton", "ratio"):
        light = [normalize(a, *v) for (a, _), v in zip(pairs, levels)]
    else:
        bend = q.pop("softening"), q.pop("gamma")
        light = [stretch(a, *v, *bend) for (a, _), v in zip(pairs, levels)]
    if not several:
        if q:
            raise TypeError(f"one band goes through a ramp and takes no {', '.join(q)}")
        return colorize(light[0], palette), levels
    gain, limit = q.pop("gain"), q.pop("limit", None)
    layers = [(gain * a, ink) for a, (_, ink) in zip(light, pairs)]
    picture = develop(layers, palette, tone, detail=detail, **q)
    return (restrain(picture, limit) if limit else picture), levels


class PinnedGrade:
    """Reusable host and device buffers for a sequence of equal-size multi-band grades.

    Requires CuPy. Fill ``buffers.bands`` directly with float32 data, or pass
    the bands to ``buffers.grade(bands)``. The returned uint8 array is reused on
    the next call, so copy pictures you need to keep. ``buffers.levels`` holds
    the latest black and white points. Use one instance per concurrent caller.

    For example, ``buffers = PinnedGrade((height, width))`` accepts three bands
    from short to long wavelength. Set inks explicitly for a different order.
    Host memory is page-locked for the lifetime of the buffers and their views.
    """

    def __init__(self, shape, inks=("accent", "core", "gas")):
        import cupy as cp
        import cupyx

        h, w = shape
        self.inks = tuple(inks)
        if not self.inks or h <= 0 or w <= 0:
            raise ValueError("expected nonempty bands and a positive height and width")
        self.bands = cupyx.empty_pinned((len(self.inks), h, w), dtype="f4")
        self.picture = cupyx.empty_pinned((h, w, 3), dtype="u1")
        self.levels = None
        self._upload = cp.cuda.Stream(non_blocking=True)
        with self._upload:
            self._planes = [cp.empty((h, w), "f4") for _ in self.inks]
        self._ready = [cp.cuda.Event(disable_timing=True) for _ in self.inks]

    def grade(self, bands=None, *, seed=5, tone=None, detail=0.0, **settings):
        """Run grade_bands and to8, overlapping the next upload with percentile selection."""
        import cupy as cp

        palette = settings.get("palette")
        tone = tone or _tone_of(palette)
        if tone is None:
            raise ValueError("pinned grading requires a tone curve")
        q = recipe(True, tone, palette) | settings
        palette, lo, hi = (q.pop(k) for k in ("palette", "lo", "hi"))
        if bands is not None and len(bands) != len(self.inks):
            raise ValueError("expected one band per ink")
        stream = cp.cuda.get_current_stream()
        levels = []
        try:
            for i, (src, dst, ready) in enumerate(zip(self.bands, self._planes, self._ready)):
                if bands is not None:
                    if bands[i].shape != src.shape:
                        raise ValueError("band shape does not match the pinned buffers")
                    np.copyto(src, bands[i], casting="no")
                dst.set(src, stream=self._upload)
                ready.record(self._upload)
            for plane, ready in zip(self._planes, self._ready):
                stream.wait_event(ready)
                levels.append(percentile_levels(plane, lo, hi))
        finally:
            self._upload.synchronize()
        pairs = list(zip(self._planes, self.inks))
        rgb, self.levels = _render_bands(pairs, True, palette, tone, detail, levels, q)
        return to8(rgb, seed).get(out=self.picture)


@pointwise
def restrain(rgb, limit=0.070, warm_limit=0.15):
    """Lower the chroma of a finished picture while keeping its lightness.

    Pink, violet, blue, teal and green are held below ``limit``; warm hues may reach
    ``warm_limit``. This changes assigned color, so say so in the caption, and look at the
    result: it cannot repair a picture whose palette was wrong to begin with."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype == np.float32:
        from . import _cuda

        return _cuda.restrain(rgb, limit, warm_limit)
    lab = linear_to_oklab(to_linear(rgb.astype("f4", copy=False)))
    a, b = lab[..., 1], lab[..., 2]
    chroma = xp.hypot(a, b) + 1e-7
    hue = xp.degrees(xp.arctan2(b, a)) % 360

    def ramp(start, stop):
        u = xp.clip((hue - start) / (stop - start), 0, 1)
        return u * u * (3 - 2 * u)

    warm = ramp(12, 32) * (1 - ramp(98, 122))
    cap = limit + (warm_limit - limit) * warm
    k = cap * xp.tanh(chroma / cap) / chroma
    a *= k
    b *= k
    out = oklab_to_linear(lab)
    return xp.clip(to_display(xp.maximum(out, 0)), 0, CEILING)


# --------------------------------------------------------------------------- output
def to8(rgb, seed=5):
    """8-bit integers with one level of dither, so smooth skies do not band. Exact black stays black."""
    xp = namespace(rgb)
    if xp is not np and rgb.dtype in (np.float32, np.float64):
        from . import _cuda

        return _cuda.to8(rgb, _cuda.noise(rgb.shape, seed))
    noise = xp.random.default_rng(seed).random(rgb.shape, dtype="f4")
    noise *= 0.98
    values = rgb * 255
    if values.dtype.kind != "f" or values.dtype.itemsize < 4:
        values = values.astype("f4")
    values += noise
    if rgb.dtype.kind == "f":
        # Noise is strictly below 1, so a non-positive value still truncates to black.
        xp.fmax(values, 0, out=values)
        xp.minimum(values, 255, out=values)
        return values.astype("u1")
    return xp.where(rgb > 0, xp.clip(values, 0, 255), 0).astype("u1")


def to16(rgb):
    """16-bit integers. The values are the same display-referred RGB, only finer; this is not HDR."""
    xp = namespace(rgb)
    return (xp.clip(rgb, 0, 1) * 65535 + 0.5).astype("u2")


def write_png(path, image, origin="upper", provenance=None, wcs=None):
    """Write 8-bit or 16-bit RGB with its sources inside the file; returns the path.

    origin says which edge the first row of the array belongs to. "upper", the default, is the
    order of pictures. "lower" is the order of FITS images, so an array read from FITS comes out
    the right way up without flipping it first.

    provenance is a dictionary such as ``dict(kind="measured", layers=[tile.meta, ...])``. It is
    stored as JSON in a text chunk named astro-render, and as Astronomy Visualization Metadata in
    an XMP chunk. wcs adds the position on the sky; it describes the picture in FITS order,
    whichever origin was used. Pillow cannot write 16-bit RGB, so the file is built here."""
    from ._metadata import chunk, compress_rows, png_chunks

    a = np.asarray(image) if namespace(image) is np else image.get()
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError("expected a height x width x 3 array of uint8 or uint16")
    if origin not in ("upper", "lower"):
        raise ValueError("origin must be upper or lower")
    if origin == "lower":
        a = a[::-1]
    depth = a.dtype.itemsize * 8
    rows = np.ascontiguousarray(a, dtype=">u2" if depth == 16 else "u1")
    raw = rows.view("u1").reshape(a.shape[0], -1)
    step = 3 * depth // 8
    body = np.empty((a.shape[0], raw.shape[1] + 1), "u1")
    body[:, 0], body[:, 1 : step + 1] = 1, raw[:, :step]
    np.subtract(raw[:, step:], raw[:, :-step], out=body[:, step + 1 :])  # PNG Sub wraps modulo 256
    head = struct.pack(">IIBBBBB", a.shape[1], a.shape[0], depth, 2, 0, 0, 0)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"sRGB", b"\0")
        + png_chunks(provenance, wcs)
        + chunk(b"IDAT", compress_rows(body))
        + chunk(b"IEND", b"")
    )
    return Path(path)
