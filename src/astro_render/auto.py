"""An automatic grade for three bands, and nine looks that print from it.

    import astro_render as ar
    picture = ar.auto_grade([short, middle, long])              # any flux unit, NaN where nothing was measured
    picture = ar.auto_grade([short, middle, long], look="obsidian_prism")

Every setting is read from the picture: the sky level of each band, the softening of the asinh curve,
the pivot and contrast, the detail, and the two colour axes. Then two guards act on colour. One lowers
the chroma in dark sky and in highlights. The other holds violet, cyan, electric blue and acid green
below the level at which they look like neon, while copper and gold may go further.

The colours are relative. Each axis is centred on the typical band ratio of the bright parts and scaled
to its spread, so the same colour in two pictures does not mean the same ratio. The result is for looking
at; flux cannot be recovered from it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ._color import LUMA, dot3, linear_to_oklab, oklab_to_linear, to_display, to_linear
from ._filters import (
    blur,
    bright_peaks,
    disc,
    fill_from_rim,
    fit_gamut,
    glow,
    grain,
    ray,
    red_halo,
    small_gaps,
    smoothstep,
    wide_blur,
)
from .grade import to8, to16

__all__ = ["LOOKS", "auto_grade"]

ORDER = ("accent", "core", "gas")  # short, middle and long band


@dataclass
class _Negative:
    """The graded picture before it is printed in a look."""

    light: np.ndarray  # OKLab lightness, 0 to 1
    ab: np.ndarray  # OKLab colour axes
    over: np.ndarray  # light above display white, 0 where nothing is brighter
    stars: np.ndarray  # 0 to 1: how much of the pixel is a star
    axis: np.ndarray  # -1 where the long band is strong, 1 where the short band is
    good: np.ndarray  # measured in every band

    @property
    def scene(self):
        """Linear light with the highlights put back above 1."""
        lab = np.dstack([self.light, self.ab])
        return oklab_to_linear(lab).clip(0) * (1 + self.over)[..., None]


# --------------------------------------------------------------------------- reading the bands
def stack_bands(bands):
    """Three float32 planes, short to long, from arrays or from (array, ink) pairs."""
    if not isinstance(bands, np.ndarray):
        bands = list(bands)
        pairs = [isinstance(q, (tuple, list)) and len(q) == 2 and np.ndim(q[0]) == 2 for q in bands]
        if bands and all(pairs):
            inks = [ink if isinstance(ink, str) else None for _, ink in bands]
            if set(inks) <= set(ORDER) and len(set(inks)) == len(inks):
                bands = sorted(bands, key=lambda q: ORDER.index(q[1]))
            bands = [a for a, _ in bands]
    planes = [np.asarray(a, "f4") for a in bands]
    if len(planes) not in (2, 3) or any(p.ndim != 2 for p in planes):
        raise ValueError(
            "expected two or three 2-D bands, from the shortest wavelength to the longest; "
            "use grade_bands() or colorize() for one band, and average bands that belong together"
        )
    if len({p.shape for p in planes}) != 1:
        raise ValueError("the bands must have the same shape; put them on one grid first")
    if min(planes[0].shape) < 32:
        raise ValueError("the picture is too small to grade; it needs 32 pixels or more per side")
    if not np.isfinite(planes).all(0).any():
        raise ValueError("no pixel was measured in every band")
    return planes


def _sky(x, good, black):
    """Black point and pixel-to-pixel noise of one band.

    The black point is the mode of the faint half after clipping. With black, a percentile of the
    band averaged over 8 x 8 pixels is used instead."""
    d = (x[:, 1:] - x[:, :-1])[good[:, 1:] & good[:, :-1]]
    noise = float(1.4826 * np.median(abs(d)) / np.sqrt(2) + 1e-12) if d.size else 1e-12
    if black is not None:
        h, w = (n // 8 * 8 for n in x.shape)
        cells = lambda a: a[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3))  # noqa: E731
        whole = cells(good.astype("f4")) == 1
        found = cells(np.where(good, x, 0))[whole] if whole.any() else x[good]
        return float(np.percentile(found, black)), noise
    v = x[good]
    v = v[:: max(1, v.size // 400_000)]
    v = v[v <= np.percentile(v, 60)]
    for _ in range(8):
        middle = np.median(v)
        spread = 1.4826 * np.median(abs(v - middle))
        kept = v[abs(v - middle) < 2.5 * spread + 1e-12]
        if len(kept) == len(v) or len(kept) < 200:
            break
        v = kept
    return float(2.5 * np.median(v) - 1.5 * v.mean()), noise


def _fill_specks(planes):
    """Fill dead pixels and overloaded cores from their rims, so that only real borders fade out."""
    small = small_gaps(~np.isfinite(planes).all(0))
    if not small.any():
        return planes
    rim = ndimage.binary_dilation(small, np.ones((5, 5)))
    return np.stack([np.where(small | np.isfinite(p), fill_from_rim(p, rim), p) for p in planes])


def _find_stars(light, noise, most=500):
    """Soft mask of point sources: local peaks that are round, sharp, bright against the ring around
    them, and alone. Knots of gas fail at least one of these."""
    base = blur(ndimage.grey_opening(light, footprint=disc(6)), 3)
    top = np.maximum(light - base, 0)
    h, w = light.shape
    ys, xs = np.nonzero(
        (light == ndimage.maximum_filter(light, 9)) & (top > 10 * noise) & (top > 0.5 * light)
    )
    inside = (ys > 9) & (xs > 9) & (ys < h - 10) & (xs < w - 10)
    ys, xs = ys[inside], xs[inside]
    first = np.argsort(-top[ys, xs])[:12000]
    ys, xs = ys[first], xs[first]
    mask = np.zeros_like(light)
    if not len(ys):
        return mask
    r = np.arange(-9, 10)
    cut = top[ys[:, None, None] + r[None, :, None], xs[:, None, None] + r[None, None, :]]
    yy, xx = np.meshgrid(r, r, indexing="ij")
    rr = np.hypot(yy, xx)
    core = cut * (rr <= 3.5)
    ring = (rr > 5) & (rr <= 9)
    total = core.sum((1, 2)) + 1e-9
    cy, cx = (core * yy).sum((1, 2)) / total, (core * xx).sum((1, 2)) / total
    dy, dx = yy[None] - cy[:, None, None], xx[None] - cx[:, None, None]
    a, b, c = ((core * q).sum((1, 2)) / total for q in (dy * dy, dx * dx, dx * dy))
    split = np.sqrt((a - b) ** 2 + 4 * c * c)
    peak = cut[:, 9, 9]
    good = (a + b - split) / (a + b + split + 1e-9) > 0.72
    good &= np.sqrt((a + b) / 2) < 1.75
    good &= np.percentile(cut[:, ring], 85, axis=1) / (peak + 1e-9) < 0.10
    good &= np.hypot(cy, cx) < 0.8
    for q in np.flatnonzero(good)[:most]:
        n = round(3.0 + 2.6 * float(np.log1p(peak[q] * 2.0)))
        y0, y1, x0, x1 = max(ys[q] - n, 0), ys[q] + n + 1, max(xs[q] - n, 0), xs[q] + n + 1
        part = mask[y0:y1, x0:x1]
        part[disc(n)[y0 - ys[q] + n :, x0 - xs[q] + n :][: part.shape[0], : part.shape[1]]] = 1
    return (blur(mask, 1.2) * smoothstep(0.10, 0.45, top / (light + 1e-6))).clip(0, 1)


# --------------------------------------------------------------------------- curves and colour guards
def _pivot(x, at, contrast):
    """Contrast around a pivot: that slope at the pivot, fixed ends, no clipping."""
    x = np.clip(x, 0, 1)
    low, high = at * (x / at) ** contrast, 1 - (1 - at) * ((1 - x) / (1 - at)) ** contrast
    return np.where(x < at, low, high).astype("f4")


def _roll_off(x, knee=0.74, top=0.972):
    """Highlights bend toward top and never reach it."""
    y = np.maximum(x - knee, 0) / (top - knee)
    return np.where(x > knee, knee + (top - knee) * (1 - np.exp(-y)), x).astype("f4")


def _polar(ab):
    return np.hypot(ab[..., 0], ab[..., 1]) + 1e-9, np.degrees(np.arctan2(ab[..., 1], ab[..., 0])) % 360


def _protect(ab, scale=1.0):
    """Hold the chroma of each hue below a limit, softly. Copper and gold may reach 0.153, others 0.068."""
    chroma, hue = _polar(ab)
    warm = smoothstep(8, 26, hue) * (1 - smoothstep(108, 128, hue))
    limit = (0.068 + 0.085 * warm) * scale
    knee = 0.6 * limit
    held = np.where(chroma > knee, knee + (limit - knee) * np.tanh((chroma - knee) / (limit - knee)), chroma)
    return ab * (held / chroma)[..., None]


def _negative(planes, detail, black):
    planes = _fill_specks(np.stack(planes))
    good = np.isfinite(planes).all(0)
    n = planes.shape[-1]
    # black balance and one white per band, so that no band leads by its unit
    sky = [_sky(np.where(good, p, 0), good, black) for p in planes]
    x = np.stack([np.where(good, p - s[0], 0) for p, s in zip(planes, sky)])
    white = np.array([np.percentile(p[good], 99.6) for p in x], "f4")
    if not (white > 0).all():
        raise ValueError(f"band {int(np.argmin(white > 0)) + 1} is flat: nothing rises above its sky")
    x /= white[:, None, None]
    noise = np.array([s[1] for s in sky]) / white
    if len(x) == 2:  # the missing middle band is the mean of its neighbours
        x = np.stack([x[0], x.mean(0), x[1]])
        noise = np.array([noise[0], np.hypot(*noise) / 2, noise[1]])
    mean = x.mean(0)
    faint = float(np.sqrt((noise**2).sum()) / 3)
    edge = np.ones_like(mean)
    if (~good).mean() > 0.02:
        edge = smoothstep(0, 0.045 * n, ndimage.distance_transform_edt(np.pad(good, 1))[1:-1, 1:-1])

    # flux to an asinh scale whose softening puts the typical lit pixel at middle grey
    lit = good & (mean > max(4 * faint, float(np.percentile(mean[good], 55))))
    if lit.sum() < 50:
        raise ValueError("almost nothing rises above the noise; check the bands or pass black=")
    typical = float(np.median(mean[lit]))
    low, high = 1e-4, 3.0
    for _ in range(40):
        soft = np.sqrt(low * high)
        darker = np.arcsinh(typical / soft) / np.arcsinh(1 / soft) > 0.40
        low, high = (soft, high) if darker else (low, soft)
    soft = max(soft, 0.8 * faint)

    def scale(v):
        return np.arcsinh(v / soft) / np.arcsinh(1 / soft)

    floor = scale(1.2 * faint)
    light = np.maximum(scale(np.maximum(mean, 0)) - floor, 0) / (1 - floor)

    # pivot from the lit pixels, contrast from their spread
    pivot = float(np.clip(np.median(light[lit]), 0.25, 0.6))
    spread = float(np.subtract(*np.percentile(light[lit], [84, 16])))
    contrast = float(np.clip(1.10 + 0.9 * (0.34 - spread), 1.02, 1.45))
    light = np.where(light <= 1, _pivot(light, pivot, contrast), light)

    # midtone detail on three scales, bounded so that no edge gets a halo
    amount = max(float(np.clip(0.55 - 0.5 * spread, 0.2, 0.5)) + detail, 0)
    trust = smoothstep(2, 14, blur(np.maximum(mean, 0), 1.5) / (faint + 1e-9))
    fine = sum(
        w * 0.10 * np.tanh((light - wide_blur(light, s)) / 0.10)
        for s, w in ((1.6, 0.5), (5, 0.6), (16, 0.45))
    )
    light = light + amount * fine * trust * (4 * light * (1 - light)).clip(0, 1)
    light = _roll_off(np.maximum(light, 0)) * edge

    # colour: two log band ratios become the two opponent axes
    calm = np.stack([blur(p, 2.2) for p in x])
    q = np.maximum(x * trust + calm * (1 - trust), 0) + 2.0 * noise[:, None, None] + 0.004
    u, v = np.log(q[0] / q[2]), np.log(q[1] / np.sqrt(q[0] * q[2]))
    use = lit & (mean > np.percentile(mean[good], 75))
    t, r = (
        np.tanh((a - np.median(a[use])) / (np.subtract(*np.percentile(a[use], [90, 10])) / 2 + 0.05))
        for a in (u, v)
    )
    ab = np.float32([0.004, 0.020])  # a neutral picture is a little warm
    for side, hue, chroma in ((-t, 50, 0.112), (t, 249, 0.092), (r, 100, 0.028), (-r, 25, 0.026)):
        ab = ab + np.maximum(side, 0)[..., None] * ray(hue) * chroma
    stars = _find_stars(np.maximum(mean, 0), faint)
    ab = _protect(ab * (1 - 0.42 * stars[..., None]))
    # no colour in black sky, all of it in the midtones, pearl in the highlights
    ab = ab * (smoothstep(0.10, 0.34, light) * (1 - 0.80 * smoothstep(0.80, 0.97, light)))[..., None]
    over = blur(3.0 * np.log1p(np.maximum(mean - 1, 0)) * edge, 1.6)
    parts = (light, ab, over, stars, t)
    return _Negative(*(a.astype("f4") for a in parts), good)


# --------------------------------------------------------------------------- looks on true black
def _true_black(g, toe, power, acutance):
    """Lightness with faint sky locked to zero, a little sharper in the midtones."""
    x = np.clip((g.light - toe) / (1 - toe), 0, 1)
    light = _roll_off((x * smoothstep(0, 0.045, x)) ** power, 0.76, 0.982)
    middle = smoothstep(0.08, 0.28, light) * (1 - smoothstep(0.82, 0.96, light))
    return np.clip(light + acutance * (light - blur(light, 2.2)) * middle, 0, 0.985).astype("f4")


def _tint(light, ab, gain, start, fade):
    """Chroma against lightness and hue, then display RGB."""
    ab = ab * (gain * smoothstep(start, 0.28, light) * (1 - fade * smoothstep(0.80, 0.98, light)))[..., None]
    chroma, hue = _polar(ab)
    limit = 0.064 + 0.095 * smoothstep(10, 28, hue) * (1 - smoothstep(104, 122, hue))
    ab = _protect(ab * (limit * np.tanh(chroma / limit) / chroma)[..., None], 0.98)
    return to_display(fit_gamut(np.dstack([light, ab])))


def _prism(g):
    return _tint(_true_black(g, 0.025, 1.02, 0.16), g.ab, 1.28, 0.05, 0.65)


def _natural(g):
    """True black sky with restrained, faithful band-ratio colour."""
    return _tint(_true_black(g, 0.022, 1.00, 0.12), g.ab, 1.02, 0.045, 0.58)


def _jewel(warm, middle, cool, keep, toe, power, acutance, fade):
    """A look that recolours the band axis: long, balanced and short light get a (hue, chroma) each.

    keep is the share of the automatic colour that stays."""

    def render(g):
        light = _true_black(g, toe, power, acutance)
        parts = (
            (np.clip(-g.axis, 0, 1) ** 0.85, warm),
            (np.clip(g.axis, 0, 1) ** 0.85, cool),
            (np.clip(1 - abs(g.axis), 0, 1) * smoothstep(0.20, 0.65, light), middle),
        )
        new = sum(w[..., None] * ray(hue) * chroma for w, (hue, chroma) in parts)
        return _tint(light, (1 - keep) * new + keep * g.ab, 1.08, 0.055, fade)

    return render


# --------------------------------------------------------------------------- looks after photographic prints
def _projection_print(g, seed=3):
    """Slate shadows, warm midtones, a soft cream shoulder, a red halo and grain in the midtones."""
    h, w = g.light.shape
    k = h / 1080
    light = red_halo(g.scene, 0.62, 0.20, 7.5 * k)
    lab = linear_to_oklab(glow(light, 0.9, 0.16, reach=max(1, k)).clip(0))

    def density(luminance):
        return 1 / (1 + np.exp(-0.86 * (np.log2(luminance + 0.0016) + 2.35)))

    low, high = density(0.0), density(1.25 - 0.0016)
    p = 0.150 + 0.790 * np.clip((density(lab[..., 0] ** 3) - low) / (high - low), 0, 1.03) ** 0.86
    p = p - 0.55 * np.maximum(_polar(lab[..., 1:])[0] - 0.03, 0) * smoothstep(
        0.2, 0.6, p
    )  # dense dyes are dark
    toe, shoulder = 1 - smoothstep(0.12, 0.42, p), smoothstep(0.62, 0.92, p)
    middle = smoothstep(0.22, 0.5, p) * (1 - smoothstep(0.62, 0.88, p))
    chroma, _ = _polar(lab[..., 1:])
    chroma = chroma * 0.62 * smoothstep(0.12, 0.40, p) * (1 - 0.62 * shoulder)
    angle = np.arctan2(lab[..., 2], lab[..., 1])  # orange turns toward brick, blue toward slate green
    turn = np.where(lab[..., 2] > 0, 9 * smoothstep(0.02, 0.06, chroma), 22 * smoothstep(0.01, 0.05, chroma))
    angle = angle - np.radians(turn)
    ab = np.dstack([chroma * np.cos(angle), chroma * np.sin(angle)])
    ab = (
        ab
        + toe[..., None] * ray(215) * 0.021
        + middle[..., None] * ray(62) * 0.022
        + shoulder[..., None] * ray(84) * 0.040
    )
    ab = _protect(ab, 0.97)
    most = np.exp(-(((p - 0.47) / 0.17) ** 2))
    yy, xx = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    p = (
        p * (1 - 0.16 * smoothstep(0.55, 1.5, np.hypot(yy, xx)))
        + grain(p.shape, seed, 1.5 * k**0.5) * most * 0.017
    )
    speck = np.dstack([grain(p.shape, seed + i, 1.2 * k**0.5) for i in (1, 2)])
    return to_display(fit_gamut(np.dstack([p, ab + speck * (most * 0.0045)[..., None]])))


def _nodes(x, stops):
    """OKLCh stops (position, lightness, chroma, hue) joined by straight lines in OKLab."""
    s = np.float32(stops)
    lab = np.c_[s[:, 1], s[:, 2:3] * np.stack([ray(q) for q in s[:, 3]])]
    return np.stack([np.interp(x, s[:, 0], lab[:, i]) for i in range(3)], -1).astype("f4")


def _large_format(g):
    """True black, a steep climb out of it, molten amber to ivory, steel blue, and a thin flare on the brightest stars."""
    h, w = g.light.shape
    k = h / 1080
    lit = g.light[g.good & (g.light > 0.12)]
    base = _pivot(
        np.maximum(g.light - 0.035, 0) / 0.965, float(np.clip(np.median(lit), 0.3, 0.55)) + 0.03, 1.55
    )
    base = base + 0.30 * 0.08 * np.tanh((base - wide_blur(base, 14 * k)) / 0.08) * (
        4 * base * (1 - base)
    ).clip(0, 1)
    base = base.clip(0, 1)
    t = smoothstep(-0.35, 0.55, g.axis)[..., None]
    amber = ((0, 0, 0, 40), (0.16, 0.14, 0.022, 48), (0.40, 0.37, 0.066, 56), (0.62, 0.61, 0.092, 70), (0.82, 0.82, 0.066, 83), (1, 0.965, 0.026, 94))  # fmt: skip
    steel = ((0, 0, 0, 250), (0.16, 0.15, 0.012, 250), (0.40, 0.41, 0.030, 248), (0.62, 0.63, 0.032, 246), (0.82, 0.82, 0.018, 235), (1, 0.97, 0.010, 95))  # fmt: skip
    lab = _nodes(base, amber) * (1 - t) + _nodes(base, steel) * t
    lab[..., 1:] *= (1 - 0.75 * g.stars)[..., None]
    light = oklab_to_linear(lab).clip(0) * (1 + 1.6 * g.over)[..., None]
    # flares belong to stars on dark sky, not to knots of gas
    calm = wide_blur(g.light * (1 - g.stars), 12 * k)
    peaks = bright_peaks(
        dot3(light, LUMA) * (g.stars > 0.35) * (calm < 0.22), 0.0005, 4, 1.0, int(61 * k) | 1
    )
    light = light + _flare((h, w), peaks, 34 * k, 1.3 * k)[..., None] * np.float32([0.78, 0.88, 1.0])
    lab = linear_to_oklab(glow(light, 0.78, 0.26, knee=0.4, falloff=2.15, reach=max(1, k)))
    lab[..., 0] = _roll_off(lab[..., 0], 0.80, 0.982)
    lab[..., 1:] = _protect(lab[..., 1:] * (1 - 0.55 * smoothstep(0.86, 0.98, lab[..., 0]))[..., None])
    return to_display(fit_gamut(lab))


def _flare(shape, peaks, length, width):
    """Horizontal streak of a cylindrical lens at every peak."""
    out = np.zeros(shape, "f4")
    for y, x, v in peaks:
        n = int(width * 5) + 2
        y0, y1 = max(0, int(y) - n), min(shape[0], int(y) + n + 1)
        dy, dx = np.arange(y0, y1)[:, None] - y, abs(np.arange(shape[1])[None] - x)
        a = np.exp(-dx / (length * 0.45)) + 0.8 / (1 + (dx / (length * 0.06)) ** 2)
        a = a * np.clip(1 - dx / (length * 3), 0, 1) ** 2 * np.exp(-((dy / (width * (1 + dx / length))) ** 2))
        out[y0:y1] += (a * min(float(v), 7.0) * 0.022).astype("f4")
    return out


# --------------------------------------------------------------------------- a painted look
def _sample(a, y, x):
    """Values between pixels, computed in strips on several threads."""
    from concurrent.futures import ThreadPoolExecutor

    def run(rows):
        at = y[rows], x[rows]
        return np.dstack(
            [ndimage.map_coordinates(a[..., i], at, order=1, mode="reflect") for i in range(a.shape[2])]
        )

    edge = np.linspace(0, len(y), 17).astype(int)
    with ThreadPoolExecutor() as pool:
        return np.concatenate(list(pool.map(run, [slice(p, q) for p, q in zip(edge, edge[1:]) if q > p])))


def _strokes(a, vx, vy, steps):
    """Average along the flow: one brush stroke."""
    y0, x0 = np.mgrid[: a.shape[0], : a.shape[1]].astype("f4")
    flow = np.dstack([vx, vy])
    out, total = a.copy(), 1.0
    for sign in (1, -1):
        px, py, d = x0.copy(), y0.copy(), flow * sign
        for i in range(1, steps + 1):
            px, py = px + d[..., 0], py + d[..., 1]
            found = _sample(np.dstack([flow, a]), py, px)
            turn = np.where((found[..., :2] * d).sum(-1) < 0, -1, 1)[..., None]
            d = found[..., :2] * turn
            w = float(np.exp(-((i / steps) ** 2) * 1.6))
            out, total = out + w * found[..., 2:], total + w
    return (out / total).astype("f4")


def _dabs(a, radius):
    """Generalised Kuwahara filter: flat dabs of paint with firm edges. The first channel is lightness."""
    from scipy.signal import oaconvolve

    r = np.arange(-radius, radius + 1, dtype="f4")
    yy, xx = np.meshgrid(r, r, indexing="ij")
    base = np.exp(-(xx**2 + yy**2) / (2 * (radius * 0.5) ** 2)) * (xx**2 + yy**2 <= radius**2)
    angle = np.degrees(np.arctan2(yy, xx)) % 360
    padded = np.pad(
        np.dstack([a, a[..., 0] ** 2]), ((radius, radius), (radius, radius), (0, 0)), mode="symmetric"
    )
    top = bottom = 0
    for s in range(8):
        away = abs((angle - s * 45 + 180) % 360 - 180)
        k = (base * np.clip(1.4 - away / 45, 0, 1) + (xx**2 + yy**2 < 1) * 0.1).astype("f4")
        k = (k / k.sum())[::-1, ::-1]
        m = np.dstack([oaconvolve(padded[..., i], k, "valid") for i in range(padded.shape[2])]).astype("f4")
        w = (1 / (1 + 40 * np.sqrt(np.maximum(m[..., -1] - m[..., 0] ** 2, 0))) ** 8)[..., None]
        top, bottom = top + m[..., :-1] * w, bottom + w
    return top / bottom


# night indigo, cerulean and pale sky on one side; umber, ochre, peach and parchment on the other
_COOL = ((0, 0.185, 0.045, 266), (0.18, 0.270, 0.054, 262), (0.40, 0.43, 0.068, 254), (0.62, 0.61, 0.060, 243), (0.82, 0.80, 0.036, 225), (1, 0.940, 0.030, 100))  # fmt: skip
_WARM = ((0, 0.185, 0.045, 266), (0.18, 0.275, 0.038, 310), (0.36, 0.43, 0.050, 28), (0.58, 0.635, 0.076, 52), (0.80, 0.82, 0.070, 72), (1, 0.955, 0.040, 92))  # fmt: skip


def _painted_sky(g, seed=8):
    """Gouache night sky. Only the gas is painted; stars are lifted off first and put back sharp."""
    h, w = g.light.shape
    k = h / 1400
    hole = ndimage.binary_dilation(g.stars > 0.12, np.ones((5, 5)))
    gas = np.where(hole, blur(fill_from_rim(g.light, hole), 1.2), g.light)
    axis = blur(fill_from_rim(g.axis, hole), 2.0)
    smooth = blur(gas, 1.4)
    gy, gx = (ndimage.sobel(smooth, i, mode="mirror") for i in (0, 1))
    e, f, q = (blur(a, 5 * k * 1.0) for a in (gx * gx, gx * gy, gy * gy))
    theta = 0.5 * np.arctan2(2 * f, e - q) + np.pi / 2
    order = (np.sqrt((e - q) ** 2 + 4 * f * f) / (e + q + 1e-9)).astype("f4")
    vx, vy = np.cos(theta).astype("f4"), np.sin(theta).astype("f4")
    # long strokes only where the gas has a direction, dabs elsewhere
    a = np.dstack([gas, axis])
    firm = smoothstep(0.25, 0.75, blur(order, 4 * k))[..., None]
    a = (
        _dabs(a, max(4, round(6 * k))) * (1 - firm)
        + _dabs(_strokes(a, vx, vy, max(2, int(8 * k))), max(3, round(3 * k))) * firm
    )
    light, axis = a[..., 0], a[..., 1]
    steps = 7 * light  # tones are mixed in the pot: soft steps, not a ramp
    light = 0.45 * light + 0.55 * (np.floor(steps) + smoothstep(0.28, 0.72, steps - np.floor(steps))) / 7
    rng = np.random.default_rng(seed)

    def noise(s):
        b = wide_blur(rng.standard_normal((h, w), dtype="f4"), s)
        return b / b.std()

    bristle = _strokes(noise(0.8)[..., None], vx, vy, max(2, int(20 * k)))[..., 0]
    bristle /= bristle.std()
    wash = 0.5 * noise(60 * k) + 0.35 * noise(22 * k) + 0.15 * noise(8 * k)
    paper = noise(1.0)
    lit = smoothstep(0.12, 0.45, light)
    down = np.linspace(0, 1, h, dtype="f4")[:, None]
    x = light + (0.020 * wash + 0.030 * (down - 0.35)) * (1 - lit)
    x = x + lit * (0.014 * bristle * smoothstep(0.2, 0.7, order) + 0.008 * bristle + 0.012 * paper)
    x = np.clip(0.02 + x * 0.98, 0, 1)
    t = smoothstep(-0.55, 0.45, axis + 0.05 * wash)[..., None]
    lab = _nodes(x, _WARM) * (1 - t) + _nodes(x, _COOL) * t
    # dry brush: parchment shows on the lit side of a stroke
    dry = smoothstep(0.9, 2.0, bristle) * smoothstep(
        0.015, 0.06, np.maximum(light - blur(light, 6 * k), 0) * lit
    )
    lab = lab + (_nodes(np.float32([[0.97]]), _WARM) - lab) * (0.40 * dry[..., None])
    lab[..., 1:] = _protect(lab[..., 1:], 0.98)
    # stars: sharp dots of white gouache, without the noise around them
    dot = blur(np.clip(g.light - gas, 0, 1) * smoothstep(0.05, 0.4, g.stars), 0.7)
    dot = dot * smoothstep(0.10, 0.22, dot)
    white = oklab_to_linear(np.float32([0.965, 0.002, 0.026]))
    cover = np.clip(dot * 1.7, 0, 1)[..., None]
    paint = oklab_to_linear(lab).clip(0) * (1 - cover) + white * cover
    lab = linear_to_oklab(paint)
    lab[..., 0] = lab[..., 0].clip(0, 0.972)
    lab[..., 1:] = _protect(lab[..., 1:], 0.98)
    return to_display(fit_gamut(lab))


#: Every look by name. None and "auto" give the plain automatic grade.
LOOKS = {
    "auto": lambda g: to_display(fit_gamut(np.dstack([g.light, g.ab]))),
    "obsidian_prism": _jewel((34, 0.175), (86, 0.048), (246, 0.088), 0.45, 0.028, 1.02, 0.18, 0.62),
    "natural": _natural,
    "prism": _prism,
    "cathedral_void": _jewel((28, 0.175), (56, 0.055), (234, 0.082), 0.22, 0.035, 1.08, 0.17, 0.66),
    "molten_void": _jewel((58, 0.155), (80, 0.075), (242, 0.042), 0.15, 0.036, 1.08, 0.15, 0.52),
    "slide_1970_void": _jewel((26, 0.162), (78, 0.038), (250, 0.086), 0.35, 0.030, 1.05, 0.19, 0.70),
    "deep_space_void": _jewel((44, 0.170), (74, 0.065), (238, 0.078), 0.25, 0.032, 1.06, 0.16, 0.58),
    "projection_print": _projection_print,
    "painted_sky": _painted_sky,
    "large_format": _large_format,
}


def auto_grade(bands, *, look=None, detail=0.0, bits=None, black=None, linear=False):
    """Grade two or three bands without settings and return display RGB, 0 to 1.

    bands runs from the shortest wavelength to the longest: a list of 2-D arrays on one grid, an array
    of shape (3, height, width), or the (array, ink) pairs of grade_bands(), whose inks accent, core
    and gas then only set the order. NaN marks pixels that were not measured; small gaps are filled from
    their rims and wide ones fade to black.

    look is a name in LOOKS. "auto", the same as None, is the plain grade. "obsidian_prism", "prism",
    "cathedral_void", "molten_void", "slide_1970_void" and "deep_space_void" sit on true black.
    "projection_print" and "large_format" add glow, and grain or a lens flare on the brightest stars, and
    "painted_sky" paints over fine structure: these three draw things that are not in the data.

    detail is added to the local contrast that the picture asks for; below 0 it is softer. bits=8 or
    bits=16 returns whole numbers ready for write_png(). black sets the black point of every band to a
    percentile of its smoothed values. Use it, at about 1 to 3, when cloud fills the field: without empty
    sky, the grade would take the darkest cloud for sky.

    linear=True returns linear light instead, equal to the picture up to display white and brighter
    than 1 in the highlights, for write_hdr_png() and write_hdr_mp4()."""
    look = look or "auto"
    if look not in LOOKS:
        raise ValueError(f"unknown look {look!r}; choose from {', '.join(LOOKS)}")
    if bits not in (None, 8, 16):
        raise ValueError("bits must be 8, 16 or None")
    if linear and bits:
        raise ValueError("linear light goes above 1 and has no 8-bit or 16-bit form")
    g = _negative(stack_bands(bands), detail, black)
    rgb = LOOKS[look](g)
    if look not in ("projection_print", "painted_sky"):  # paper has no black
        rgb = np.where(g.good[..., None], rgb, 0)
    rgb = rgb.astype("f4")
    if linear:
        return (to_linear(rgb) * (1 + g.over**2 / (g.over + 2.5))[..., None]).astype("f4")
    return rgb if bits is None else to8(rgb) if bits == 8 else to16(rgb)
