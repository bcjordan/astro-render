"""Fourteen finished styles: grade_bands(bands, palette="cobalt_ember") prints in the style of that name.

There are two kinds. An ink style adds the bands, sets the lightness of a pixel from the sum, and its
colour from the share of light in each band, as an average of the four inks of the palette. Those inks
have the same lightness, so no band drowns another, and mixtures lie on straight lines between inks:
blue and orange meet in grey, not in pink or green. Two settings come from the data: a gain per band,
like white balance, and a contrast that spreads the band ratios over the inks.

A film style sorts the light into three classes, from long-band to short-band, by the ratio of the
outer bands. Each class follows its own path of chroma and hue through the shadows, midtones and
highlights. Glow and grain, and spikes or streaks on the brightest stars, are drawn on top. Those are
effects of a lens and a film, not data; effects=False leaves them out.

Name a tone, as in grade_bands(bands, "ratio", palette="cobalt_ember"), to use only the inks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import grade
from ._color import LUMA, dot3, linear_to_oklab, namespace, oklab_to_linear, to_display, to_linear
from ._filters import blur, fill_from_rim, smoothstep, wide_blur
from .palettes import PALETTES

__all__ = ["FILMS", "INK_STYLES", "STYLES", "render", "settings"]

ORDER = ("accent", "core", "gas")


def _lab(lch):
    lightness, chroma, hue = lch
    h = np.radians(hue)
    return np.float32([lightness, chroma * np.cos(h), chroma * np.sin(h)])


# --------------------------------------------------------------------------- ink styles
@dataclass(frozen=True)
class InkStyle:
    """How a palette is printed. ground is the colour of no light, highlight that of full light (OKLCh)."""

    ground: tuple
    highlight: tuple
    tone: str = "lupton"
    exposure: float = 0.0  # stops
    contrast: float = 1.0  # above 1 deepens the shadows
    detail: float = 0.0  # local contrast
    grain: float = 0.0  # spread of the noise in lightness
    halo: float = 0.0  # warm glow around bright points
    fade_from: float = 0.80  # lightness at which colour begins to give way to the highlight
    tint_to: float = 0.38  # lightness up to which the colour of the ground still shows


# fmt: off
INK_STYLES = dict(
    slide_film_1970=InkStyle((0.085, 0.012, 30), (0.950, 0.060, 88), "filmic", -0.4, 1.65, 0.20, 0.007, 0.25, 0.62),
    cobalt_ember=InkStyle((0.050, 0.010, 252), (0.965, 0.022, 88), detail=0.20, fade_from=0.88),
    verdigris_amber=InkStyle((0.095, 0.022, 190), (0.960, 0.028, 92), contrast=1.05, detail=0.25),
    cinnabar_ink=InkStyle((0.150, 0.005, 60), (0.940, 0.040, 82), "agx", -0.7, 1.85, 0.30, fade_from=0.58),
    glass_plate=InkStyle((0.115, 0.010, 70), (0.955, 0.020, 92), "filmic", -0.5, 1.55, 0.15, 0.017, 0.45, 0.74),
    cyanotype_plate=InkStyle((0.175, 0.055, 252), (0.965, 0.022, 92), contrast=1.1, detail=0.25, grain=0.006, fade_from=0.7),
    nordic_glacial=InkStyle((0.120, 0.020, 236), (0.970, 0.007, 230), contrast=1.1, detail=0.40),
    terracotta_sage=InkStyle((0.175, 0.026, 58), (0.945, 0.034, 84), "filmic", -0.6, 1.8, 0.25, 0.008, 0.0, 0.72, 0.45),
    titanium_mono=InkStyle((0.085, 0.010, 250), (0.975, 0.010, 88), "lupton", 0.4, 1.5, 0.60, fade_from=0.86),
    velvet_brass=InkStyle((0.075, 0.012, 55), (0.965, 0.038, 94), "agx", -0.3, 1.95, 0.50),
)
# fmt: on


def _limit(lab):
    """Hold the chroma of each hue below a ceiling, with a soft knee at 80% of it.

    Violet, pink, teal and green stay below 0.074, slate to cobalt blue may reach 0.13, warm hues 0.17."""
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b) + 1e-7
    hue = np.degrees(np.arctan2(b, a)) % 360

    def bump(start, full, end, stop):
        q = np.minimum(
            np.clip((hue - start) / (full - start), 0, 1), np.clip((stop - hue) / (stop - end), 0, 1)
        )
        return q * q * (3 - 2 * q)

    cap = 0.074 + 0.096 * bump(8, 26, 100, 124) + 0.056 * bump(226, 234, 249, 254)
    knee = 0.8 * cap
    held = np.where(chroma > knee, knee + (cap - knee) * np.tanh((chroma - knee) / (cap - knee)), chroma)
    k = held / chroma
    return np.stack([lab[..., 0], a * k, b * k], -1)


def _show(lab):
    """OKLab to display RGB. Colour a screen cannot show loses chroma, not lightness."""
    rgb = oklab_to_linear(_limit(lab))
    grey = np.clip(dot3(rgb, LUMA), 0, 1)[..., None]
    high, low = rgb.max(-1, keepdims=True), rgb.min(-1, keepdims=True)
    k = np.minimum((1 - grey) / np.maximum(high - grey, 1e-6), grey / np.maximum(grey - low, 1e-6))
    rgb = grey + (rgb - grey) * np.clip(k, 0, 1)
    return np.clip(to_display(np.clip(rgb, 0, 1)), 0, grade.CEILING).astype("f4")


def _halo(light, s):
    """Warm glow around bright points: light that passed the emulsion and came back from the glass."""
    unit = max(light.shape[:2]) / 1600
    y = dot3(light, LUMA)
    points = np.maximum(y - 0.35 - wide_blur(y, 14 * unit), 0)
    ring = blur(points, 3.2 * unit) + 0.8 * wide_blur(points, 9 * unit)
    return light + s.halo * ring[..., None] * oklab_to_linear(_lab((0.75, 0.13, 52))).clip(0)


def _finish(lab, s, effects, seed):
    if effects and s.halo:
        lab = linear_to_oklab(_halo(np.maximum(oklab_to_linear(_limit(lab)), 0), s))
    if effects and s.grain:
        noise = np.random.default_rng(seed).standard_normal(lab.shape[:2], dtype="f4")
        noise = blur(noise, 0.7 * max(1, max(lab.shape[:2]) / 1600))
        light = np.clip(lab[..., 0], 0, 1)
        lab = lab.copy()
        lab[..., 0] += s.grain * noise / noise.std() * (0.35 + 2.6 * light * (1 - light))
    return _show(lab)


def _curve(y, tone, exposure, contrast):
    """Total light to lightness, 0 to 1, through a tone curve applied to brightness only."""
    y = y * y / (y + 0.02) * 2.0**exposure  # light below about 0.02 sinks into the ground
    if tone == "lupton":
        grey = grade.lupton(np.repeat((y * 1.6)[..., None], 3, -1))
    else:
        curve, gain = (grade.agx, 0.9) if tone == "agx" else (grade.filmic, 1.15)
        grey = curve(np.repeat((gain * grade.stretch(y, 0, 1, 14, 1.9))[..., None], 3, -1))
    return np.clip(np.cbrt(to_linear(dot3(grey, LUMA))) / grade.CEILING, 0, 1) ** contrast


def _measure(a, balance, separation):
    """Exposure, gain per band and contrast of the ratios, from the brighter fifth of the pixels."""
    total = sum(a)
    some = total[total > 0]
    if not some.size:
        return 0.0, [1.0] * len(a), 1.0
    bright = total > np.percentile(some, 80)
    exposure = float(np.clip(0.6 * np.log2(1.1 / max(float(np.percentile(some, 92)), 1e-6)), -3, 4))
    logs = [np.log(q[bright] + 0.02) for q in a]
    middle = np.array([float(np.median(q)) for q in logs])
    if balance is None:
        balance = np.clip(np.exp(0.85 * (middle.mean() - middle)), 0.3, 3.0)
    if separation is None:
        spread = [float(np.std(p - q)) for i, p in enumerate(logs) for q in logs[i + 1 :]]
        separation = float(np.clip(1.15 / max([*spread, 1e-3]), 1.0, 3.2)) if spread else 1.0
    return exposure, [float(v) for v in np.broadcast_to(balance, len(a))], float(separation)


def _ink_print(
    light, inks, palette, exposure=None, balance=None, separation=None, detail=None, effects=True, seed=7
):
    s, colours = INK_STYLES[palette], PALETTES[palette].inks
    found, gains, power = _measure(light, balance, separation)
    total = sum(light)
    detail = s.detail if detail is None else detail
    if detail:
        sharp = grade.local_contrast(np.repeat(total[..., None], 3, -1), detail, ref=total.shape[1] / 2560)
        total = sharp[..., 0]
    y = _curve(total, s.tone, s.exposure + (found if exposure is None else exposure), s.contrast)
    # the share of each band, sharpened; faint pixels fall back to an even mixture
    share = [(g * q + 0.02) ** power for g, q in zip(gains, light)]
    whole = sum(share)
    ground, top = _lab(s.ground), _lab(s.highlight)
    up = smoothstep(0, s.tint_to, y)  # from the tint of the ground to the inks
    fade = np.clip((y - s.fade_from) / (1.02 - s.fade_from), 0, 1) ** 1.4
    lab = [ground[0] + (top[0] - ground[0]) * y]
    tint = [linear_to_oklab(np.float32(colours[i] if isinstance(i, str) else i)) for i in inks]
    for k in (1, 2):
        mix = sum(w * float(t[k]) for w, t in zip(share, tint)) / whole
        mix = mix * (0.55 + 0.45 * np.clip(y / 0.6, 0, 1))  # dark colour is quieter
        mix = mix + (float(top[k]) - mix) * fade
        lab.append(float(ground[k]) * (1 - up) + mix * up)
    return _finish(np.stack(lab, -1).astype("f4"), s, effects, seed)


def _one_ink_band(x, palette, effects, seed):
    """One band through the ramp of an ink style, on the ground of that style."""
    s, ramp = INK_STYLES[palette], PALETTES[palette].ramp
    lab = grade._node_ramp(np.linspace(0, 1, 2048), ((0, *s.ground), *ramp[1:]))
    lab[0] = _lab(s.ground)
    v = np.clip(np.nan_to_num(x), 0, 1) * 2047
    found = np.stack([np.interp(v, np.arange(2048), lab[:, i]) for i in range(3)], -1)
    return _finish(found.astype("f4"), s, effects, seed)


# --------------------------------------------------------------------------- film styles
@dataclass(frozen=True)
class Film:
    """A film style. The paths give (chroma, hue) at the eight lightness stops in STOPS."""

    floor: float  # lightness of black
    floor_ab: tuple
    top: float
    tone: tuple  # share of the way from floor to top at eight even steps of brightness
    short: tuple
    middle: tuple
    long: tuple
    detail: tuple  # local contrast at three sizes
    lanes: float  # how much darker dust lanes get
    bloom: tuple  # (size as a share of the height, strength)
    grain: float
    star: tuple  # OKLab colour of stars
    stretch: float = 1.0  # above 1 the glow is wider than tall
    softness: float = 0.0  # blur of the whole picture, as a share of the height
    vignette: float = 0.0
    glint: str = ""  # "spike" or "streak" on the brightest stars
    halo: tuple = (1.0, 1.0, 1.0)  # colour of the glow
    coarse: float = 0.0  # size of the grain; 0 is one pixel


STOPS = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.88, 1.0)
# fmt: off
FILMS = dict(
    sapphire_crimson=Film(
        0.0, (0, 0), 0.985, (0, 0.10, 0.30, 0.52, 0.70, 0.84, 0.94, 1),
        ((0, 268), (0.055, 265), (0.088, 261), (0.108, 256), (0.120, 247), (0.112, 236), (0.066, 228), (0, 225)),
        ((0, 295), (0.050, 300), (0.084, 312), (0.112, 324), (0.108, 335), (0.082, 352), (0.044, 390), (0, 420)),
        ((0, 8), (0.066, 16), (0.116, 24), (0.142, 31), (0.142, 42), (0.120, 57), (0.070, 74), (0, 80)),
        (0.55, 0.45, 0.30), 0.50, ((0.006, 0.10), (0.030, 0.06)), 0.0022, (0.968, -0.006, -0.012), glint="spike"),
    molten_amber=Film(
        0.115, (-0.008, 0.008), 0.978, (0, 0.13, 0.30, 0.49, 0.69, 0.86, 0.955, 1),
        ((0.011, 135), (0.018, 74), (0.038, 64), (0.050, 61), (0.054, 63), (0.054, 68), (0.038, 80), (0.024, 92)),
        ((0.011, 135), (0.022, 70), (0.047, 62), (0.063, 59), (0.067, 60), (0.063, 66), (0.042, 79), (0.025, 92)),
        ((0.011, 135), (0.026, 66), (0.056, 61), (0.079, 59), (0.085, 60), (0.076, 67), (0.047, 78), (0.026, 92)),
        (0.70, 0.35, 0.15), 0.25, ((0.004, 0.10), (0.016, 0.15), (0.055, 0.17), (0.130, 0.17)), 0.0050,
        (0.93, -0.004, -0.016), stretch=1.8, vignette=0.10, coarse=0.50),
    cathedral_dust=Film(
        0.075, (0.010, 0.002), 0.985, (0, 0.11, 0.27, 0.45, 0.62, 0.79, 0.92, 1),
        ((0.012, 300), (0.032, 268), (0.050, 245), (0.062, 236), (0.064, 232), (0.056, 227), (0.032, 223), (0.004, 222)),
        ((0.012, 10), (0.045, 18), (0.078, 34), (0.092, 52), (0.098, 66), (0.092, 77), (0.060, 84), (0.010, 88)),
        ((0.014, 8), (0.068, 18), (0.116, 24), (0.140, 31), (0.136, 46), (0.122, 66), (0.080, 80), (0.015, 86)),
        (0.25, 0.40, 0.45), 0.85, ((0.010, 0.12), (0.045, 0.13)), 0.0035, (0.975, 0.002, -0.012),
        stretch=1.25, softness=0.0004, vignette=0.35, glint="streak"),
    archival_1980=Film(
        0.200, (-0.006, 0.012), 0.955, (0, 0.16, 0.31, 0.46, 0.61, 0.76, 0.89, 1),
        ((0.013, 115), (0.014, 150), (0.026, 205), (0.036, 214), (0.036, 212), (0.026, 200), (0.016, 120), (0.018, 98)),
        ((0.013, 115), (0.018, 95), (0.032, 82), (0.050, 80), (0.060, 82), (0.052, 87), (0.036, 93), (0.020, 97)),
        ((0.013, 115), (0.024, 72), (0.050, 58), (0.076, 62), (0.084, 70), (0.070, 80), (0.044, 90), (0.022, 96)),
        (0.0, 0.05, 0.10), 0.15, ((0.006, 0.24), (0.018, 0.24), (0.060, 0.16)), 0.0125, (0.95, -0.002, 0.026),
        softness=0.0017, vignette=0.28, halo=(1.12, 1.0, 0.80), coarse=0.72),
)
# fmt: on


def _classes(planes, levels, good, softening=None, colour_gain=1.0, balance=0.0):
    """Brightness after one shared asinh curve, and the shares of short, middling and long light."""
    x = np.stack([np.where(good, np.maximum((p - a) / (b - a), 0), 0) for p, (a, b) in zip(planes, levels)])
    mean = x.mean(0)
    if softening is None:  # the typical lit pixel lands at 0.33
        some = mean[good]
        typical = max(float(np.median(some[some > np.percentile(some, 55)])), 1e-4)
        low, high = 0.004, 1.0
        for _ in range(30):
            softening = np.sqrt(low * high)
            darker = np.arcsinh(typical / softening) / np.arcsinh(1 / softening) > 0.33
            low, high = (softening, high) if darker else (low, softening)
    light = np.arcsinh(mean / softening) / np.arcsinh(1 / softening)
    calm = [blur(p, 1.2) for p in (x[0], x[-1])]
    toe = min(0.02, softening)
    u = np.log((calm[0] + toe) / (calm[1] + toe))
    lit = u[good & (light > 0.25)]
    lit = lit if lit.size > 500 else u[good]
    centre = float(np.median(lit)) + balance
    width = max(float(np.percentile(abs(lit - np.median(lit)), 85)), 0.05)
    u = (u - centre) / width * colour_gain
    short, long = smoothstep(0, 0.95, u), smoothstep(0, 0.95, -u)
    return light.astype("f4"), np.stack([short, 1 - short - long, long], -1).astype("f4")


def _points(light, ref, most=8):
    """Compact bright points as (x, y, strength), brightest first."""
    s = max(1.0, ref)
    d = blur(light, s) - blur(light, 3.2 * s)
    y, x = np.nonzero((d == ndimage.maximum_filter(d, int(9 * s) | 1)) & (d > 0.09) & (light > 0.35))
    i = np.argsort(-d[y, x])[:most]
    return [(float(a), float(b), float(d[b, a])) for a, b in zip(x[i], y[i])]


def _glints(shape, points, kind, ref):
    """Four-point spikes, or a horizontal streak, on each point."""
    h, w = shape
    out = np.zeros(shape, "f4")
    for x, y, a in points:
        spike = kind == "spike"
        length = (10 + 52 * min(a, 1.6) if spike else 45 + 130 * min(a, 1.6)) * ref
        width, reach = (0.62 if spike else 0.85) * max(ref, 0.75), int(length * 3)
        x0, x1, y0, y1 = (
            max(0, int(x) - reach),
            min(w, int(x) + reach + 1),
            max(0, int(y) - reach),
            min(h, int(y) + reach + 1),
        )
        dx, dy = abs(np.arange(x0, x1) - x), abs(np.arange(y0, y1) - y)

        def arm(p, q, length=length, width=width):
            taper = width * (1 + 1.2 * np.exp(-p / (length * 0.12)))[None]
            return np.exp(-p / (length * 0.36))[None] * np.exp(-((q[:, None] / taper) ** 2))

        v = arm(dx, dy)
        if spike:
            v = v + arm(dy, dx).T
        else:
            v = v + 0.22 * np.exp(-dx / (length * 0.55))[None] * np.exp(-((dy[:, None] / (5 * width)) ** 2))
        out[y0:y1, x0:x1] += (v * min(a, 1.6)).astype("f4")
    return out


def _film_print(light, share, good, palette, detail=1.0, effects=True, seed=0):
    k = FILMS[palette]
    h, w = light.shape
    ref = h / 1000
    points = _points(light, ref) if effects and k.glint else []
    base, t = light, light
    for amount, s in zip(k.detail, (1.6, 5.0, 16.0)):
        if amount * detail > 0:
            fine = np.clip(base - wide_blur(base, s * ref), -0.16, 0.22)
            t = t + amount * detail * fine * smoothstep(0.02, 0.22, base)
    around = wide_blur(base, 22 * ref)
    lane = np.clip((around - blur(base, 2.5 * ref)) / (around + 0.06), 0, 1)
    t = np.maximum(t, 0) * (1 - k.lanes * lane)
    t = np.where(t > 0.8, 0.8 + 0.2 * np.tanh((t - 0.8) / 0.2 * 0.75), t)
    f = np.interp(t, np.linspace(0, 1, 8), k.tone).astype("f4")
    lightness = k.floor + (k.top - k.floor) * f
    ab = np.zeros((h, w, 2), "f4")
    for i, path in enumerate((k.short, k.middle, k.long)):
        chroma, hue = np.array(path, "f8").T
        hue = np.radians(np.interp(np.linspace(0, 1, 512), STOPS, np.unwrap(hue, period=360)))
        chroma = np.interp(np.linspace(0, 1, 512), STOPS, chroma)
        at = np.clip(lightness * 511, 0, 511).astype("i4")
        ab += share[..., i, None] * np.float32(np.c_[chroma * np.cos(hue), chroma * np.sin(hue)])[at]
    dim = smoothstep(0, 0.10, f)[..., None]
    ab = np.float32(k.floor_ab) * (1 - dim) + ab * dim
    floor = np.maximum(oklab_to_linear(np.float32([k.floor, *k.floor_ab])), 0)
    white = np.maximum(oklab_to_linear(np.float32(k.star)), 0)
    signal = np.maximum(oklab_to_linear(np.dstack([lightness, ab]).astype("f4")) - floor, 0)
    signal[~good] = 0
    if effects:
        if k.softness:
            signal = blur(signal, k.softness * h)
        source = np.minimum(signal, 1.2)
        if k.halo != (1.0, 1.0, 1.0):  # only bright things bleed
            source = source * (0.35 + 0.95 * smoothstep(0.10, 0.55, signal.max(-1)))[..., None]
        added = moved = 0
        for size, amount in k.bloom:  # light is moved, not added
            side = np.sqrt(k.stretch)
            added = added + amount * wide_blur(source, size * h / side, size * h * k.stretch) * np.float32(
                k.halo
            )
            moved += amount if size < 0.1 else 0
        signal = signal * (1 - moved * 0.55) + added * 1.15
        if points:
            strongest = max(points[0][2], 1e-3)
            bright = [(x, y, v / strongest) for x, y, v in points if v > 0.01 * strongest]
            if k.glint == "spike":
                signal = signal + 0.85 * _glints((h, w), bright, "spike", ref)[..., None] * white
            else:
                streak = _glints((h, w), bright[:4], "streak", ref)[..., None]
                signal = signal + 0.50 * streak * np.float32([0.62, 0.80, 1.0])
        if k.vignette:
            yy, xx = np.ogrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
            signal = signal * (1 - k.vignette * smoothstep(0.45, 1.55, np.hypot(xx, yy)))[..., None]
    out = floor + signal
    # a shoulder that keeps hue: only values above 0.8 are compressed
    peak = out.max(-1, keepdims=True)
    held = np.where(peak > 0.80, 0.80 + 0.195 * np.tanh((peak - 0.80) / 0.195 * 0.6), peak)
    to_white = smoothstep(0.85, 1.9, peak) * 0.75
    out = out * (1 - to_white) + np.minimum(dot3(out, LUMA)[..., None], peak) * white * to_white
    rgb = to_display(np.clip(out * held / np.maximum(out.max(-1, keepdims=True), 1e-6), 0, 1))
    if effects and k.grain:
        noise = np.random.default_rng(seed + 1).standard_normal((h, w, 3), dtype="f4")
        noise = noise[..., :1] * 0.88 + noise * 0.38
        if k.coarse:
            noise = blur(noise, k.coarse * max(ref, 0.6))
            noise /= noise.std()
        y = rgb.mean(-1, keepdims=True)
        amount = k.grain * 1.15 * (0.35 + 1.3 * np.sqrt(np.clip(y * (1 - y), 0, 1)))
        rgb = rgb + noise * amount * (smoothstep(0.02, 0.1, y) if k.floor == 0 else 1)
    return np.clip(rgb, 0, grade.CEILING).astype("f4")


# --------------------------------------------------------------------------- entry
STYLES = (*INK_STYLES, *FILMS)


def settings(palette):
    """The defaults of a style in grade_bands(), apart from what it finds in the data."""
    return dict(palette=palette, lo=20, hi=99.7)


def render(bands, palette, lo=20, hi=99.7, detail=0.0, **options):
    """Print one 2-D array, or a list of (array, ink), in a style. Returns (picture, levels).

    Ink styles take exposure, balance and separation; film styles take softening, colour_gain and
    balance. Both take effects and seed. detail above 0 replaces the local contrast of the style."""
    several = isinstance(bands, list)
    planes = (
        [np.asarray(a.get() if namespace(a) is not np else a, "f4") for a, _ in bands]
        if several
        else [np.asarray(bands, "f4")]
    )
    levels = [grade.percentile_levels(a, lo, hi) for a in planes]
    film = palette in FILMS
    known = dict(effects=True, seed=0 if film else 7)
    if several:
        known |= dict(softening=None, colour_gain=1.0, balance=0.0) if film else dict(exposure=None, balance=None, separation=None)  # fmt: skip
    wrong = set(options) - set(known)
    if wrong:
        raise TypeError(f"{palette} takes no {', '.join(sorted(wrong))} here; it takes {', '.join(known)}")
    options = known | options
    if not several:
        x = grade.stretch(planes[0], *levels[0])
        if not film:
            return _one_ink_band(x, palette, options["effects"], options["seed"]), levels
        return grade.colorize(x, palette), levels
    if film:
        inks = [ink for _, ink in bands]
        if len(planes) not in (2, 3) or not set(inks) <= set(ORDER) or len(set(inks)) != len(inks):
            raise ValueError(
                f"{palette} needs two or three bands with the inks accent, core and gas, short to long"
            )
        order = sorted(range(len(inks)), key=lambda i: ORDER.index(inks[i]))
        planes, by = [planes[i] for i in order], [levels[i] for i in order]
        bad = ~np.isfinite(np.stack(planes)).all(0)
        holes = ndimage.binary_fill_holes(~bad) & bad  # overloaded or missing pixels inside the picture
        if holes.any():
            planes = [fill_from_rim(p, holes) for p in planes]
        good = np.isfinite(np.stack(planes)).all(0)
        planes = [np.nan_to_num(p) for p in planes]
        classes = {k: options.pop(k) for k in ("softening", "colour_gain", "balance")}
        light, share = _classes(planes, by, good, **classes)
        return _film_print(light, share, good, palette, detail or 1.0, **options), levels
    light = [np.nan_to_num(grade.normalize(a, *v)).astype("f4") for a, v in zip(planes, levels)]
    inks = [ink for _, ink in bands]
    return _ink_print(light, inks, palette, detail=detail or None, **options), levels
