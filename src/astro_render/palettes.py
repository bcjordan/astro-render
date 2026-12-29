"""The palettes: a ramp for one image and four inks for several.

rgb and natural hold the plain primaries of a colour picture. mineral is the default for several bands.
The names in styles.STYLES also have a way of their own to print; see that module."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ._color import oklab_to_linear


def _ink(lightness, chroma, hue):
    """A linear-light colour given in OKLCh."""
    h = np.radians(hue)
    lab = np.float32([lightness, chroma * np.cos(h), chroma * np.sin(h)])
    return tuple(float(v) for v in oklab_to_linear(lab).clip(0, 2))


@dataclass(frozen=True)
class Palette:
    """A ramp for one image and four inks for several.

    ramp holds (position, lightness, chroma, hue) nodes. Neighbours are joined by straight
    lines in OKLab, so a step from slate to ivory passes through neutral grey, never pink.
    inks are linear-light colours used to tint separate layers before they are added."""

    name: str
    use_for: str
    ramp: tuple
    inks: dict


PALETTES = {
    p.name: p
    for p in (
        Palette(
            "solar_prominence",
            "hot gas, flares, ejecta",
            (
                (0, 0, 0, 40),
                (0.18, 0.19, 0.045, 40),
                (0.42, 0.43, 0.115, 43),
                (0.68, 0.66, 0.130, 58),
                (0.86, 0.83, 0.095, 76),
                (1, 0.95, 0.040, 90),
            ),
            dict(
                gas=_ink(0.66, 0.135, 48),
                core=_ink(0.92, 0.060, 84),
                accent=_ink(0.62, 0.035, 245),
                dust=_ink(0.50, 0.070, 55),
            ),
        ),
        Palette(
            "blackbody_natural",
            "stars, lava, thermal glow",
            (),  # computed from Planck's law, see _blackbody_ramp
            dict(
                gas=_ink(0.72, 0.110, 62),
                core=_ink(0.95, 0.035, 88),
                accent=_ink(0.72, 0.025, 245),
                dust=_ink(0.48, 0.060, 60),
            ),
        ),
        Palette(
            "silver_gold_darkroom",
            "single filters, fine structure",
            (
                (0, 0, 0, 85),
                (0.25, 0.24, 0.004, 85),
                (0.55, 0.52, 0.006, 85),
                (0.76, 0.73, 0.018, 85),
                (0.90, 0.87, 0.070, 86),
                (1, 0.96, 0.035, 92),
            ),
            dict(
                gas=_ink(0.80, 0.006, 85),
                core=_ink(0.88, 0.085, 86),
                accent=_ink(0.70, 0.012, 245),
                dust=_ink(0.50, 0.020, 80),
            ),
        ),
        Palette(
            "obsidian_copper_synchrotron",
            "filaments with a synchrotron or X-ray haze",
            (
                (0, 0, 0, 250),
                (0.20, 0.19, 0.018, 250),
                (0.40, 0.37, 0.035, 62),
                (0.64, 0.59, 0.115, 52),
                (0.84, 0.80, 0.090, 70),
                (1, 0.95, 0.030, 90),
            ),
            dict(
                # Three inks of similar luminance, well apart in hue, so that no band drowns the others.
                gas=_ink(0.60, 0.160, 58),
                core=_ink(0.72, 0.070, 88),
                accent=_ink(0.70, 0.130, 237),
                dust=_ink(0.45, 0.070, 48),
            ),
        ),
        Palette(
            "ivory_bronze_homunculus",
            "dust lit from inside, reflection nebulae",
            (
                (0, 0, 0, 65),
                (0.22, 0.21, 0.022, 65),
                (0.46, 0.45, 0.045, 72),
                (0.70, 0.68, 0.045, 82),
                (0.88, 0.86, 0.040, 88),
                (1, 0.96, 0.028, 92),
            ),
            dict(
                gas=_ink(0.84, 0.045, 85),
                core=_ink(0.95, 0.045, 88),
                accent=_ink(0.52, 0.040, 252),
                dust=_ink(0.58, 0.090, 55),
            ),
        ),
    )
}

#: Short names for palettes that keep their long ones.
SHORT = dict(mineral="obsidian_copper_synchrotron", ivory_bronze="ivory_bronze_homunculus")
PALETTES |= {short: replace(PALETTES[name], name=short) for short, name in SHORT.items()}

#: Blue, green and red from the short to the long band, as in an ordinary colour picture.
PRIMARIES = dict(gas=(1, 0, 0), core=(0, 1, 0), accent=(0, 0, 1), dust=(0.5, 0, 0))
_GREY = ((0, 0, 0, 0), (1, 0.985, 0, 0))
PALETTES |= {
    "rgb": Palette("rgb", "vivid colour pictures; most nebulae turn neon", _GREY, PRIMARIES),
    "natural": Palette(
        "natural", "galaxies and clusters, where blue and red mean something", _GREY, PRIMARIES
    ),
}


def _add(name, use_for, ramp, lightness, accent, core, gas, dust):
    """One palette whose inks are (chroma, hue), all of one lightness unless a triple says otherwise."""
    inks = {
        k: _ink(*(q if len(q) == 3 else (lightness, *q)))
        for k, q in dict(gas=gas, core=core, accent=accent, dust=dust).items()
    }
    PALETTES[name] = Palette(name, use_for, ramp, inks)


# fmt: off
_add("sapphire_crimson", "dust pillars against bright gas",
     ((0, 0, 0, 268), (0.2, 0.22, 0.060, 262), (0.45, 0.47, 0.105, 249), (0.7, 0.71, 0.100, 238), (0.88, 0.88, 0.055, 228), (1, 0.965, 0.010, 225)),
     0.60, (0.120, 247), (0.90, 0.045, 232), (0.142, 34), (0.42, 0.060, 12))
_add("cathedral_dust", "dusty shells around a cool cavity",
     ((0, 0, 0, 20), (0.2, 0.22, 0.070, 20), (0.45, 0.45, 0.125, 32), (0.7, 0.68, 0.120, 58), (0.88, 0.86, 0.075, 80), (1, 0.965, 0.020, 88)),
     0.64, (0.063, 232), (0.80, 0.090, 77), (0.138, 36), (0.42, 0.100, 24))
_add("molten_amber", "discs, jets and hot cores in one warm scale",
     ((0, 0, 0, 62), (0.2, 0.20, 0.035, 62), (0.45, 0.45, 0.075, 60), (0.7, 0.69, 0.078, 66), (0.88, 0.87, 0.052, 79), (1, 0.965, 0.026, 91)),
     0.64, (0.82, 0.040, 84), (0.88, 0.034, 88), (0.085, 60), (0.42, 0.060, 60))
_add("archival_1980", "soft pictures on lifted shadows, like an old broadcast print",
     ((0, 0, 0, 88), (0.2, 0.22, 0.020, 88), (0.45, 0.46, 0.055, 72), (0.7, 0.68, 0.068, 80), (0.88, 0.85, 0.042, 90), (1, 0.950, 0.022, 96)),
     0.62, (0.036, 212), (0.80, 0.050, 88), (0.080, 64), (0.42, 0.045, 74))
_add("slide_film_1970", "emission nebulae and spiral arms with a period look",
     ((0, 0, 0, 30), (0.25, 0.27, 0.085, 26), (0.48, 0.47, 0.150, 29), (0.68, 0.65, 0.135, 48), (0.86, 0.84, 0.085, 80), (1, 0.960, 0.040, 92)),
     0.60, (0.120, 250), (0.085, 78), (0.170, 29), (0.110, 40))
_add("cobalt_ember", "comparing bands: the widest colour separation",
     ((0, 0, 0, 252), (0.22, 0.27, 0.100, 250), (0.44, 0.48, 0.105, 249), (0.60, 0.62, 0.020, 80), (0.80, 0.77, 0.145, 60), (1, 0.960, 0.045, 90)),
     0.66, (0.140, 249), (0.014, 85), (0.166, 50), (0.100, 42))
_add("verdigris_amber", "narrow-band emission nebulae, in place of teal and orange",
     ((0, 0, 0, 190), (0.28, 0.29, 0.048, 182), (0.52, 0.52, 0.058, 168), (0.74, 0.73, 0.055, 100), (0.88, 0.86, 0.070, 84), (1, 0.960, 0.028, 92)),
     0.68, (0.060, 180), (0.034, 92), (0.135, 60), (0.085, 50))
_add("cinnabar_ink", "ejecta, jets and filaments with one dominant structure",
     ((0, 0, 0, 60), (0.25, 0.28, 0.060, 30), (0.50, 0.48, 0.150, 32), (0.70, 0.64, 0.140, 38), (0.86, 0.82, 0.055, 68), (1, 0.955, 0.022, 88)),
     0.58, (0.024, 240), (0.092, 44), (0.172, 34), (0.115, 32))
_add("glass_plate", "star fields and galaxies that should feel photographed",
     ((0, 0, 0, 70), (0.25, 0.27, 0.024, 66), (0.55, 0.54, 0.050, 70), (0.80, 0.78, 0.040, 82), (1, 0.955, 0.020, 92)),
     0.68, (0.050, 243), (0.016, 88), (0.094, 68), (0.070, 58))
_add("cyanotype_plate", "faint nebulosity and spiral galaxies in one colour family",
     ((0, 0, 0, 252), (0.25, 0.30, 0.085, 251), (0.50, 0.49, 0.098, 248), (0.75, 0.73, 0.060, 244), (0.90, 0.88, 0.022, 200), (1, 0.965, 0.022, 92)),
     0.66, (0.120, 249), (0.060, 246), (0.066, 82), (0.050, 70))
_add("nordic_glacial", "X-ray maps, supernova shells, shock fronts",
     ((0, 0, 0, 236), (0.28, 0.30, 0.046, 236), (0.55, 0.55, 0.055, 234), (0.78, 0.78, 0.030, 230), (1, 0.970, 0.007, 230)),
     0.72, (0.080, 240), (0.038, 238), (0.070, 80), (0.050, 74))
_add("terracotta_sage", "dust and gas together, galaxies with warm centres",
     ((0, 0, 0, 58), (0.28, 0.33, 0.040, 95), (0.52, 0.53, 0.062, 112), (0.72, 0.69, 0.095, 48), (0.88, 0.85, 0.050, 76), (1, 0.950, 0.024, 88)),
     0.60, (0.064, 118), (0.066, 74), (0.128, 45), (0.080, 52))
_add("titanium_mono", "structure without colour, single filters",
     ((0, 0, 0, 250), (0.28, 0.30, 0.020, 250), (0.55, 0.56, 0.010, 250), (0.80, 0.81, 0.005, 85), (1, 0.975, 0.010, 88)),
     0.72, (0.038, 247), (0.003, 90), (0.028, 78), (0.018, 60))
_add("velvet_brass", "volumes, filaments and knots that should look solid",
     ((0, 0, 0, 55), (0.30, 0.25, 0.040, 60), (0.55, 0.48, 0.080, 74), (0.78, 0.74, 0.108, 86), (0.92, 0.89, 0.070, 91), (1, 0.965, 0.035, 94)),
     0.62, (0.032, 240), (0.112, 82), (0.104, 60), (0.060, 50))
