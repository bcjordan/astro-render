"""Colour the same three bands several ways and measure each result.

    python benchmarks/compare_rgb.py FIELDS_DIR OUT.json [PICTURES_DIR] [--cuda]

What is held equal, so that one thing changes at a time:

- Planes. Black is the 20th percentile and white the 99.7th of each band, for every method.
- Band gains. The pictures of the ablation (three curves, three sets of inks) use the same gain for
  every band. Six of them are repeated with unequal gains, again shared by all.
- Brightness. The target is the mean OKLab lightness of the version 0.2.0 default, the AgX curve
  with the inks of that version. Every other method, the present default included, gets one exposure
  factor, common to its three bands, found by bisection. The script stops if any picture ends more
  than 0.01 away from the target. The present default is also measured as grade_bands() makes it,
  at its own exposure, under "as_made".

Colour can also carry information. For pixels brighter than the 80th percentile the script compares
the ratio of the shortest to the longest band with the colour in the picture: how far apart the
bluest and reddest tenths end up, and how much of the ratio can be read back from the colour."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from astropy.visualization import make_lupton_rgb
from fields import FIELDS, NATURAL

from astro_render import grade as G
from astro_render.qa import measure_render

INKS = ("accent", "core", "gas")  # short, middle, long band
PRIMARIES = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
EQUAL = (1.0, 1.0, 1.0)
UNEQUAL = (1.3, 0.45, 1.0)  # chosen by eye for Cassiopeia A in version 0.1.0
DEFAULTS = G.recipe(True)  # what the command uses when no option is given
AGX = G.recipe(True, "agx")
PALETTE = DEFAULTS["palette"]
PERCENTILES = DEFAULTS["lo"], DEFAULTS["hi"]
OLD = "AgX curve, inks of 0.2.0"
NEW = "ratio curve, mineral inks"
TOLERANCE = 0.01

OLD_INKS = tuple(G._ink(*q) for q in ((0.62, 0.055, 250), (0.95, 0.025, 90), (0.66, 0.130, 50)))

ABLATION = {
    "Lupton curve, RGB primaries": ("lupton", PRIMARIES),
    "Lupton curve, inks of 0.2.0": ("lupton", OLD_INKS),
    "Lupton curve, mineral inks": ("lupton", INKS),
    "AgX curve, RGB primaries": ("agx", PRIMARIES),
    OLD: ("agx", OLD_INKS),
    "AgX curve, mineral inks": ("agx", INKS),
    "ratio curve, RGB primaries": ("ratio", PRIMARIES),
    NEW: ("ratio", INKS),
}
REPEATED = [n for n in ABLATION if "0.2.0" not in n]


def load(folder, key):
    """Raw planes, short to long, top row first; and the mask of pixels measured in all three."""
    raw = np.load(Path(folder) / f"{key}.npz")["planes"][:, ::-1]
    good = np.isfinite(raw).all(0)
    return np.where(good, raw, np.nan), good


def scaled(raw, good):
    levels = [np.percentile(p[good], PERCENTILES) for p in raw]
    return np.stack([np.where(good, (p - a) / (b - a), 0).clip(0) for p, (a, b) in zip(raw, levels)]).astype(
        "f4"
    )


def coloured(planes, tone, inks, gains=EQUAL, exposure=0.0):
    """One curve and one set of inks; everything else is the default recipe."""
    options = {}
    if tone == "agx":  # that recipe bends each band before the curve; the others need linear light
        planes = [G.stretch(p, 0, 1, AGX["softening"], AGX["gamma"]) for p in planes]
        options = dict(saturation=AGX["saturation"])
        exposure += np.log2(AGX["gain"])
    elif tone == "ratio":
        options = {k: DEFAULTS[k] for k in ("softening", "gamma", "shadow")}
        exposure += np.log2(DEFAULTS["gain"])
    layers = [(g * p, i) for g, p, i in zip(gains, planes, inks)]
    picture = G.develop(layers, PALETTE, tone, exposure, **options)
    return G.restrain(picture, DEFAULTS["limit"]) if tone == "ratio" and inks is INKS else picture


def plain(planes, exposure, bend=lambda x: x):
    xp = G.namespace(planes)
    return bend(xp.clip(xp.moveaxis(planes[::-1], 0, -1) * 2.0**exposure, 0, 1)).astype("f4") * G.CEILING


def asinh(planes, exposure, a=0.1):
    xp = G.namespace(planes)
    return plain(planes, exposure, lambda x: xp.arcsinh(x / a) / np.arcsinh(1 / a))


def lightness(rgb, good):
    return float(G.oklch(rgb)[0][good].mean())


def matched(f, target, good, lo=-20.0, hi=20.0):
    """Exposure in stops at which f(exposure) has the wanted mean lightness."""
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if lightness(f(mid), good) > target else (mid, hi)
    return (lo + hi) / 2


def ratio_scores(rgb, planes, good):
    """How well the picture's colour tells the short-to-long band ratio.

    separation is the OKLab distance between the median colours of the bluest and reddest tenth.
    readable is the share of the variance of the ratio's rank that is explained by colour in steps
    of 0.02, about the smallest difference an eye can see."""
    total = planes.sum(0)
    use = good & (total > np.percentile(total[good], 80))
    ratio = np.log((planes[0][use] + 1e-3) / (planes[2][use] + 1e-3))
    _, chroma, hue = G.oklch(rgb[use][None])
    a, b = chroma[0] * np.cos(np.radians(hue[0])), chroma[0] * np.sin(np.radians(hue[0]))
    low, high = np.percentile(ratio, [10, 90])
    ends = [np.median(np.stack([a[m], b[m]]), 1) for m in (ratio <= low, ratio >= high)]
    rank = ratio.argsort().argsort() / len(ratio)
    cell = np.round(a / 0.02).astype(int) * 1000 + np.round(b / 0.02).astype(int)
    _, cell = np.unique(cell, return_inverse=True)
    n = np.bincount(cell)
    mean = np.bincount(cell, rank) / n
    readable = (n * (mean - rank.mean()) ** 2).sum() / ((rank - rank.mean()) ** 2).sum()
    return dict(
        separation=round(float(np.hypot(*(ends[1] - ends[0]))), 4), readable=round(float(readable), 3)
    )


def measure(rgb, planes, good):
    r = measure_render(np.uint8(np.clip(rgb, 0, 1) * 255 + 0.5))
    light, chroma, _ = G.oklch(rgb.astype("f4"))
    total = planes.sum(0)
    top = good & (total > np.percentile(total[good], 99.5))
    a, b = np.percentile(light[top], [5, 95])
    keep = (
        "pink_violet_pct cyan_teal_pct electric_blue_pct acid_green_pct neon_of_lit_pct clipped_pct".split()
    )
    colour = [c for c in r.codes if c != "seam"]
    lit = light > 0.3
    return {k: round(getattr(r, k), 3) for k in keep} | dict(
        mean_lightness=round(float(light[good].mean()), 4),
        mean_chroma_of_lit=round(float(chroma[lit].mean()), 4) if lit.any() else 0.0,
        highlight_lightness_range=round(float(b - a), 4),
        colour_checks_passed=not colour,
        failed=colour,
        **ratio_scores(rgb, planes, good),
    )


def pictures(raw, planes, good):
    """({name: (picture, exposure)}, target, default picture). planes and good may live on the GPU."""
    made, _ = G.grade_bands(list(zip(raw, INKS)))  # every setting left alone, as in the command
    xp = G.namespace(planes)
    made = xp.asarray(np.where(np.isfinite(raw).all(0)[..., None], made, 0).astype("f4"))
    if abs(coloured(planes, "ratio", INKS) - made)[good].max() > 2e-3:
        raise RuntimeError("the ablation does not reproduce the default recipe")
    target = lightness(coloured(planes, "agx", OLD_INKS), good)
    ways = {"linear RGB": lambda e: plain(planes, e), "asinh RGB": lambda e: asinh(planes, e)}
    for name, (tone, inks) in ABLATION.items():
        ways[name] = lambda e, t=tone, i=inks: coloured(planes, t, i, exposure=e)
    base = ways["Lupton curve, RGB primaries"]
    ways["Lupton curve, RGB primaries, then restrain()"] = lambda e: G.restrain(base(e))
    for name in REPEATED:
        tone, inks = ABLATION[name]
        ways[name + ", unequal gains"] = lambda e, t=tone, i=inks: coloured(planes, t, i, UNEQUAL, e)
    out = {}
    for name, f in ways.items():
        e = 0.0 if name == OLD else matched(f, target, good)
        out[name] = f(e), round(e, 3)
        miss = abs(lightness(out[name][0], good) - target)
        if miss >= TOLERANCE:
            raise RuntimeError(f"{name}: mean lightness is {miss:.3f} from the target")
    return out, target, made


def curves():
    """Response to a neutral ramp, and to one fixed colour, over 20 stops of brightness."""
    stops = np.linspace(-10, 10, 401)
    ramp = (2.0**stops).astype("f4")[:, None]
    out = {}
    for name, f in {
        "linear": lambda x: x.clip(0, 1),
        "Lupton, stretch 0.5, Q 8": lambda x: (
            make_lupton_rgb(*np.moveaxis(x[None], -1, 0), stretch=0.5, Q=8)[0] / 255.0
        ),
        "AgX": G.agx,
        "ratio": G.ratio,
        "filmic": G.filmic,
    }.items():
        light = G.oklch(np.float32(f(ramp * np.ones(3, "f4"))))[0]
        light = np.convolve(np.pad(light, 10, "edge"), np.ones(21) / 21, "valid")  # over 8-bit steps
        slope = np.gradient(light, stops)
        _, chroma, hue = G.oklch(np.float32(f(ramp * np.float32([1, 0.5, 0.2]))))
        vivid = chroma > 0.03
        turn = (hue[vivid] - np.median(hue[vivid]) + 180) % 360 - 180
        out[name] = dict(
            stops_with_visible_change=round(float((slope > 0.015).sum() * (stops[1] - stops[0])), 1),
            hue_drift_deg=round(float(np.ptp(turn)), 1),
            brightest_display_value=round(float(f(ramp * np.ones(3, "f4")).max()), 3),
        )
    return out


def astropy_difference(planes, exposure):
    """Largest 8-bit difference between our Lupton curve and Astropy's on one field."""
    x = np.moveaxis(planes[::-1], 0, -1) * np.float32(2.0**exposure)
    theirs = make_lupton_rgb(x[..., 0], x[..., 1], x[..., 2], stretch=0.5, Q=8)
    return round(float(abs(G.lupton(x) / G.CEILING * 255 - theirs).max()), 2)


def one_field(folder, key, folder_out, cuda):
    if cuda:
        import cupy

        there, back = cupy.asarray, cupy.asnumpy
    else:
        there = back = np.asarray
    raw, good = load(folder, key)
    planes = scaled(raw, good)
    made, target, default = pictures(raw, there(planes), there(good))
    rows = {}
    for name, (rgb, exposure) in made.items():
        rgb = back(rgb)
        rows[name] = measure(rgb, planes, good) | dict(exposure_stops=exposure)
        if folder_out and "unequal" not in name:
            slug = "_".join("".join(c if c.isalnum() else " " for c in name.lower()).split())
            G.write_png(Path(folder_out) / f"{key}__{slug}.png", G.to8(rgb))
    if folder_out:
        G.write_png(Path(folder_out) / f"{key}__as_made.png", G.to8(back(default)))
    return dict(
        group="galaxies and cluster" if key in NATURAL else "nebulae",
        target_lightness=round(target, 4),
        lupton_minus_astropy_levels=astropy_difference(
            planes, rows["Lupton curve, RGB primaries"]["exposure_stops"]
        ),
        as_made=measure(back(default), planes, good),
        methods=rows,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fields")
    p.add_argument("out")
    p.add_argument("pictures", nargs="?")
    p.add_argument("--cuda", action="store_true", help="search for the exposures on a CUDA GPU")
    p.add_argument("--parts", metavar="FILE", help="join results of one_field() instead of measuring")
    p.add_argument("--jobs", type=int, default=1, help="fields measured at the same time")
    args = p.parse_args()
    if args.pictures:
        Path(args.pictures).mkdir(parents=True, exist_ok=True)
    report = dict(
        settings=dict(
            default_recipe=DEFAULTS, recipe_of_020=AGX | dict(inks=OLD_INKS), inks=INKS,
            ink_colours={i: G.PALETTES[PALETTE].inks[i] for i in INKS}, equal_gains=EQUAL,
            unequal_gains=UNEQUAL, lupton=dict(stretch=0.5, Q=8), asinh=dict(a=0.1),
            lightness_tolerance=TOLERANCE,
        ),
        fields={}, curves=curves(),
    )  # fmt: skip
    if args.parts:  # fields measured elsewhere, by one_field()
        parts = json.loads(Path(args.parts).read_text())
        report["fields"] = {FIELDS[k]["name"]: parts[k] for k in FIELDS}
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            jobs = {k: pool.submit(one_field, args.fields, k, args.pictures, args.cuda) for k in FIELDS}
            report["fields"] = {FIELDS[k]["name"]: job.result() for k, job in jobs.items()}
    for name, found in report["fields"].items():
        print(name, {n: r["failed"] or "ok" for n, r in found["methods"].items()}, flush=True)
    names = list(next(iter(report["fields"].values()))["methods"])
    groups = {
        g: [f for f in report["fields"].values() if f["group"] == g]
        for g in ("nebulae", "galaxies and cluster")
    }
    report["passes"] = {
        g: {n: sum(f["methods"][n]["colour_checks_passed"] for f in fields) for n in names}
        | {"as made": sum(f["as_made"]["colour_checks_passed"] for f in fields)}
        for g, fields in groups.items()
    }
    report["median_readable"] = {
        g: {n: round(float(np.median([f["methods"][n]["readable"] for f in fields])), 3) for n in names}
        | {"as made": round(float(np.median([f["as_made"]["readable"] for f in fields])), 3)}
        for g, fields in groups.items()
    }
    worst = max(
        abs(r["mean_lightness"] - f["target_lightness"])
        for f in report["fields"].values() for r in f["methods"].values()
    )  # fmt: skip
    report["largest_lightness_miss"] = round(worst, 4)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps([report["passes"], report["median_readable"]], indent=1), "largest lightness miss", worst
    )


if __name__ == "__main__":
    main()
