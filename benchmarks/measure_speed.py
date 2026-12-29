"""Wall-clock time of each step on a square image, next to Astropy and reproject.

    python benchmarks/measure_speed.py OUT.json [--sizes 1024 2160 4096] [--cuda]

Each time is the median of --runs runs (default 5) after one warm-up run. Array transfers to and from the
GPU are timed separately. Astropy returns 8-bit integers and so does each timed grade here."""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from astro_render import grade as G
from astro_render import mosaic as M
from astro_render.qa import measure_render


def scene(n):
    """Smooth gas, a steep core and noise: three bands with a wide range of brightness."""
    rng = np.random.default_rng(4)
    out = []
    for s in (n / 90, n / 60, n / 40):
        a = gaussian_filter(rng.normal(size=(n, n)), s).astype("f4")
        a = ((a - a.min()) / np.ptp(a)) ** 3
        y, x = np.mgrid[:n, :n] / n - 0.5
        core = 40 * np.exp(-(x * x + y * y) / 0.0004)
        out.append((a + core + rng.normal(0, 0.01, (n, n))).astype("f4"))
    return out


RUNS = 5


def median(f, wait=lambda: None):
    f()
    wait()
    times = []
    for _ in range(RUNS):
        t = time.perf_counter()
        f()
        wait()
        times.append(time.perf_counter() - t)
    return round(statistics.median(times), 5)


def steps(bands, xp=np):
    b = [xp.asarray(a) for a in bands]
    inks = "gas", "core", "accent"
    layers = list(zip(b, inks))
    recipe = "obsidian_copper_synchrotron"
    rgb = G.develop(layers, "obsidian_copper_synchrotron")
    return {
        "default recipe, three bands": lambda: G.to8(G.grade_bands(layers)[0]),
        "ratio curve only": lambda: G.to8(G.develop(layers, recipe, "ratio")),
        "AgX curve only": lambda: G.to8(G.develop(layers, recipe, "agx")),
        "Lupton curve only": lambda: G.to8(G.develop(layers, recipe, "lupton")),
        "filmic curve only": lambda: G.to8(G.develop(layers, recipe, "filmic")),
        "AgX curve with local contrast": lambda: G.to8(G.develop(layers, recipe, "agx", detail=0.35)),
        "one band through a palette": lambda: G.to8(G.colorize(b[0], "silver_gold_darkroom")),
        "restrain": lambda: G.restrain(rgb),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--sizes", type=int, nargs="+", default=[1024, 2160, 4096])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    global RUNS
    RUNS = a.runs
    report = dict(
        machine=platform.machine(), cores=len(os.sched_getaffinity(0)), numpy=np.__version__,
        python=platform.python_version(), runs=RUNS, sizes={},
    )  # fmt: skip
    if a.cuda:
        import cupy as cp

        report["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    for n in a.sizes:
        bands, row = scene(n), {}
        if a.cuda:
            wait = cp.cuda.Stream.null.synchronize
            row = {k: median(f, wait=wait) for k, f in steps(bands, cp).items()}
            row["copy three bands to the GPU"] = median(lambda: [cp.asarray(b) for b in bands], wait=wait)
            picture = steps(bands, cp)["AgX curve only"]()
            row["copy the picture back"] = median(lambda: cp.asnumpy(picture))
            here = G.develop([(bands[0], "gas")], "solar_prominence", detail=0.3)
            there = G.develop([(cp.asarray(bands[0]), "gas")], "solar_prominence", detail=0.3)
            row["largest CPU-GPU difference"] = float(abs(here - cp.asnumpy(there)).max())
        else:
            from astropy.visualization import AsinhStretch, make_lupton_rgb, make_rgb

            row = {k: median(f) for k, f in steps(bands).items()}
            row["astropy make_lupton_rgb"] = median(lambda: make_lupton_rgb(*bands, stretch=0.5, Q=8))
            row["astropy make_rgb, asinh"] = median(lambda: make_rgb(*bands, stretch=AsinhStretch()))
            picture = G.to8(G.develop([(bands[0], "gas")], "solar_prominence"))
            row["picture check, no text"] = median(lambda: measure_render(picture))
            if n <= 2160:
                grid = M.tan_grid(10.0, 20.0, n, 0.1)
                row["reproject (this package, cubic)"] = median(lambda: M.reproject(bands[0], grid, grid))
                try:
                    from reproject import reproject_interp

                    row["reproject_interp (bicubic)"] = median(
                        lambda: reproject_interp((bands[0], grid), grid, order="bicubic")
                    )
                except ImportError:
                    pass
        report["sizes"][str(n)] = row
        print(n, json.dumps(row, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
