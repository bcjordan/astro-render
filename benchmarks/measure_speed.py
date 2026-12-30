"""Wall-clock time of each step on a square image, next to Astropy and reproject.

    python benchmarks/measure_speed.py OUT.json [--sizes 1024 2160 4096] [--cuda] [--stages]

Each time is the median of --runs runs (default 5) after one warm-up run. Array transfers to and from the
GPU are timed separately. Astropy returns 8-bit integers and so does each timed grade here."""

import argparse
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from astro_render import grade as G
from astro_render import hdr as H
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
    return round(statistics.median(times), 8)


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


def stages(bands, xp=np):
    """Film packing returns host bytes unless a reusable pinned destination is named."""
    a = xp.asarray(bands[0])
    rgb = xp.stack([xp.asarray(b) for b in bands], -1)
    pq = H.linear_to_pq_bt2020(rgb)
    grid = M.tan_grid(10.0, 20.0, len(a), 0.1)
    shift = np.array([[1.0, 0.0, 0.37], [0.0, 1.0, -0.61]])
    results = {
        "levels": lambda: G.percentile_levels(a, 20, 99.7),
        "stretch": lambda: G.stretch(a, 0.02, 0.85),
        "ratio transform": lambda: G.ratio(rgb),
        "8-bit dither": lambda: G.to8(rgb),
        "linear to PQ": lambda: H.linear_to_pq_bt2020(rgb),
        "linear to full-range 10-bit PQ": lambda: H.linear_to_pq_bt2020(rgb, bits=10),
        "pack 10-bit 4:2:0": lambda: H._yuv420p10(pq, 5),
        "linear to packed 10-bit with levels": lambda: H._frame420(rgb, "pq", "linear", None, 1000.0, 5),
        "find stars": lambda: M.find_stars(a),
        "reproject shifted, cubic": lambda: M.reproject(a, grid, grid, moved=shift),
    }
    if xp is not np:
        from astro_render import _cuda

        host = _cuda.pinned_frame(rgb.size)
        results["linear to packed 10-bit bytes"] = lambda: _cuda.pack(rgb, 5, white=180.0)
        if host is not None:
            results["pack 10-bit into pinned memory"] = lambda: _cuda.pack(pq, 5, host=host)
            results["linear to packed 10-bit into pinned memory with levels"] = lambda: H._frame420(
                rgb, "pq", "linear", None, 1000.0, 5, host
            )
    return results


def file_times(bands):
    """Warm filesystem cache, local files. Input creation and grading are untimed."""
    from astropy.io import fits

    rgb = G.to8(G.colorize(bands[0], "silver_gold_darkroom"))
    with tempfile.TemporaryDirectory() as folder:
        png, path = Path(folder) / "image.png", Path(folder) / "band.fits"
        return {
            "write PNG": median(lambda: G.write_png(png, rgb)),
            "read PNG": median(lambda: G.load_rgb(png)),
            "write FITS": median(lambda: fits.writeto(path, bands[0], overwrite=True)),
            "read FITS tile": median(lambda: M.Tile.from_fits(path)),
        }


def grade_parity(bands, cp):
    """Compare the displayed float image, before 8-bit rounding and dither."""
    inks = ("gas", "core", "accent")
    cpu, levels = G.grade_bands(list(zip(bands, inks)))
    device, measured = G.grade_bands([(cp.asarray(a), ink) for a, ink in zip(bands, inks)])
    error = cp.asnumpy(device) - cpu
    rmse = float(np.sqrt(np.mean(error * error, dtype="f8")))
    return dict(
        max_abs=float(np.max(np.abs(error))),
        rmse=rmse,
        psnr_db=float(-20 * np.log10(rmse)) if rmse else "infinite",
        max_level_error=float(np.max(np.abs(np.subtract(levels, measured)))),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--sizes", type=int, nargs="+", default=[1024, 2160, 4096])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--stages", action="store_true", help="also time isolated stages and local CPU file I/O")
    a = p.parse_args()
    if a.stages and any(n % 2 for n in a.sizes):
        p.error("--stages needs even sizes for 4:2:0")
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
        if a.stages:
            extra = stages(bands, cp if a.cuda else np)
            for name, f in extra.items():
                row[name] = median(f, wait) if a.cuda else median(f)
            if a.cuda:

                def round_trip():
                    layers = [(cp.asarray(b), ink) for b, ink in zip(bands, ("gas", "core", "accent"))]
                    return cp.asnumpy(G.to8(G.grade_bands(layers)[0]))

                row["default recipe including transfers"] = median(round_trip, wait)
                # Both include host-to-device input and device-to-host uint8 output.
                # Only the second includes a host copy from existing pageable planes.
                buffers = G.PinnedGrade((n, n), inks=("gas", "core", "accent"))
                buffers.bands[:] = bands
                row["default recipe including pinned transfers"] = median(buffers.grade, wait)
                row["default recipe including pinned transfers and staging"] = median(
                    lambda: buffers.grade(bands), wait
                )
                np.testing.assert_array_equal(buffers.picture, round_trip())
                del buffers
                report.setdefault("grade_parity", {})[str(n)] = grade_parity(bands, cp)
            else:
                row.update(file_times(bands))
        report["sizes"][str(n)] = row
        print(n, json.dumps(row, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
