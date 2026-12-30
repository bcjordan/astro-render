"""Repeat the 0.5 grade and stream checks from native Webb i2d files.

Run with the cuda extra and FFmpeg. Supply a directory containing the three
FITS products named in results/streaming.json. The JSON printed to stdout
is for comparison with the recorded run and does not replace it.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from astro_render import grade as G
from astro_render import hdr as H
from astro_render._color import to_linear


def load(folder):
    from astropy.io import fits

    record = json.loads(Path(__file__).with_name("results").joinpath("streaming.json").read_text())
    for item in record["observations"]:
        y, x = item["y"], item["x"]
        with fits.open(folder / item["file"]) as source:
            plane = np.ascontiguousarray(source["SCI"].data[y : y + 4096, x : x + 4096], dtype="<f4")
        if hashlib.sha256(plane).hexdigest() != item["sha256"]:
            raise ValueError(f"crop changed for {item['file']}")
        yield plane


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--encoders",
        nargs="+",
        choices=["libx265", "hevc_nvenc", "av1_nvenc", "libsvtav1"],
        default=["libx265", "hevc_nvenc", "av1_nvenc"],
    )
    args = parser.parse_args()
    import cupy as cp

    host = list(load(args.folder))
    bands = [cp.asarray(a) for a in host]
    wait = cp.cuda.get_current_stream().synchronize

    def time_grade(fn):
        fn()
        wait()
        times = []
        for _ in range(7):
            start = perf_counter()
            fn()
            wait()
            times.append((perf_counter() - start) * 1000)
        return dict(samples_ms=times, median_ms=median(times))

    report = dict(
        levels=time_grade(lambda: [G.percentile_levels(b, 20, 99.7) for b in bands]),
        grade=time_grade(lambda: G.grade_bands(bands)),
    )
    cpu, points = G.grade_bands(host)
    gpu, report["points"] = G.grade_bands(bands)
    if points != report["points"]:
        raise ValueError("percentile mismatch")
    report["absolute_error"] = float(abs(gpu.get() - cpu).max())
    light = cp.asarray(to_linear(cpu[900:3060, :3900]) * 3)

    def frames():
        for i in range(60):
            yield light[:, i : i + 3840]

    with tempfile.TemporaryDirectory() as folder:
        for encoder in args.encoders:
            path = Path(folder) / "pan.mp4"
            codec = "av1" if "av1" in encoder else "hevc"
            H._frame420(next(frames()), "pq", "linear", None, 1000.0, 0, p010=encoder.endswith("_nvenc"))
            wait()
            start = perf_counter()
            H.write_hdr_mp4(path, frames(), fps=60, codec=codec, encoder=encoder)
            elapsed = perf_counter() - start
            report[encoder] = dict(
                seconds=elapsed,
                fps=60 / elapsed,
                size_bytes=path.stat().st_size,
                verification=H.verify_hdr_stream(path, frames()),
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
