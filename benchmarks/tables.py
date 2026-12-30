"""Write the result tables in BENCHMARKS.md and paper/paper.md from benchmarks/results.

python benchmarks/tables.py            # rewrite the blocks between "table" comments
python benchmarks/tables.py --check    # change nothing, exit 1 if a table is out of date"""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
FILES = [HERE.parent / "BENCHMARKS.md", HERE.parent / "paper" / "paper.md"]
GROUPS = ("nebulae", "galaxies and cluster")
DEFAULT = "ratio curve, mineral inks"
SECOND = "AgX curve, inks of 0.2.0"
PLAIN = "Lupton curve, RGB primaries"


def results(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def table(head, rows):
    line = "|" + "|".join([":--"] + ["--:"] * (len(head) - 1)) + "|"
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [head]] + [line]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])  # fmt: skip


def label(method):
    return (
        method + " (default)"
        if method == DEFAULT
        else method + " (old default)"
        if method == SECOND
        else method.replace("restrain()", "`restrain()`")
    )


def colour(uneven=False):
    fields = results("colour")["fields"]
    groups = [[f["methods"] for f in fields.values() if f["group"] == g] for g in GROUPS]
    rows = []
    for name in groups[0][0]:
        if ("unequal" in name) != uneven:
            continue
        cells = []
        for g in groups:
            passed = sum(m[name]["colour_checks_passed"] for m in g)
            cells += [f"{passed} of {len(g)}", f"{median(m[name]['neon_of_lit_pct'] for m in g):.1f}%"]
        every = [m[name] for g in groups for m in g]
        cells.append(f"{median(m['readable'] for m in every) * 100:.0f}%")
        cells.append(f"{median(m['highlight_lightness_range'] for m in every):.2f}")
        rows.append([label(name).replace(", unequal gains", ""), *cells])
    return table(
        ["Method", "Nebulae passed", "Neon, median", "Galaxies passed", "Neon, median", "Ratio readable", "Highlight range"],
        rows,
    )  # fmt: skip


def by_field():
    names = [
        PLAIN,
        SECOND,
        DEFAULT,
        PLAIN + ", then restrain()",
    ]
    rows = []
    for field, f in results("colour")["fields"].items():
        cells = [f["methods"][n] for n in names]
        rows.append([field, *(f"{c['neon_of_lit_pct']:.1f}% / {c['readable'] * 100:.0f}%" for c in cells)])
    return table(["Neon / ratio readable", *map(label, names)], rows)


def curves():
    return table(
        ["Curve", "Stops with visible change", "Hue drift, degrees"],
        [
            [k, v["stops_with_visible_change"], v["hue_drift_deg"]]
            for k, v in results("colour")["curves"].items()
        ],
    )


def mosaic():
    m = results("mosaic")
    names = {
        "header positions, no matching": "Header positions, no matching",
        "reproject": "reproject",
        "reproject, match_background": "reproject, `match_background=True`",
        "astro-render": "astro-render, star matching included",
    }
    seconds = m["seconds"] | {"astro-render": m["seconds"]["astro_render"]}
    rows = []
    for key, name in names.items():
        s = m["seam_mjy_per_sr"][key]
        took = f"{seconds[key]:.1f}" if key in seconds else ""
        rows.append([name, f"{s['at_edges']:.3f}", f"{s['elsewhere']:.3f}", took])
    return table(["Method", "Step at tile borders, MJy/sr", "Same measure elsewhere", "Seconds"], rows)


def stars():
    m = results("mosaic")
    c = m["closure"]
    return table(
        ["Measure", "Value"],
        [
            ["Stars matched", m["stars_matched"]],
            ["Scatter with header positions only", f"{m['header_only_rms_px']:.2f} px rms"],
            ["Scatter after matching", f"{m['after_fit_rms_px']:.2f} px rms"],
            ["Scatter on stars left out of the fit", f"{m['held_out_rms_px']:.2f} px rms"],
            [
                "Two moved tiles compared with each other, never fitted",
                f"{sum(x * x for x in c['shift_px']) ** 0.5:.2f} px offset, {c['rms_px']:.2f} px rms",
            ],
        ],
    )


def speed():
    s = results("speed")
    sizes = ("1024", "2160", "4096")
    columns = [s[d]["sizes"].get(n, {}) for d in ("cpu", "gpu") for n in sizes]
    steps = list(dict.fromkeys(k for c in columns for k in c if "difference" not in k))
    show = lambda c, k: "" if k not in c else f"{c[k]:.4f}" if c[k] < 0.1 else f"{c[k]:.2f}"  # noqa: E731
    return table(
        ["Step", *(f"{d} {n}" for d in ("CPU", "L4") for n in sizes)],
        [[k, *(show(c, k) for c in columns)] for k in steps],
    )


def gpu_grade():
    rows = []
    for name, result in results("streaming")["grading"].items():
        rows.append(
            [
                name,
                f"{result['levels']['median_ms']:.2f}",
                f"{result['grade']['median_ms']:.2f}",
                f"{result['absolute_error']:.3g}",
                int(result["code_error_10"]),
                int(result["code_error_16"]),
            ]
        )
    return table(
        ["Grade", "Levels (ms)", "Total (ms)", "Max display error", "10-bit error", "16-bit error"], rows
    )


def streaming():
    rows = []
    for name, result in results("streaming")["encoding"].items():
        metrics = result["verification"]
        rows.append(
            [
                name,
                f"{result['fps']:.2f}",
                f"{result['raw_bytes'] / 1e6:,.3f}",
                f"{result['size_bytes'] / 1e6:.3f}",
                f"{metrics['PSNR_Y']:.2f}",
                f"{metrics['SSIM']:.5f}",
                f"{metrics['dark_flat_fraction']:.2%}",
            ]
        )
    return table(
        ["Writer", "Frames/s", "Raw disk (MB)", "MP4 (MB)", "Luma PSNR (dB)", "SSIM", "Dark spans lost"], rows
    )


TABLES = {
    "gpu_grade": gpu_grade, "streaming": streaming, "color": colour,
    "colour": colour, "uneven": lambda: colour(True), "fields": by_field, "curves": curves,
    "stars": stars, "mosaic": mosaic, "speed": speed,
}  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    stale = []
    for path in FILES:
        old = path.read_text(encoding="utf-8")
        new = re.sub(
            r"(<!-- table (\w+) -->\n).*?(<!-- end -->)",
            lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}",
            old,
            flags=re.S,
        )
        if new != old:
            stale.append(path.name)
            if not a.check:
                path.write_text(new, encoding="utf-8")
    print("out of date:" if a.check else "rewritten:", ", ".join(stale) or "none")
    sys.exit(bool(a.check and stale))


if __name__ == "__main__":
    main()
