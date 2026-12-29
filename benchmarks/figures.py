"""Draw every figure from the field cut-outs, the example viewer and benchmarks/results.

    python benchmarks/figures.py FIELDS_DIR PICTURES_DIR [--serif FONT.ttf] [--sans FONT.ttf]

FIELDS_DIR comes from fetch_fields.py and PICTURES_DIR from compare_rgb.py. Files named readme_*
are simpler versions that stay legible in a 900 pixel column. Figure 4 photographs the example
viewer and needs Playwright with Chromium."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper" / "figures"
BLACK, IVORY, GREY = (5 / 255, 6 / 255, 8 / 255), "#d9d3c5", "#a09a8e"
COPPER, SLATE, LINE = "#c4794a", "#7f93ab", "#4a4a4c"
SMALL, BODY, HEAD, TITLE = 13, 14.5, 20, 27
plt.rcParams.update({
    "figure.facecolor": BLACK, "axes.facecolor": BLACK, "savefig.facecolor": BLACK, "text.color": IVORY,
    "axes.edgecolor": LINE, "axes.labelcolor": IVORY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.linewidth": 0.8, "font.size": SMALL,
})  # fmt: skip
FONT = {}


def results(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def text(fig, x, y, words, size=BODY, face="sans", **k):
    return fig.text(x, y, words, fontproperties=FONT[face], fontsize=size, **k)


def check_labels(fig):
    """Refuse a figure in which two labels overlap or one leaves the page."""
    fig.canvas.draw()
    page, boxes = fig.bbox, []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent()
            boxes.append((t.get_text(), b))
            assert b.x0 >= page.x0 and b.x1 <= page.x1 and b.y0 >= page.y0 and b.y1 <= page.y1, t.get_text()
    for i, (a, p) in enumerate(boxes):
        for b, q in boxes[i + 1 :]:
            if min(p.x1, q.x1) - max(p.x0, q.x0) > 1 and min(p.y1, q.y1) - max(p.y0, q.y0) > 1:
                raise AssertionError(f"{a!r} overlaps {b!r}")


def save(fig, name, dpi=150):
    check_labels(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=dpi, pil_kwargs=dict(quality=88) if name.endswith("jpg") else None)
    plt.close(fig)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def picture(fig, box, image):
    ax = fig.add_axes(box)
    ax.imshow(image)
    bare(ax)
    return ax


def chart(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)
    for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        t.set_fontproperties(FONT["sans"])
        t.set_fontsize(SMALL)


ROWS = {
    "casa": ("Cas A", "Webb MIRI\nF770W, F1280W,\nF2100W"),
    "casa_xray": ("Cas A, X-ray", "Chandra ACIS-S\n0.5 to 6 keV"),
    "m51": ("M51", "Hubble ACS\nF435W, F555W,\nF814W"),
    "smacs": ("SMACS J0723", "Webb NIRCam\nF090W, F200W,\nF444W"),
}
COLUMNS = {
    "lupton_curve_rgb_primaries": ("Lupton curve, RGB primaries", "Lupton RGB"),
    "agx_curve_inks_of_0_2_0": ("AgX curve, inks of 0.2.0", "Default of version 0.2.0"),
    "ratio_curve_mineral_inks": ("ratio curve, mineral inks", "astro-render default"),
    "lupton_curve_rgb_primaries_then_restrain": (
        "Lupton curve, RGB primaries, then restrain()", "Lupton RGB, then restrain()",
    ),
}  # fmt: skip
CROP = {"m51": (300, 560, 1300, 1400)}


def grid_of_fields(folder, rows, columns, fig, left, top, w, h, step_x, step_y, size, px):
    found = results("colour")["fields"]
    for i, key in enumerate(rows):
        name, detail = ROWS[key]
        y = top - i * step_y
        text(fig, 0.02, y + h - 0.008, name, size + 4, va="top")
        if left > 0.12:
            text(fig, 0.02, y + h - 0.045, detail, size - 1, color=GREY, va="top", linespacing=1.45)
        for j, slug in enumerate(columns):
            full, title = COLUMNS[slug]
            im = Image.open(Path(folder) / f"{key}__{slug}.png")
            ax = picture(fig, [left + j * step_x, y, w, h], im.resize((px, px), Image.LANCZOS))
            m = found[name]["methods"][full]
            text(
                fig, left + j * step_x, y - 0.0085,
                f"neon {m['neon_of_lit_pct']:.1f}%   ratio readable {m['readable'] * 100:.0f}%", size - 1, va="top",
                color=IVORY,
            )  # fmt: skip
            if i == 0:
                ax.set_title(title, fontproperties=FONT["sans"], fontsize=size, loc="left", pad=7)


def figure_1(folder):
    fig = plt.figure(figsize=(17, 18.1))
    text(fig, 0.02, 0.974, "Mineral inks remove neon and keep most of the band ratio", TITLE, "serif")
    text(
        fig, 0.02, 0.933,
        "Every picture in a row has the same three bands, black and white points, band gains and mean lightness.\n"
        "Neon: share of lit pixels with a strong pink, violet, cyan, blue or green. Ratio readable: how much of the short-to-long band ratio the colour still shows.",
        BODY, color=GREY, linespacing=1.5,
    )  # fmt: skip
    grid_of_fields(folder, ROWS, COLUMNS, fig, 0.135, 0.703, 0.211, 0.1982, 0.2165, 0.2252, BODY, 640)
    save(fig, "fig1_inks_and_curves.jpg", 130)
    fig = plt.figure(figsize=(9, 7.35))
    names = list(COLUMNS)[:1] + list(COLUMNS)[2:]
    for i, key in enumerate(("casa", "m51")):
        y = 0.53 - i * 0.5
        text(fig, 0.012, y + 0.437, ROWS[key][0], 17)
        for j, slug in enumerate(names):
            full, title = COLUMNS[slug]
            im = Image.open(Path(folder) / f"{key}__{slug}.png").resize((560, 560), Image.LANCZOS)
            picture(fig, [0.012 + j * 0.328, y + 0.0, 0.32, 0.392], im)
            text(fig, 0.012 + j * 0.328, y + 0.403, title, 12.5, color=GREY)
    save(fig, "readme_colour.jpg", 200)


def figure_2(fields):
    m = results("mosaic")
    planes = np.load(Path(fields) / "mosaic.npz")
    box = slice(1100, 1990), slice(320, 1990)
    fig = plt.figure(figsize=(17, 9.6))
    text(fig, 0.03, 0.949, "Three Webb pointings joined, before and after matching", TITLE, "serif")
    text(
        fig,
        0.03,
        0.916,
        "Pa 30, MIRI F770W, programme 9111. Both images use the same grey scale.",
        color=GREY,
    )
    images = {}
    for i, (key, name) in enumerate(
        (("plain", "Header positions, no matching"), ("matched", "Stars and backgrounds matched"))
    ):
        a = planes[key][::-1][box]
        mid = np.nanmedian(planes[key])
        grey = np.where(np.isfinite(a), np.clip((a - mid + 0.45) / 1.3, 0, 1), 0) ** 0.9
        images[name] = np.repeat(np.uint8(grey * 235)[..., None], 3, 2)
        ax = picture(fig, [0.03 + i * 0.475, 0.432, 0.465, 0.4388], images[name])
        ax.set_title(name, fontproperties=FONT["sans"], fontsize=BODY, loc="left", pad=7)

    ax = fig.add_axes([0.065, 0.09, 0.385, 0.265])
    bins = np.linspace(0, 1.4, 43)
    before = np.hypot(*np.array(m["residuals_before_px"]).T)
    after = np.hypot(*np.array(m["residuals_after_px"]).T)
    ax.hist(before, bins, color=SLATE, histtype="stepfilled", alpha=0.85)
    ax.hist(after, bins, color=COPPER, histtype="stepfilled", alpha=0.95)
    top = ax.get_ylim()[1]
    ax.set(xlim=(0, 1.4), ylim=(0, top), xticks=np.arange(0, 1.5, 0.2), yticks=range(10, int(top) + 1, 10))
    ax.set_title(
        "Distance between matched stars", fontproperties=FONT["serif"], fontsize=HEAD, loc="left", pad=10
    )
    k = dict(fontproperties=FONT["sans"], fontsize=BODY)
    ax.text(0.3, top * 0.84, f"after matching, {m['after_fit_rms_px']:.2f} px rms", color=COPPER, **k)
    ax.text(0.94, top * 0.44, f"headers only, {m['header_only_rms_px']:.2f} px rms", color=SLATE, **k)
    ax.set_xlabel(f"pixels of 0.11 arcseconds, {m['stars_matched']} stars", **k)
    ax.set_ylabel("stars", **k)
    chart(ax)

    ax = fig.add_axes([0.665, 0.09, 0.305, 0.265])
    seams = m["seam_mjy_per_sr"]
    names = ["header positions, no matching", "reproject", "reproject, match_background", "astro-render"]
    label = ["No matching", "reproject", "reproject, match_background", "astro-render"]
    value = [seams[n]["at_edges"] for n in names]
    y = np.arange(4)[::-1]
    ax.barh(y, value, 0.55, color=[SLATE, SLATE, COPPER, COPPER])
    for q, v in zip(y, value):
        ax.text(v + 0.004, q, f"{v:.3f}", va="center", **k)
    ax.axvline(np.mean([seams[n]["elsewhere"] for n in names]), color=IVORY, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(y, label)
    ax.set(xlim=(0, 0.25), xticks=[0, 0.05, 0.1, 0.15, 0.2])
    ax.set_title(
        "Brightness step at tile borders", fontproperties=FONT["serif"], fontsize=HEAD, loc="left", pad=10
    )
    ax.set_xlabel("MJy per steradian. Dashed: away from borders", **k)
    chart(ax)
    for t in ax.get_yticklabels():
        t.set_color(IVORY)
        t.set_fontsize(BODY)
    save(fig, "fig2_joining_tiles.jpg", 130)
    fig = plt.figure(figsize=(9, 2.95))
    for i, (name, im) in enumerate(images.items()):
        picture(fig, [0.012 + i * 0.494, 0.03, 0.482, 0.785], im)
        text(fig, 0.012 + i * 0.494, 0.865, name, 13)
    save(fig, "readme_mosaic.jpg", 200)


def figure_3():
    folder = HERE.parent / "examples" / "viewer"
    objects = json.loads((folder / "objects.json").read_text())["objects"]
    fig = plt.figure(figsize=(17, 11.75))
    text(fig, 0.02, 0.953, "Five objects, from telescope data and as models", TITLE, "serif")
    text(
        fig, 0.02, 0.922,
        "Pa 30, Cassiopeia A, the Crab Nebula and SN 1987A are supernova remnants. Eta Carinae is a living star inside its own ejecta.",
        color=GREY,
    )  # fmt: skip
    rows = [
        (0, "Grey scale", "telescope data"),
        (1, "Colour", "telescope data,\nassigned colours"),
        (3, "Model", "simulated"),
    ]
    for i, (view, name, kind) in enumerate(rows):
        y = 0.607 - i * 0.2905
        text(fig, 0.02, y + 0.25, name, 18, "serif", va="top")
        text(fig, 0.02, y + 0.218, kind, SMALL, color=GREY, va="top", linespacing=1.4)
        for j, o in enumerate(objects):
            v = o["views"][view]
            im = Image.open(folder / "assets" / v["src"]).resize((560, 560), Image.LANCZOS)
            ax = picture(fig, [0.122 + j * 0.1755, y, 0.172, 0.2489], im)
            if i == 0:
                ax.set_title(o["name"], fontproperties=FONT["sans"], fontsize=BODY, loc="left", pad=6)
            if v.get("retouched"):
                text(fig, 0.122 + j * 0.1755, y - 0.006, "Retouched: core drawn in", SMALL, va="top")
    save(fig, "fig3_five_objects.jpg", 130)


def photographs(folder, fonts):
    """The example viewer on a wide and a narrow screen, opened from disk."""
    from playwright.sync_api import sync_playwright

    from astro_render.viewer import build

    src = HERE.parent / "examples" / "viewer"
    page = build(folder, src / "assets", src / "objects.json", inline=True) / "index.html"
    face = "".join(
        f'@font-face{{font-family:"F{i}";src:url("{Path(f).as_uri()}")}}' for i, f in enumerate(fonts)
    )
    use = 'provenance-viewer{--viewer-font:"F0",sans-serif;--viewer-mono:"F0",sans-serif}'
    out = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for size, link, wipe in ((1080, 1048), "crab/2", True), ((390, 1048), "sn1987a/2", False):
            tab = browser.new_page(viewport=dict(width=size[0], height=size[1]), device_scale_factor=2)
            tab.goto(f"{page.as_uri()}#{link}")
            tab.wait_for_selector("provenance-viewer[ready]")
            tab.add_style_tag(content=face + use)
            if wipe:
                tab.get_by_role("button", name="Compare").click()
            else:
                tab.get_by_text("Provenance").click()
            tab.wait_for_timeout(900)
            tab.screenshot(path=folder / f"{size[0]}.png")
            shot = Image.open(folder / f"{size[0]}.png").convert("RGB")
            if not wipe:  # stop after the first source instead of cutting through a line
                end = tab.locator("tbody tr").nth(1).bounding_box()["y"]
                shot.paste((5, 6, 8), (0, round(end * 2) + 2, *shot.size))
            out.append(shot)
        browser.close()
    return out


def figure_4(fonts):
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        wide, narrow = photographs(Path(t), fonts)
    fig = plt.figure(figsize=(17, 12.2))
    text(fig, 0.02, 0.951, "Every view names its telescope, or says that there was none", TITLE, "serif")
    text(
        fig, 0.02, 0.918,
        "Left: two views of the Crab Nebula compared. Right: the same page on a phone, with the sources of one picture open.",
        color=GREY,
    )  # fmt: skip
    h = 0.87
    w = h * 12.2 / 17
    ww, nw = w * wide.width / wide.height, w * narrow.width / narrow.height
    picture(fig, [0.02, 0.022, ww, h], wide)
    picture(fig, [0.98 - nw, 0.022, nw, h], narrow)
    save(fig, "fig4_viewer.jpg", 130)
    wide.resize((1500, round(1500 * wide.height / wide.width)), Image.LANCZOS).save(
        OUT / "readme_viewer.jpg", quality=88
    )


def figure_5():
    speed = results("speed")
    cpu, gpu = speed["cpu"]["sizes"]["2160"], speed["gpu"]["sizes"]["2160"]
    move = gpu["copy three bands to the GPU"] + gpu["copy the picture back"]
    rows = [
        ("Astropy make_lupton_rgb", cpu["astropy make_lupton_rgb"], None),
        ("Lupton curve, this package", cpu["Lupton curve only"], gpu["Lupton curve only"] + move),
        ("Ratio curve", cpu["ratio curve only"], gpu["ratio curve only"] + move),
        ("Default recipe, percentiles and stretch included", cpu["default recipe, three bands"], gpu["default recipe, three bands"] + move),
        ("AgX curve with local contrast", cpu["AgX curve with local contrast"], gpu["AgX curve with local contrast"] + move),
        ("Picture check, without text", cpu["picture check, no text"], None),
    ]  # fmt: skip
    fig = plt.figure(figsize=(12, 5.9))
    text(fig, 0.03, 0.915, "Seconds per 2160 × 2160 picture", 23)
    text(fig, 0.03, 0.855, "Three bands in, 8-bit colour out. GPU times include both copies.", color=GREY)
    ax = fig.add_axes([0.44, 0.13, 0.52, 0.68])
    y = np.arange(len(rows))[::-1].astype(float)
    k = dict(va="center", fontproperties=FONT["sans"], fontsize=BODY)
    for q, (_, a, b) in zip(y, rows):
        ax.barh(q + (0.19 if b else 0), a, 0.34, color=SLATE)
        ax.text(a + 0.08, q + (0.19 if b else 0), f"{a:.2f}", **k)
        if b:
            ax.barh(q - 0.19, b, 0.34, color=COPPER)
            ax.text(b + 0.08, q - 0.19, f"{b:.2f}", color=COPPER, **k)
    ax.set_yticks(y, [r[0] for r in rows])
    top = max(r[1] for r in rows)
    ax.set_xlim(0, top * 1.12)
    ax.set_xlabel("seconds", fontproperties=FONT["sans"], fontsize=BODY)
    ax.text(top * 0.55, 4.6, "CPU, 8 virtual cores", color=SLATE, **k)
    ax.text(top * 0.55, 4.1, "NVIDIA L4", color=COPPER, **k)
    chart(ax)
    for t in ax.get_yticklabels():
        t.set_color(IVORY)
        t.set_fontsize(BODY)
    save(fig, "fig5_time_per_picture.png", 130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fields")
    p.add_argument("pictures")
    p.add_argument("--serif")
    p.add_argument("--sans")
    p.add_argument("--only", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = p.parse_args()
    FONT["serif"] = FontProperties(fname=a.serif) if a.serif else FontProperties(family="serif")
    FONT["sans"] = FontProperties(fname=a.sans) if a.sans else FontProperties(family="sans-serif")
    draw = {
        1: lambda: figure_1(a.pictures), 2: lambda: figure_2(a.fields), 3: figure_3,
        4: lambda: figure_4([a.sans] if a.sans else []), 5: figure_5,
    }  # fmt: skip
    for k in a.only:
        draw[k]()


if __name__ == "__main__":
    main()
