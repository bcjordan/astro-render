"""Command line: astro-render auto-grade | grade | check | mosaic | viewer-check | viewer-build | short."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .auto import LOOKS
from .grade import PALETTES, recipe

FILMS = (".mp4", ".mov", ".m4v")


def _verdict(name, passed, messages, text_checked, seam_checked=True):
    skipped = [] if text_checked else ["text not checked; add --text"]
    skipped += [] if seam_checked else ["too small for the seam check"]
    note = f"  ({'; '.join(skipped)})" if skipped else ""
    print(("pass  " if passed else "FAIL  ") + name + note)
    for m in messages:
        print("      " + m)
    return passed


def _save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _load_tile(path, zero_is_blank=False):
    from .mosaic import Tile

    if str(path).lower().endswith(".asdf"):
        return Tile.from_asdf(path)
    return Tile.from_fits(path, zero_is_blank=zero_is_blank)


def _planes(paths, zero_is_blank):
    """FITS or Roman ASDF images on the grid of the first one, as (tiles, arrays)."""
    from .mosaic import reproject

    tiles = [_load_tile(p, zero_is_blank=zero_is_blank) for p in paths]
    first = tiles[0]
    first.wcs.array_shape = first.data.shape

    def same(t):
        return t.data.shape == first.data.shape and t.wcs.wcs.compare(first.wcs.wcs, tolerance=1e-9)

    return tiles, [t.data if t is first or same(t) else reproject(t.data, t.wcs, first.wcs)[0] for t in tiles]


def _named_layers(args):
    named = [q.split("=", 1) for q in args.layer]
    if any(len(q) != 2 for q in named):
        raise SystemExit("--layer takes INK=FILE, for example gas=f770w.fits")
    inks = [ink for ink, _ in named]
    unknown = [i for i in inks if i not in next(iter(PALETTES.values())).inks]
    if unknown:
        raise SystemExit(f"unknown ink {unknown[0]!r}; choose from gas, core, accent, dust")
    return inks, [f for _, f in named]


NOTE = "Colours are assigned. Display image, not for photometry."


def _finish_still(out, rgb, record, wcs, bits, text, save_provenance=True):
    """Write the picture and its record, check it, and return the exit code."""
    from .grade import to8, to16, write_png
    from .qa import measure_render

    write_png(
        out,
        to16(rgb) if bits == 16 else to8(rgb),
        "lower",
        record if save_provenance else None,
        wcs if save_provenance else None,
    )
    result = measure_render(out, check_text=text)
    if save_provenance:
        _save_json(out.with_suffix(".json"), dict(file=out.name, **record, check=result.to_dict()))
    return int(
        not _verdict(str(out), result.passed, result.messages, result.text_checked, result.seam_checked)
    )


def grade(args):
    from .grade import grade_bands
    from .mosaic import source_rows

    inks, files = _named_layers(args)
    paths = files or ([args.image] if args.image else [])
    if not paths or (files and args.image):
        raise SystemExit("give one FITS image, or one or more --layer INK=FILE")
    tiles, planes = _planes(paths, args.zero_is_blank)
    settings = recipe(bool(inks), args.tone, args.palette)
    for key in ("lo", "hi", "softening", "gamma", "gain", "saturation", "shadow", "limit"):
        value = getattr(args, key)
        if value is not None and key not in settings:
            raise SystemExit(f"--{key} has no effect with these images and this tone")
        settings |= {} if value is None else {key: value}
    bands = list(zip(planes, inks)) if inks else planes[0]
    try:
        rgb, levels = grade_bands(bands, args.tone, args.detail, **settings)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    from .grade import _tone_of

    record = dict(
        kind="measured", palette=settings["palette"],
        tone=(args.tone or _tone_of(settings["palette"]) or "style") if inks else None,
        settings=settings | dict(detail=args.detail),
        layers=[
            dict(ink=inks[i] if inks else None, black=levels[i][0], white=levels[i][1], **t.meta)
            for i, t in enumerate(tiles)
        ],
        sources=source_rows([t.meta for t in tiles]), note=NOTE,
    )  # fmt: skip
    return _finish_still(
        Path(args.out), rgb, record, tiles[0].wcs, args.bits, args.text, not args.no_provenance
    )


def auto(args):
    """Two or three FITS images through auto_grade()."""
    from .auto import auto_grade
    from .hdr import write_hdr_png
    from .mosaic import source_rows

    inks, files = _named_layers(args)
    if bool(files) == bool(args.images):
        raise SystemExit(
            "give two or three FITS images from short to long wavelength, or --layer INK=FILE for each"
        )
    paths = files or args.images
    tiles, planes = _planes(paths, args.zero_is_blank)
    settings = dict(look=args.look, detail=args.detail, black=args.black)
    bands = list(zip(planes, inks)) if inks else planes
    out = Path(args.out)
    try:
        rgb = auto_grade(bands, linear=args.hdr != "sdr", **settings)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    record = dict(
        kind="measured", recipe="auto_grade", settings=settings | dict(hdr=args.hdr),
        layers=[dict(ink=inks[i] if inks else None, **t.meta) for i, t in enumerate(tiles)],
        sources=source_rows([t.meta for t in tiles]), note=NOTE,
    )  # fmt: skip
    if args.hdr == "sdr":
        return _finish_still(out, rgb, record, tiles[0].wcs, args.bits, args.text, not args.no_provenance)
    write_hdr_png(
        out,
        rgb,
        args.hdr,
        origin="lower",
        provenance=None if args.no_provenance else record,
        wcs=None if args.no_provenance else tiles[0].wcs,
    )
    if not args.no_provenance:
        _save_json(out.with_suffix(".json"), dict(file=out.name, **record))
    print(f"wrote {out} in 16-bit {args.hdr.upper()}; the colour check runs on ordinary pictures only")
    return 0


def check(args):
    from .qa import measure_render

    results, good = {}, []
    for f in args.files:
        if Path(f).suffix.lower() in FILMS:
            from .outreach import _video_stream, verify_video_deliverable

            v = _video_stream(f)
            r = verify_video_deliverable(
                f, size=(v["width"], v["height"]), sound=not args.silent, strict=False,
                black_rim=None if v["width"] >= v["height"] else "ends", check_text=args.text,
                allow_jumps=args.allow_jump,
            )  # fmt: skip
            good.append(_verdict(f, r["passed"], r["failures"], args.text))
        else:
            q = measure_render(f, check_text=args.text)
            r = q.to_dict()
            good.append(_verdict(f, q.passed, q.messages, q.text_checked, q.seam_checked))
        results[f] = r
    if args.json:
        _save_json(args.json, results)
    return int(not all(good))


def mosaic(args):
    from astropy.io import fits

    from .mosaic import build_mosaic, mosaic_header, tan_grid

    tiles = [_load_tile(p, zero_is_blank=args.zero_is_blank) for p in args.tiles]
    if args.center:
        ra, dec = args.center
    else:
        h, w = tiles[0].data.shape
        ra, dec = (float(v) for v in tiles[0].wcs.all_pix2world((w - 1) / 2, (h - 1) / 2, 0))
    grid = tan_grid(ra, dec, args.size, args.scale)
    try:
        header = mosaic_header(tiles, grid)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    image, weight, log = build_mosaic(
        tiles, grid, star_sigma=args.star_sigma, min_stars=args.min_stars, step=args.step
    )
    fits.writeto(args.out, image, header, overwrite=True)
    if args.weight_out:
        header["BUNIT"] = ("relative", "summed edge-taper weight, not inverse variance")
        fits.writeto(args.weight_out, weight.astype("f4"), header, overwrite=True)
    _save_json(Path(args.out).with_suffix(".json"), log)
    print(f"stars agree to {log['alignment_rms_px'] or 0:.3f} px; wrote {args.out}")
    return 0


def short(args):
    from .outreach import compose_short

    size = (1920, 1080) if args.wide else (1080, 1920)
    entry = compose_short(
        args.src, args.dst, args.kind, size, args.fit, zoom=args.zoom, audio=args.audio, seed=args.seed,
        start=args.start, duration=args.duration,
    )  # fmt: skip
    _save_json(Path(args.dst).with_suffix(".json"), entry)
    print(json.dumps(entry, indent=1))
    return 0


def viewer_check(args):
    from .viewer import check

    try:
        data = json.loads(Path(args.objects).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"{args.objects} is not valid JSON: {e}")
        return 1
    bad = check(data, args.assets)
    print("\n".join(bad) or "good")
    return int(bool(bad))


def viewer_build(args):
    from .viewer import build

    try:
        print(build(args.out, args.assets, args.objects, args.inline))
    except ValueError as e:
        print(e)
        return 1
    return 0


def parser():
    p = argparse.ArgumentParser(prog="astro-render", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="command", required=True)

    zero = dict(action="store_true", help="treat pixels that are exactly 0 as not observed")
    c = s.add_parser("auto-grade", help="two or three FITS images to a finished picture, without settings")
    c.add_argument("images", nargs="*", metavar="FITS", help="from the shortest wavelength to the longest")
    c.add_argument(
        "--layer", action="append", default=[], metavar="INK=FILE", help="accent, core or gas: short to long"
    )
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--look", choices=LOOKS, default="auto")
    c.add_argument("--detail", type=float, default=0, help="added to the automatic local contrast")
    c.add_argument(
        "--black", type=float, help="percentile for black, about 1 to 3, when cloud fills the field"
    )
    c.add_argument("--bits", type=int, choices=(8, 16), default=8)
    c.add_argument(
        "--hdr", choices=("sdr", "pq", "hlg"), default="sdr", help="pq and hlg write a 16-bit HDR PNG"
    )
    c.add_argument("--text", action="store_true", help="also look for text; needs the ocr extra")
    c.add_argument(
        "--no-provenance", action="store_true", help="omit embedded AVM/JSON provenance and sidecar .json"
    )
    c.add_argument("--zero-is-blank", **zero)
    c.set_defaults(run=auto)

    c = s.add_parser("grade", help="FITS to a graded PNG that carries its sources, then check it")
    c.add_argument("image", nargs="?", help="one FITS image, coloured with the palette's ramp")
    c.add_argument("--layer", action="append", default=[], metavar="INK=FILE")
    c.add_argument("-o", "--out", required=True)
    one, many = recipe(False), recipe(True)

    def default(key):
        a, b = one.get(key, "unused"), many.get(key, "unused")
        return f"default {a} for one image, {b} for layers"

    c.add_argument("--palette", choices=PALETTES, help=default("palette"))
    c.add_argument(
        "--tone",
        choices=("ratio", "agx", "filmic", "lupton"),
        help="default: the one that belongs to the palette; ratio and lupton keep the ratios between bands",
    )
    for key, what in (
        ("lo", "percentile that becomes black"),
        ("hi", "percentile that becomes white"),
        ("softening", "asinh strength; higher lifts faint light"),
        ("gamma", "contrast after the asinh stretch"),
        ("gain", "brightness of every layer before the curve"),
        ("saturation", "colour strength of the agx curve"),
        ("shadow", "extra colour in dark parts, for the ratio curve"),
        ("limit", "highest chroma of cool colours, for the ratio curve"),
    ):
        c.add_argument("--" + key, type=float, help=f"{what}; {default(key)}")
    c.add_argument("--detail", type=float, default=0, help="local contrast, 0 to about 0.5")
    c.add_argument("--bits", type=int, choices=(8, 16), default=8)
    c.add_argument("--text", action="store_true", help="also look for text; needs the ocr extra")
    c.add_argument(
        "--no-provenance", action="store_true", help="omit embedded AVM/JSON provenance and sidecar .json"
    )
    c.add_argument("--zero-is-blank", **zero)
    c.set_defaults(run=grade)

    c = s.add_parser("check", help="check stills and films; exit code 1 if any fail")
    c.add_argument("files", nargs="+")
    c.add_argument("--json")
    c.add_argument("--text", action="store_true", help="also look for text; needs the ocr extra")
    c.add_argument("--silent", action="store_true", help="films are meant to have no sound")
    c.add_argument("--allow-jump", type=float, action="append", default=[], metavar="SECONDS")
    c.set_defaults(run=check)

    c = s.add_parser("mosaic", help="align tiles on their stars and join them")
    c.add_argument("tiles", nargs="+")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--scale", type=float, required=True, help="arcseconds per pixel")
    c.add_argument("--size", type=int, default=2048)
    c.add_argument("--center", type=float, nargs=2, metavar=("RA", "DEC"))
    c.add_argument("--star-sigma", type=float, default=1.5)
    c.add_argument("--min-stars", type=int, default=8)
    c.add_argument("--step", type=int, default=16, help="pixels between exact sky positions; 1 is exact")
    c.add_argument("--weight-out", metavar="FILE", help="also write the weight map")
    c.add_argument("--zero-is-blank", **zero)
    c.set_defaults(run=mosaic)

    c = s.add_parser("viewer-check", help="check a viewer list, and its pictures if a folder is given")
    c.add_argument("objects")
    c.add_argument("assets", nargs="?")
    c.set_defaults(run=viewer_check)

    c = s.add_parser("viewer-build", help="assemble a folder that a static server can host")
    c.add_argument("out")
    c.add_argument("assets")
    c.add_argument("objects")
    c.add_argument("--inline", action="store_true", help="put the list in the page, so it opens from disk")
    c.set_defaults(run=viewer_build)

    c = s.add_parser("short", help="outreach extra: place a film or still on a vertical or wide canvas")
    c.add_argument("src")
    c.add_argument("dst")
    c.add_argument("--kind", choices=("measured", "simulated"), required=True)
    c.add_argument("--wide", action="store_true")
    c.add_argument("--audio", choices=("pulsar", "shock", "wind"), help="invented sound, not data")
    c.add_argument("--fit", default="auto", choices=("auto", "cover", "contain"))
    c.add_argument("--zoom", type=float, default=1)
    c.add_argument("--start", type=float, default=0)
    c.add_argument("--duration", type=float)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(run=short)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
