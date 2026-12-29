"""Download the public files and cut every field to three aligned bands on one grid.

    python benchmarks/fetch_fields.py OUT_DIR [FIELD ...]

Writes FIELD.npz (three float32 planes, FITS row order) and FIELD.json (where they came from).
Pa 30 also produces the tile test in mosaic.json and mosaic.npz. Only the pixels inside each field
are read from the archive, about 6 GB for all nine. The two Chandra files are downloaded whole."""

import json
import sys
import tempfile
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fields import FIELDS

from astro_render import mosaic as M

warnings.filterwarnings("ignore")


def download(url, folder):
    path = Path(folder) / url.rsplit("/", 1)[-1]
    urllib.request.urlretrieve(url, path)
    return path


def tiles_for(field):
    """{band: [Tile, ...]}, each cut to the field with some room around it."""
    jobs = [(band, url) for band, urls in field["bands"].items() for url in urls]
    cutout = *field["center"], field["scale"] * field["size"] * 1.2

    def read(job):
        for wait in (2, 8, None):
            try:
                t = M.Tile.from_fits(job[1], cutout=cutout)
                break
            except OSError:
                if wait is None:
                    raise
                time.sleep(wait)
        t.meta["url"] = job[1]
        return t

    out = {}
    with ThreadPoolExecutor(6) as pool:
        for (band, _), t in zip(jobs, pool.map(read, jobs)):
            out.setdefault(band, []).append(t)
    return out


def chandra(field, folder):
    """Counts per pixel in three energy ranges, both observations added, blurred by one pixel."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import gaussian_filter

    n, planes, meta = field["size"], {b: 0 for b in field["bands"]}, []
    grid = M.tan_grid(*field["center"], n, field["scale"])
    for url in field["events"]:
        path = download(url, folder)
        with fits.open(path) as h:
            ev, head = h["EVENTS"].data, h["EVENTS"].header
            meta.append(M.provenance(h[0].header, head) | dict(url=url))
            names = [c.name.lower() for c in h["EVENTS"].columns]
            i, j = names.index("x") + 1, names.index("y") + 1
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            w.wcs.crval = [head[f"TCRVL{i}"], head[f"TCRVL{j}"]]
            w.wcs.crpix = [head[f"TCRPX{i}"], head[f"TCRPX{j}"]]
            w.wcs.cdelt = [head[f"TCDLT{i}"], head[f"TCDLT{j}"]]
            x, y = grid.all_world2pix(*w.all_pix2world(ev["x"], ev["y"], 1), 0)
            for band, (lo, hi) in field["bands"].items():
                keep = (ev["energy"] >= lo * 1000) & (ev["energy"] < hi * 1000)
                edges = np.arange(n + 1) - 0.5
                planes[band] = planes[band] + np.histogram2d(y[keep], x[keep], [edges, edges])[0]
        path.unlink()
    return {b: gaussian_filter(p.astype("f4"), 1.0) for b, p in planes.items()}, meta


def tile_test(tiles, grid, out):
    """Star scatter and tile seams on three Webb pointings, next to reproject's own co-adder."""
    from astropy.wcs.utils import proj_plane_pixel_scales

    t = time.perf_counter()
    image, _, log = M.build_mosaic(tiles, grid, star_sigma=1.3, min_stars=6)
    seconds = dict(astro_render=time.perf_counter() - t)
    first = [M.reproject(x.data, x.wcs, grid)[0] for x in tiles]
    stars = [M.find_stars(a, 1.3) for a in first]
    k = next(i for i, e in enumerate(log["tiles"]) if e["role"] == "sets the frame")
    before, after, held_out, moved = [], [], [], {k: stars[k][:, :2]}
    rng = np.random.default_rng(0)
    for i in range(len(tiles)):
        if i == k:
            continue
        fit = M.match_stars(stars[i], stars[k], min_stars=6)
        shift = fit["matrix"][:, 2]
        moved[i] = stars[i][:, :2] + shift
        after.append(fit["residuals_px"])
        before.append(fit["residuals_px"] + shift)
        d = before[-1]
        for _ in range(200):  # fit the shift on half the stars, score it on the other half
            order = rng.permutation(len(d))
            a, b = order[: len(d) // 2], order[len(d) // 2 :]
            held_out.append(np.hypot(*(d[b] - np.median(d[a], 0)).T))
    others = [i for i in moved if i != k]
    try:  # the two moved tiles were never compared with each other
        c = M.match_stars(moved[others[0]], moved[others[1]], min_stars=6)
        closure = dict(shift_px=c["matrix"][:, 2].tolist(), stars=c["n"], rms_px=c["rms_px"])
    except M.AlignmentError as e:
        closure = str(e)

    def rms(v):
        return float(np.sqrt(np.mean(np.concatenate(v) ** 2)))

    def score(img, parts):
        return M.seam_step(img, parts)

    plain = M.combine(first, None, feather=1)[0]
    results = {
        "header positions, no matching": score(plain, first),
        "astro-render": log["seam"],
    }
    extra = {}
    try:
        from reproject import reproject_interp
        from reproject.mosaicking import reproject_and_coadd

        pairs = [(x.data, x.wcs) for x in tiles]
        for name, match in (("reproject", False), ("reproject, match_background", True)):
            t = time.perf_counter()
            img, seen = reproject_and_coadd(
                pairs, grid, shape_out=grid.array_shape, reproject_function=reproject_interp,
                match_background=match,
            )  # fmt: skip
            seconds[name] = time.perf_counter() - t
            img[seen == 0] = np.nan  # it writes 0 outside the footprint, which is not a seam
            results[name] = score(img.astype("f4"), first)
            extra[name.split(", ")[-1]] = img.astype("f4")
    except ImportError:
        pass
    scale = float(proj_plane_pixel_scales(grid)[0] * 3600)
    report = dict(
        pixel_arcsec=scale,
        stars_found=[len(s) for s in stars],
        stars_matched=sum(len(a) for a in after),
        header_only_rms_px=rms([np.hypot(*b.T) for b in before]),
        after_fit_rms_px=rms([np.hypot(*a.T) for a in after]),
        held_out_rms_px=rms(held_out),
        closure=closure,
        seam_mjy_per_sr=results,
        seconds=seconds,
        residuals_before_px=np.concatenate(before).round(4).tolist(),
        residuals_after_px=np.concatenate(after).round(4).tolist(),
        log=log,
    )
    (out / "mosaic.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / "mosaic.npz", plain=plain, matched=image, **extra)
    return log


def field_planes(key, field, folder, out):
    grid = M.tan_grid(*field["center"], field["size"], field["scale"])
    if "events" in field:
        return chandra(field, folder)
    tiles = tiles_for(field)
    planes, meta = {}, [t.meta for ts in tiles.values() for t in ts]
    if key == "pa30":
        fine = M.tan_grid(*field["center"], 2240, 0.11)
        log = tile_test(tiles["F770W"], fine, out)
        ratio = 0.11 / field["scale"]
        moves = [np.array(e["shift_px"]) * ratio for e in log["tiles"]]
        for band, ts in tiles.items():  # few stars at long wavelengths: reuse the F770W shifts
            done = [M.reproject(t.data, t.wcs, grid, np.c_[np.eye(2), m])[0] for t, m in zip(ts, moves)]
            planes[band] = M.repair_holes(M.combine(done, M.match_backgrounds(done)[0])[0])[0]
        return planes, meta
    for band, ts in tiles.items():
        done = [M.reproject(t.data, t.wcs, grid)[0] for t in ts]
        if "combine" in field:
            joined = np.fmin.reduce(done)
        else:
            joined = M.combine(done, M.match_backgrounds(done)[0])[0] if len(done) > 1 else done[0]
        planes[band] = M.repair_holes(joined)[0]
    return planes, meta


def main(out, *keys):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for key in keys or FIELDS:
        field, t = FIELDS[key], time.perf_counter()
        with tempfile.TemporaryDirectory() as folder:
            planes, meta = field_planes(key, field, folder, out)
        stack = np.stack(list(planes.values())).astype("f4")
        np.savez_compressed(out / f"{key}.npz", planes=stack)
        info = {k: field[k] for k in ("name", "telescope", "center", "scale", "size")}
        info |= dict(bands=list(planes), sources=M.source_rows(meta), files=meta)
        (out / f"{key}.json").write_text(json.dumps(info, indent=1))
        covered = np.isfinite(stack).mean((1, 2)).round(3).tolist()
        print(key, stack.shape, "covered", covered, f"{time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
