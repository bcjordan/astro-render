"""Line up telescope images on their stars, match tile backgrounds, and join them with a record.

    from astro_render.mosaic import Tile, build_mosaic, tan_grid
    grid = tan_grid(ra, dec, 2048, 0.11)
    image, weight, log = build_mosaic([Tile.from_fits(p) for p in paths], grid)
    log["alignment_rms_px"], log["repaired_fraction"], log["sources"]

The header WCS is the starting point; a shift (or shift, turn and scale) measured on shared
stars is added to it. A tile with too few matching stars raises AlignmentError and is never
placed on trust. Blank sky stays NaN unless it is a small enclosed hole. The result is a
picture: the background step removes additive offsets and is not photometry."""

from __future__ import annotations

import hashlib
import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from ._color import namespace
from ._filters import _strips
from ._header import core_cards, merge_cards, provenance, source_rows

__all__ = [
    "AlignmentError",
    "Tile",
    "build_mosaic",
    "combine",
    "find_stars",
    "match_backgrounds",
    "match_stars",
    "mosaic_header",
    "provenance",
    "repair_holes",
    "reproject",
    "seam_step",
    "source_rows",
    "tan_grid",
    "wcs_sampling_error",
]


class AlignmentError(RuntimeError):
    """Raised when a tile cannot be tied to the others by its stars."""


@dataclass
class Tile:
    """One image on its own pixel grid.

    data holds NaN where there is no measurement. meta (telescope, programme, filter, date and
    so on) is copied into the log. cards holds a few FITS cards exactly as written, for the
    header of a joined image."""

    data: np.ndarray
    wcs: object
    obs_id: str
    meta: dict = field(default_factory=dict)
    cards: dict = field(default_factory=dict)

    @classmethod
    def from_fits(cls, path, ext=None, weight="auto", zero_is_blank=False, cutout=None):
        """Read an image and its provenance from a FITS file or an https address.

        ext defaults to SCI when present, otherwise to the first two-dimensional image.

        Pixels without a measurement become NaN. They are found from NaN values, from the BLANK
        card of integer images, and from a weight map: weight="auto" uses an extension named WHT,
        WEIGHT or EXP of the same shape if there is one, weight may also be an extension name or an
        array, and weight=None ignores it. A weight of zero means blank. An exact 0.0 in the image
        is kept, because zero counts is a measurement in X-ray and background-subtracted images.
        Some archive mosaics without a weight map mark uncovered sky with 0. For those, and only
        those, pass zero_is_blank=True.

        cutout=(ra, dec, width) in degrees, degrees and arcseconds reads only that square. With an
        https address only those bytes are downloaded, which needs fsspec and aiohttp."""
        from astropy.io import fits
        from astropy.wcs import WCS

        remote = str(path).startswith(("https://", "http://"))
        with fits.open(path, **(dict(use_fsspec=True) if remote else {})) as hdus:
            if ext is None:
                images = [h for h in hdus if h.is_image and getattr(h, "shape", ()) and len(h.shape) == 2]
                if not images:
                    raise ValueError(f"{path}: no two-dimensional image")
                hdu = next((h for h in images if h.name == "SCI"), images[0])
            else:
                hdu = hdus[ext]
            header = hdu.header
            meta = provenance(hdus[0].header, header)
            cards = core_cards(hdus[0].header, header)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # distortion and date notes that do not affect the fit
                wcs = WCS(header, hdus) if "CPDIS1" in header else WCS(header)
            box = slice(None), slice(None)
            if cutout is not None:
                box = _cutout(wcs, hdu.shape, *cutout)
                wcs = wcs[box]
            data = np.asarray(hdu.section[box] if cutout is not None else hdu.data).astype("f4")
            if isinstance(weight, str):
                names = ("WHT", "WEIGHT", "EXP") if weight == "auto" else (weight,)
                found = [h for h in hdus[1:] if h.name in names and h.is_image and h.shape == hdu.shape]
                if not found and weight != "auto":
                    raise ValueError(f"{path}: no weight extension {weight!r} with the shape of the image")
                map_ = (found[0].section[box] if cutout is not None else found[0].data) if found else None
            else:
                map_ = None if weight is None else np.asarray(weight)[box]
        if map_ is not None:
            data[~(np.asarray(map_) > 0)] = np.nan
        if zero_is_blank:
            data[data == 0] = np.nan
        parts = [str(path).rsplit("/", 1)[-1].split(".fits")[0], meta.get("filter")]
        return cls(data, wcs, " ".join(p for p in parts if p), meta, cards)

    @classmethod
    def from_asdf(cls, path, cutout=None, *, dq_mask=None, weight="auto"):
        """Read a NASA Roman WFI L2 or L3 ASDF file and its AVM provenance.

        Requires the optional ``[roman]`` extra (``asdf``, ``asdf-astropy``, ``gwcs``, ``lz4``).
        Masks ``roman.dq`` bits matching ``dq_mask`` (default ``DO_NOT_USE | SATURATED | JUMP_DET``)
        and zero-weight pixels in ``roman.weight`` (when ``weight="auto"``) to ``NaN``.
        ``cutout=(ra, dec, width)`` in degrees, degrees and arcseconds reads only that sky box."""
        from .roman import ROMAN_DQ_MASK, read_roman_asdf

        mask = ROMAN_DQ_MASK if dq_mask is None else dq_mask
        data, wcs, obs_id, meta, cards = read_roman_asdf(path, cutout=cutout, dq_mask=mask, weight=weight)
        return cls(data, wcs, obs_id, meta, cards)


def _cutout(wcs, shape, ra, dec, width):
    """Slices of the pixels that a square of sky touches, whatever way the image is turned."""
    half = width / 7200
    d = np.linspace(-half, half, 9)
    e, n = (v.ravel() for v in np.meshgrid(d, d))
    x, y = wcs.all_world2pix(ra + e / np.cos(np.radians(dec)), dec + n, 0, quiet=True)
    x0, x1 = max(int(np.nanmin(x)) - 2, 0), min(int(np.nanmax(x)) + 3, shape[1])
    y0, y1 = max(int(np.nanmin(y)) - 2, 0), min(int(np.nanmax(y)) + 3, shape[0])
    if x1 <= x0 or y1 <= y0:
        raise ValueError("the cutout lies outside the image")
    return slice(y0, y1), slice(x0, x1)


def tan_grid(ra, dec, n, arcsec_per_px):
    """n x n gnomonic grid centred on (ra, dec) in degrees: north up, east left."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [(n + 1) / 2] * 2
    w.wcs.cdelt = [-arcsec_per_px / 3600, arcsec_per_px / 3600]
    w.array_shape = (n, n)
    return w


# --------------------------------------------------------------------------- resampling
def _smooth(values, ok, sigma):
    """Gaussian smoothing that ignores missing pixels; returns (smoothed, local coverage)."""
    cover = ndi.gaussian_filter(ok.astype("f4"), sigma)
    total = ndi.gaussian_filter(np.where(ok, values, 0).astype("f4"), sigma)
    return total / np.maximum(cover, 1e-6), cover


def _source_pixels(wcs, grid, x, y):
    """Where grid pixels (x, y) fall in an image with the given WCS."""
    # Registration on the very same undistorted tangent plane is already in
    # source pixels. A trip through sky coordinates also perturbs exact edges
    # by roundoff, which can turn the first or last pixel into missing data.
    if wcs is grid and not getattr(grid, "has_distortion", True):
        if list(grid.wcs.ctype) == ["RA---TAN", "DEC--TAN"] and not grid.wcs.get_pv():
            return x, y
    return wcs.all_world2pix(*grid.all_pix2world(x, y, 0), 0, quiet=True)


def wcs_sampling_error(wcs, grid, step=16):
    """Largest error, in image pixels, that ``step`` causes in reproject on this pair.

    Compares the interpolated position with the exact one at the centre of every cell, where a
    smooth distortion differs most. 0 for step=1, which computes every pixel."""
    if step == 1:
        return 0.0
    height, width = grid.array_shape
    gy, gx = np.mgrid[0 : height + step : step, 0 : width + step : step].astype("f8")
    exact = np.array(_source_pixels(wcs, grid, gx[:-1, :-1] + step / 2, gy[:-1, :-1] + step / 2))
    corner = np.array(_source_pixels(wcs, grid, gx, gy))
    middle = (corner[:, :-1, :-1] + corner[:, 1:, :-1] + corner[:, :-1, 1:] + corner[:, 1:, 1:]) / 4
    return float(np.nanmax(np.hypot(*(exact - middle)), initial=0.0))


def reproject(image, wcs, grid, moved=None, order=3, step=16):
    """Resample once onto the grid; returns (image, footprint).

    moved is a 2 x 3 matrix taking measured grid pixels (x, y, 1) to corrected ones. Pixels
    touched by missing data become NaN. Surface brightness is interpolated, not flux-conserved;
    use the reproject package when flux conservation matters.

    Sky positions are computed every ``step`` pixels and interpolated between. For the archive
    mosaics we tried, which have no distortion left, that is off by less than 0.001 pixels. It is
    worse for raw frames with strong distortion or near a pole. wcs_sampling_error() measures it
    for your images, and step=1 computes every pixel exactly, in more time. With a CuPy
    image both results stay on the GPU. Only the WCS coordinates are computed on the CPU."""
    height, width = grid.array_shape
    gy, gx = np.mgrid[0 : height + step : step, 0 : width + step : step].astype("f8")
    ux, uy = gx, gy
    if moved is not None:
        linear, shift = moved[:, :2], moved[:, 2]
        if np.array_equal(linear, np.eye(2)):
            ux, uy = gx - shift[0], gy - shift[1]
        else:
            q = np.linalg.solve(linear, np.stack([gx.ravel() - shift[0], gy.ravel() - shift[1]]))
            ux, uy = q.reshape(2, *gx.shape)
    sx, sy = _source_pixels(wcs, grid, ux, uy)
    if namespace(image) is not np:
        from . import _cuda_mosaic

        return _cuda_mosaic.reproject(image, sx, sy, (height, width), order, step)
    ok = np.isfinite(image)
    complete = ok.all()
    full = np.asarray(image, "f4")
    if not complete:
        full = np.where(ok, full, _smooth(full, ok, 2.0)[0])  # keeps the spline from ringing at holes
        mask = ok.astype("f4")
    # Prefilter the entire tile once. Splitting before this step would introduce seams.
    if order > 1:
        full = ndi.spline_filter(full, order=order, mode="constant")
    xx = np.arange(width, dtype="f4") / step

    def sample(y):
        coords = np.broadcast_arrays(y, xx)
        at = np.stack([ndi.map_coordinates(v, coords, order=1) for v in (sy, sx)])
        out = ndi.map_coordinates(full, at, order=order, output="f4", prefilter=False, cval=np.nan)
        if not complete:
            out[ndi.map_coordinates(mask, at, order=1) <= 0.98] = np.nan
        return out

    yy = np.broadcast_to((np.arange(height, dtype="f4") / step)[:, None], (height, width))
    out = _strips(sample, yy, 1)
    return out, np.isfinite(out)


# --------------------------------------------------------------------------- stars
def _local_noise(d, sigma):
    """Robust noise map of a difference image from block medians."""
    b = max(8, int(sigma * 8))
    if namespace(d) is not np:
        from . import _cuda_mosaic

        return _cuda_mosaic.local_noise(d, b)
    h, w = (s // b * b for s in d.shape)
    blocks = abs(d[:h, :w]).reshape(h // b, b, w // b, b).swapaxes(1, 2).reshape(h // b, w // b, -1)
    noise = ndi.median_filter(np.median(blocks, -1, overwrite_input=True) * 1.48, 5)
    noise = ndi.zoom(noise, b, order=1, mode="nearest", grid_mode=True)
    return np.pad(noise, ((0, d.shape[0] - h), (0, d.shape[1] - w)), mode="edge") + 1e-12


def find_stars(image, sigma=1.5, limit=600, snr=8.0, roundness=0.35, border=8):
    """Round, compact sources as rows of (x, y, brightness), brightest first.

    sigma is the star width in pixels. Elongated knots, filaments and image borders are left out.
    This is a small matched detector for registration, not a photometric catalogue.
    A CuPy input runs detection on the device. Only candidate patches are transferred
    for the centroid fit, and the returned catalogue is always a NumPy array."""
    xp = namespace(image)
    if xp is np:
        filters = ndi
    else:
        from cupyx.scipy import ndimage as filters

    ok = xp.isfinite(image)
    complete = bool(ok.all())
    z = xp.asarray(image, "f4") if complete else xp.where(ok, image, xp.nanmedian(image)).astype("f4")
    d = filters.gaussian_filter(z, sigma) - filters.gaussian_filter(z, sigma * 2.2)
    if complete and border > 0:
        inner = ok
        inner[:border] = inner[-border:] = False
        inner[:, :border] = inner[:, -border:] = False
    else:
        inner = filters.binary_erosion(ok, iterations=border, brute_force=xp is not np)
    noise = _local_noise(d, sigma)
    peak = d == filters.maximum_filter(d, int(6 * sigma) | 1)
    y, x = xp.nonzero(peak & inner & (d > snr * noise))
    order = xp.argsort(-d[y, x] / noise[y, x])[: limit * 3]
    r = max(3, round(2.5 * sigma))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    width = 2 * (1.3 * sigma) ** 2
    out = []
    y, x = y[order], x[order]
    inside = (y >= 2 * r) & (x >= 2 * r) & (y < d.shape[0] - 2 * r) & (x < d.shape[1] - 2 * r)
    y, x = y[inside], x[inside]
    if xp is not np:
        at = y[:, None, None] + xp.asarray(dy), x[:, None, None] + xp.asarray(dx)
        patches = xp.stack([d[at], z[at]]).get()
        y, x = xp.stack([y, x]).get()
    for idx, (i, j) in enumerate(zip(y, x)):
        region = np.s_[i - r : i + r + 1, j - r : j + r + 1]
        residual = d[region] if xp is np else patches[0, idx]
        q = residual.clip(0)
        xx, yy, xy = ((q * v).sum() / q.sum() for v in (dx * dx, dy * dy, dx * dy))
        if np.hypot(xx - yy, 2 * xy) / (xx + yy) > roundness:
            continue
        p = z[region] if xp is np else patches[1, idx]
        p = (p - np.median(np.r_[p[0], p[-1], p[:, 0], p[:, -1]])).clip(0)
        cx = cy = 0.0
        for _ in range(12):  # Gaussian-weighted centroid
            g = p * np.exp(-((dx - cx) ** 2 + (dy - cy) ** 2) / width)
            s = g.sum() + 1e-12
            mx, my = 1.6 * ((g * dx).sum() / s - cx), 1.6 * ((g * dy).sum() / s - cy)
            cx += mx
            cy += my
        if np.hypot(cx, cy) < 1.5:
            out.append((j + cx, i + cy, float(residual[r, r])))
        if len(out) >= limit:
            break
    return np.array(out).reshape(-1, 3)


def _fit(a, b, model):
    """2 x 3 matrix that carries points a onto b."""
    if model == "similarity" and len(a) >= 3:
        ca, cb = a.mean(0), b.mean(0)
        u, v = a - ca, b - cb
        s = (u**2).sum()
        c = (u * v).sum() / s
        d = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / s
        linear = np.array([[c, -d], [d, c]])
        return np.c_[linear, cb - linear @ ca]
    shift = np.median(b - a, 0) if len(a) < 20 else (b - a).mean(0)
    return np.c_[np.eye(2), shift]


def match_stars(p, q, radius=25.0, tol=1.5, model="shift", min_stars=8):
    """Transform that carries star list p onto q: a vote on the offset, then a robust fit.

    Returns the matrix, the number of one-to-one matches ``n``, their rms scatter after the fit,
    ``chance`` (matches expected from unrelated stars at that tolerance) and ``residuals_px``.
    model is "shift", or "similarity" for shift, small turn and scale."""
    if model not in ("shift", "similarity"):
        raise ValueError("model must be shift or similarity")
    if len(p) < min_stars or len(q) < min_stars:
        raise AlignmentError(f"only {len(p)} and {len(q)} stars; {min_stars} are needed")
    P, Q = np.asarray(p)[:, :2], np.asarray(q)[:, :2]
    tree = cKDTree(Q)
    near = tree.query_ball_point(P, radius)
    D = np.array([Q[k] - P[i] for i, n in enumerate(near) for k in n]).reshape(-1, 2)
    if len(D) < min_stars:
        raise AlignmentError(f"only {len(D)} star pairs lie within {radius:g} px")
    votes = cKDTree(D).query_ball_point(D, tol, return_length=True)
    chance = len(D) * (tol / radius) ** 2
    best = int(votes.max())
    if best < max(min_stars, chance + 5 * np.sqrt(chance + 1)):
        raise AlignmentError(
            f"no clear match: {best} pairs agree, {chance:.1f} expected by chance, {min_stars} needed"
        )
    M = np.c_[np.eye(2), np.median(D[np.hypot(*(D - D[votes.argmax()]).T) < tol], 0)]
    reach = tol
    for _ in range(12):
        moved = P @ M[:, :2].T + M[:, 2]
        dist, k = tree.query(moved)
        good = dist < reach
        back = cKDTree(moved).query(Q)[1]
        good &= back[np.minimum(k, len(Q) - 1)] == np.arange(len(P))  # one to one
        if good.sum() < min_stars:
            raise AlignmentError(f"only {int(good.sum())} one-to-one matches; {min_stars} are needed")
        a, b = P[good], Q[k[good]]
        M = _fit(a, b, model)
        rest = b - (a @ M[:, :2].T + M[:, 2])
        e = np.hypot(*rest.T)
        reach = float(np.clip(3 * 1.48 * np.median(e), 0.15, tol))
    return dict(
        matrix=M,
        n=int(good.sum()),
        rms_px=float(np.sqrt((e**2).mean())),
        chance=round(float(chance), 2),
        turn_deg=float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
        scale=float(np.hypot(M[0, 0], M[1, 0])),
        residuals_px=rest,
    )


# --------------------------------------------------------------------------- backgrounds
def match_backgrounds(tiles, plane=False, block=16, min_blocks=12):
    """Offsets that make overlapping tiles agree, solved together from block medians.

    Medians keep stars from biasing the answer. Only additive terms are removed: a constant,
    or a tilted plane with plane=True. The mean over tiles stays as it was.
    Returns (coefficients (n, 3), overlap spread before, spread after, linked pairs)."""
    n = len(tiles)
    height, width = tiles[0].shape
    h, w = height // block, width // block
    levels = []
    for t in tiles:
        q = t[: h * block, : w * block].reshape(h, block, w, block).swapaxes(1, 2).reshape(h, w, -1)
        good = np.isfinite(q).mean(-1) > 0.6
        m = np.full((h, w), np.nan, "f4")
        m[good] = np.nanmedian(q[good], -1)
        levels.append(m)
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx.ravel() + 0.5) * block / width - 0.5  # block centres, in the units combine() uses
    v = (yy.ravel() + 0.5) * block / height - 0.5
    k = 3 if plane else 1
    rows, rhs, before, links = [], [], [], []
    for i, j in itertools.combinations(range(n), 2):
        d = (levels[i] - levels[j]).ravel()
        g = np.isfinite(d)
        if g.sum() < min_blocks:
            continue
        mid = np.median(d[g])
        g &= abs(d - mid) < 4 * 1.48 * np.nanmedian(abs(d[g] - mid)) + 1e-9
        terms = np.stack([np.ones(g.sum()), u[g], v[g]][:k], 1)
        r = np.zeros((g.sum(), n * k))
        r[:, i * k : i * k + k] = terms
        r[:, j * k : j * k + k] = -terms
        s = 1 / np.sqrt(g.sum())
        rows.append(r * s)
        rhs.append(-d[g] * s)
        before.append(d[g])
        links.append((i, j))
    out = np.zeros((n, 3))
    if not rows:
        return out, 0.0, 0.0, links
    hold = np.zeros((k, n * k))  # weak pull that keeps the mean of all tiles in place
    hold[np.arange(k).repeat(n), np.arange(n * k).reshape(n, k).T.ravel()] = 1e-3
    X = np.vstack(rows + [hold, np.eye(n * k) * 1e-5])
    y = np.concatenate(rhs + [np.zeros(k + n * k)])
    c = np.linalg.lstsq(X, y, rcond=None)[0].reshape(n, k)
    c -= c.mean(0)
    out[:, :k] = c
    after = [(r @ c.ravel() - q) * np.sqrt(len(q)) for r, q in zip(rows, rhs)]

    def rms(z):
        return float(np.sqrt(np.mean(np.concatenate(z) ** 2)))

    return out, rms(before), rms(after), links


def combine(tiles, coeff=None, feather=60, inset=3, clip=4.0):
    """Weighted mean with weights that fall smoothly to zero at every tile edge.

    Where three or more tiles overlap, outliers such as cosmic rays are dropped.
    Returns (image, weight, number of dropped pixels)."""
    height, width = tiles[0].shape
    yy, xx = np.mgrid[0:height, 0:width].astype("f4")
    values, weights = [], []
    for i, t in enumerate(tiles):
        ok = np.isfinite(t)
        solid = ndi.binary_closing(np.pad(ok, 25), iterations=10)[25:-25, 25:-25]
        depth = ndi.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
        e = np.clip((depth - inset) / feather, 0, 1)
        c = coeff[i] if coeff is not None else (0, 0, 0)
        plane = c[0] + c[1] * ((xx + 0.5) / width - 0.5) + c[2] * ((yy + 0.5) / height - 0.5)
        values.append(np.where(ok, t + plane, 0).astype("f4"))
        weights.append(np.where(ok, 0.5 - 0.5 * np.cos(np.pi * e) + 1e-5, 0).astype("f4"))
    V, Q = np.array(values), np.array(weights)
    dropped = 0
    if clip and len(tiles) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # uncovered sky has no median
            mid = np.nanmedian(np.where(Q > 0, V, np.nan), 0)
            r = abs(V - mid)
            s = 1.48 * np.nanmedian(np.where(Q > 0, r, np.nan), 0)
        s = ndi.uniform_filter(np.nan_to_num(s), 9) + 0.03 * abs(np.nan_to_num(mid)) + 1e-12
        bad = (Q > 0) & (r > clip * s) & ((Q > 0).sum(0) >= 3)
        dropped = int(bad.sum())
        Q = np.where(bad, 0, Q)
    w = Q.sum(0)
    out = np.where(w > 0, (V * Q).sum(0) / np.maximum(w, 1e-12), np.nan).astype("f4")
    return out, w, dropped


def repair_holes(image, max_px=400, sigma=2.5):
    """Fill only small enclosed gaps from their neighbours; returns (image, mask of filled pixels).

    Larger gaps and everything outside the picture stay NaN."""
    miss = ~np.isfinite(image)
    label, n = ndi.label(miss)
    out = image.copy()
    if not n:
        return out, np.zeros(image.shape, bool)
    size = np.bincount(label.ravel())
    take = size <= max_px
    take[0] = False
    take[np.unique(np.r_[label[0], label[-1], label[:, 0], label[:, -1]])] = False
    fill = take[label]
    todo = fill.copy()
    s = sigma
    while todo.any() and s < 64:
        v, cover = _smooth(image, ~miss, s)
        g = todo & (cover > 0.02)
        out[g] = v[g]
        todo &= ~g
        s *= 2
    out[todo] = np.nan
    return out, fill & ~todo


def seam_step(mosaic, tiles, band=8, gap=2):
    """How visible the tile borders are, in the image's own units.

    at_edges is the median jump across real borders; elsewhere is the same measure along the
    same outlines moved to random places. A clean mosaic scores no worse at its borders."""

    def jumps(ok):
        inside, outside = ndi.distance_transform_edt(ok), ndi.distance_transform_edt(~ok)
        good = np.isfinite(mosaic)
        i = (inside > gap) & (inside <= gap + band) & good
        o = (outside > gap) & (outside <= gap + band) & good
        cell = 48
        y, x = np.mgrid[0 : ok.shape[0], 0 : ok.shape[1]]
        key = (y // cell) * 10000 + x // cell
        keys = np.intersect1d(np.unique(key[i]), np.unique(key[o]))
        order = np.argsort(key.ravel(), kind="stable")
        ks = key.ravel()[order]
        a, b = np.searchsorted(ks, keys), np.searchsorted(ks, keys, "right")
        fi, fo, fm = i.ravel()[order], o.ravel()[order], mosaic.ravel()[order]
        found = []
        for p, q in zip(a, b):
            u, v = fm[p:q][fi[p:q]], fm[p:q][fo[p:q]]
            if len(u) > 60 and len(v) > 60:
                found.append(np.median(u) - np.median(v))
        return found

    edges, control = [], []
    for t in tiles:
        ok = np.isfinite(t)
        edges += jumps(ok)
        for s in ((37, 61), (-53, 29)):
            control += jumps(np.roll(ok, s, (0, 1)))

    def middle(v):
        return float(np.median(np.abs(v))) if v else 0.0

    return dict(at_edges=middle(edges), elsewhere=middle(control), places=len(edges))


# --------------------------------------------------------------------------- everything together
def _place(stars, ids, reference, model, radius, min_stars):
    """Tie every tile to the reference, or to the tiles already placed."""
    n = len(stars)
    same = np.c_[np.eye(2), [0, 0]]
    fits = [None] * n
    if reference is None:
        k = int(np.argmax([len(s) for s in stars]))
        fits[k] = dict(matrix=same, n=len(stars[k]), rms_px=0.0, chance=0.0, turn_deg=0.0, scale=1.0) | dict(
            role="sets the frame"
        )
        known = stars[k][:, :2]
    else:
        known = np.asarray(reference)[:, :2]
    while None in fits:
        tried, errors = {}, []
        for i in [i for i in range(n) if fits[i] is None]:
            try:
                tried[i] = match_stars(stars[i], known, radius, model=model, min_stars=min_stars)
            except AlignmentError as e:
                errors.append(f"{ids[i]}: {e}")
        if not tried:
            raise AlignmentError("cannot place " + "; ".join(errors))
        best = list(tried) if reference is not None else [max(tried, key=lambda i: tried[i]["n"])]
        for i in best:
            fits[i] = tried[i] | dict(role="matched")
            if reference is None:
                m = fits[i]["matrix"]
                q = stars[i][:, :2] @ m[:, :2].T + m[:, 2]
                known = np.vstack([known, q[cKDTree(known).query(q)[0] > 3]])
    return fits


def build_mosaic(
    tiles,
    grid,
    reference=None,
    model="shift",
    radius=25.0,
    star_sigma=1.5,
    min_stars=8,
    plane=False,
    feather=60,
    max_hole_px=400,
    backgrounds=True,
    step=16,
):
    """Align, match, join and repair; returns (mosaic, weight, log).

    reference is an array of star positions on the grid, for example a catalogue moved to the
    exposure date. Without one, the tile with most stars sets the frame and the others join
    through the tiles already placed. step is passed to reproject, and the largest position error
    it causes is in the log as wcs_sampling_error_px. The log is plain JSON-ready data."""
    if not tiles:
        raise ValueError("no tiles")
    ids = [t.obs_id for t in tiles]
    if len(set(ids)) != len(ids):
        raise ValueError("every tile needs its own obs_id")
    n = len(tiles)
    first = [reproject(t.data, t.wcs, grid, step=step)[0] for t in tiles]
    stars = [find_stars(a, star_sigma) if np.isfinite(a).any() else np.zeros((0, 3)) for a in first]
    fits = _place(stars, ids, reference, model, radius, min_stars)
    same = np.c_[np.eye(2), [0, 0]]
    done = [
        a if np.allclose(f["matrix"], same) else reproject(t.data, t.wcs, grid, f["matrix"], step=step)[0]
        for a, t, f in zip(first, tiles, fits)
    ]
    several = backgrounds and n > 1
    coeff, before, after, links = (
        match_backgrounds(done, plane) if several else (np.zeros((n, 3)), 0.0, 0.0, [])
    )
    joined = {i for link in links for i in link}
    mosaic, weight, dropped = combine(done, coeff, feather)
    mosaic, filled = repair_holes(mosaic, max_hole_px)
    rms = [f["rms_px"] for f in fits if f["role"] == "matched"]
    covered = np.isfinite(mosaic)

    def entry(t, f, c):
        digest = hashlib.sha256(np.ascontiguousarray(t.data).tobytes()).hexdigest()
        return dict(
            obs_id=t.obs_id,
            sha256=digest,
            stars_used=f["n"],
            rms_px=f["rms_px"],
            chance_matches=f["chance"],
            shift_px=[float(v) for v in f["matrix"][:, 2]],
            turn_deg=f["turn_deg"],
            scale=f["scale"],
            role=f["role"],
            background=[float(v) for v in c],
            **t.meta,
        )

    log = dict(
        obs_ids=ids,
        wcs_sampling_error_px=max(wcs_sampling_error(t.wcs, grid, step) for t in tiles),
        alignment_rms_px=float(np.sqrt(np.mean(np.square(rms)))) if rms else None,
        repaired_fraction=float(filled.sum() / max(covered.sum(), 1)),
        covered_fraction=float(covered.mean()),
        outliers_dropped=dropped,
        overlap_rms_before=before,
        overlap_rms_after=after,
        background_not_matched=[ids[i] for i in range(n) if several and i not in joined],
        seam=seam_step(mosaic, done) if n > 1 else None,
        sources=source_rows([t.meta for t in tiles if t.meta]),
        tiles=[entry(t, f, c) for t, f, c in zip(tiles, fits, coeff)],
        note="Alignment scatter is star to star after the fit. "
        "Repaired pixels are interpolated, not measured.",
    )
    return mosaic, weight, log


def mosaic_header(tiles, grid):
    """FITS header for a joined image: the grid's WCS, the cards the tiles share, and their history.

    TELESCOP, INSTRUME, FILTER, BUNIT, OBJECT and DATE-OBS are carried over. DATE-OBS is the
    earliest. A card on which the tiles disagree reads MULTIPLE, and every tile's own cards are
    listed under HISTORY. Tiles with different units raise ValueError."""
    header = grid.to_header()
    for key, value in merge_cards([t.cards for t in tiles]).items():
        header[key] = value
    header["NCOMBINE"] = (len(tiles), "number of tiles joined")
    header["COMMENT"] = "Display mosaic. Additive background offsets removed; not for photometry."
    for t in tiles:
        header["HISTORY"] = f"tile {t.obs_id}"
        if t.cards:
            header["HISTORY"] = "  " + ", ".join(f"{k}={v}" for k, v in t.cards.items())
    return header
