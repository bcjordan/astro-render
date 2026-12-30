"""Native NASA Nancy Grace Roman Space Telescope WFI ASDF and multi-detector mosaic support.

    import astro_render as ar

    tile = ar.Tile.from_asdf("r01047_..._f158_coadd.asdf")
    res = ar.roman_mosaic(paths, look="obsidian_prism", bits=8)

Requires the optional ``[roman]`` extra (``asdf``, ``asdf-astropy``, ``gwcs``, ``lz4``)
only when reading ``.asdf`` files, keeping base ``astro-render`` ultra-lightweight."""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._header import _FULL_NAMES, source_rows

__all__ = [
    "DQ_DO_NOT_USE",
    "DQ_JUMP_DET",
    "DQ_SATURATED",
    "ROMAN_DQ_MASK",
    "ROMAN_FILTERS",
    "ROMAN_WAVELENGTH_UM",
    "RomanMosaicResult",
    "read_roman_asdf",
    "roman_mosaic",
    "select_roman_bands",
]

#: Roman Wide Field Instrument imaging filters in ascending wavelength order.
ROMAN_FILTERS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")

#: Approximate pivot wavelengths (micrometers) for Roman WFI imaging filters.
ROMAN_WAVELENGTH_UM = {
    "F062": 0.62,
    "F087": 0.87,
    "F106": 1.06,
    "F129": 1.29,
    "F146": 1.46,
    "F158": 1.58,
    "F184": 1.84,
    "F213": 2.13,
}

#: Standard STScI Roman WFI data-quality bitmask flags masked to NaN by default.
DQ_DO_NOT_USE = 1 << 0
DQ_SATURATED = 1 << 1
DQ_JUMP_DET = 1 << 2
ROMAN_DQ_MASK = DQ_DO_NOT_USE | DQ_SATURATED | DQ_JUMP_DET


@dataclass
class RomanMosaicResult:
    """Output of :func:`roman_mosaic`: graded picture, stitched bands, sky grid, and AVM provenance."""

    image: np.ndarray
    bands: dict[str, np.ndarray]
    filters: tuple[str, ...]
    grid: object
    provenance: dict
    logs: dict = field(default_factory=dict)
    linear: np.ndarray | None = None


def _get_nested(mapping, *path, default=None):
    cur = mapping
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def _normalize_filter(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip().upper()
    if not s or s in ("NONE", "N/A", "UNKNOWN", "CLEAR"):
        return None
    return s


def _fit_tan_wcs_from_gwcs(gwcs_obj, shape: tuple[int, int], *, x0: int = 0, y0: int = 0):
    """Fit a tangent-plane astropy WCS (with optional SIP when distortion > 0.15 px) to a GWCS."""
    from astropy.wcs import WCS

    h, w = int(shape[0]), int(shape[1])
    xs = np.linspace(x0, x0 + max(w - 1, 1), 9, dtype="f8")
    ys = np.linspace(y0, y0 + max(h - 1, 1), 9, dtype="f8")
    gx, gy = np.meshgrid(xs, ys)
    ra, dec = gwcs_obj(gx, gy)
    ra = np.asarray(ra, dtype="f8")
    dec = np.asarray(dec, dtype="f8")

    # Center in full-frame pixels and local cutout pixels
    cx_full = x0 + (w - 1) / 2.0
    cy_full = y0 + (h - 1) / 2.0
    ra_c, dec_c = (float(v) for v in gwcs_obj(cx_full, cy_full))

    # Gnomonic (TAN) standard coordinates (xi, eta) in degrees around (ra_c, dec_c)
    a0, d0 = np.radians(ra_c), np.radians(dec_c)
    a, d = np.radians(ra), np.radians(dec)
    da = a - a0
    cos_d, sin_d = np.cos(d), np.sin(d)
    cos_d0, sin_d0 = np.cos(d0), np.sin(d0)
    denom = sin_d0 * sin_d + cos_d0 * cos_d * np.cos(da)
    xi = np.degrees(cos_d * np.sin(da) / denom)
    eta = np.degrees((cos_d0 * sin_d - sin_d0 * cos_d * np.cos(da)) / denom)

    dx = (gx - cx_full).ravel()
    dy = (gy - cy_full).ravel()
    ok = np.isfinite(xi.ravel()) & np.isfinite(eta.ravel())
    A = np.column_stack([dx[ok], dy[ok], np.ones(ok.sum(), dtype="f8")])
    c_xi = np.linalg.lstsq(A, xi.ravel()[ok], rcond=None)[0]
    c_eta = np.linalg.lstsq(A, eta.ravel()[ok], rcond=None)[0]
    cd = np.array([[c_xi[0], c_xi[1]], [c_eta[0], c_eta[1]]], dtype="f8")

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.radesys = "ICRS"
    wcs.wcs.crval = [ra_c, dec_c]
    wcs.wcs.crpix = [(w - 1) / 2.0 + 1.0, (h - 1) / 2.0 + 1.0]
    wcs.wcs.cd = cd
    wcs.array_shape = (h, w)

    # Check whether the linear TAN fit has significant optical distortion (e.g. full L2 WFI chip)
    px_est, py_est = wcs.all_world2pix(ra.ravel()[ok], dec.ravel()[ok], 0, quiet=True)
    max_err_px = float(np.nanmax(np.hypot(px_est - (gx.ravel()[ok] - x0), py_est - (gy.ravel()[ok] - y0))))
    if max_err_px > 0.15 and x0 == 0 and y0 == 0 and hasattr(gwcs_obj, "to_fits_sip"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hdr = gwcs_obj.to_fits_sip(
                    bounding_box=((0, max(w - 1, 1)), (0, max(h - 1, 1))),
                    max_pix_error=0.05,
                    degree=4,
                    crpix=(w / 2.0 + 0.5, h / 2.0 + 0.5),
                )
                sip_wcs = WCS(hdr)
                sip_wcs.array_shape = (h, w)
                px_s, py_s = sip_wcs.all_world2pix(ra.ravel()[ok], dec.ravel()[ok], 0, quiet=True)
                sip_err = float(np.nanmax(np.hypot(px_s - gx.ravel()[ok], py_s - gy.ravel()[ok])))
                if np.isfinite(sip_err) and sip_err < max_err_px:
                    wcs = sip_wcs
        except Exception:
            pass

    scale_arcsec = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
    return wcs, scale_arcsec


def _wcs_from_wcsinfo(wcsinfo: dict, shape: tuple[int, int]):
    """Build a tangent-plane astropy WCS from Roman ``meta.wcsinfo`` when GWCS is unavailable."""
    from astropy.wcs import WCS

    h, w = int(shape[0]), int(shape[1])
    ra_ref = wcsinfo.get("ra_ref", wcsinfo.get("ra"))
    dec_ref = wcsinfo.get("dec_ref", wcsinfo.get("dec"))
    if ra_ref is None or dec_ref is None:
        raise ValueError("Roman ASDF file has neither a callable GWCS nor wcsinfo ra_ref/dec_ref")
    x_ref = float(wcsinfo.get("x_ref", (w - 1) / 2.0))
    y_ref = float(wcsinfo.get("y_ref", (h - 1) / 2.0))
    scale_deg = float(wcsinfo.get("pixel_scale_ref", wcsinfo.get("pixel_scale", 0.11 / 3600.0)))
    rot = wcsinfo.get("rotation_matrix")
    if rot is not None:
        cd = np.asarray(rot, dtype="f8") * scale_deg
    else:
        pa = np.radians(float(wcsinfo.get("orientation", 0.0)))
        cd = scale_deg * np.array([[-np.cos(pa), np.sin(pa)], [np.sin(pa), np.cos(pa)]], dtype="f8")

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.radesys = "ICRS"
    wcs.wcs.crval = [float(ra_ref), float(dec_ref)]
    wcs.wcs.crpix = [x_ref + 1.0, y_ref + 1.0]
    wcs.wcs.cd = cd
    wcs.array_shape = (h, w)
    scale_arcsec = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
    return wcs, scale_arcsec


def _roman_provenance(meta: dict, path, scale_arcsec: float | None) -> tuple[dict, dict]:
    """Extract AVM-ready provenance dict and FITS-compatible core cards from Roman ``meta``."""
    raw_tel = str(meta.get("telescope") or "ROMAN").strip()
    telescope = _FULL_NAMES.get(raw_tel.upper(), raw_tel)
    instrument = str(_get_nested(meta, "instrument", "name", default="WFI")).strip()
    detector = _get_nested(meta, "instrument", "detector")
    filt = _normalize_filter(_get_nested(meta, "instrument", "optical_element") or meta.get("filter"))

    prog_raw = _get_nested(meta, "observation", "program") or _get_nested(meta, "program", "id")
    programme = str(prog_raw).strip().lstrip("0") if prog_raw is not None else None
    if programme == "":
        programme = "0"

    target = (
        _get_nested(meta, "target", "proposer_name")
        or _get_nested(meta, "target", "catalog_name")
        or _get_nested(meta, "wcsinfo", "skycell_name")
        or _get_nested(meta, "program", "title")
    )
    if target is not None:
        target = str(target).strip() or None

    observation = (
        _get_nested(meta, "observation", "observation_id")
        or _get_nested(meta, "observation", "exposure_grouping")
        or _get_nested(meta, "observation", "visit_id")
    )
    if observation is not None:
        observation = str(observation).strip() or None

    raw_date = (
        _get_nested(meta, "exposure", "start_time")
        or _get_nested(meta, "coadd_info", "time_first")
        or _get_nested(meta, "coadd_info", "time_mean")
        or meta.get("file_date")
    )
    date = str(raw_date).strip()[:10] if raw_date is not None else None
    if date and len(date) < 10:
        date = None

    exp = (
        _get_nested(meta, "exposure", "effective_exposure_time")
        or _get_nested(meta, "exposure", "exposure_time")
        or _get_nested(meta, "coadd_info", "exposure_time")
    )
    exposure_s = float(exp) if isinstance(exp, (int, float, np.number)) else None

    unit = meta.get("bunit_data") or meta.get("bunit")
    if unit is not None:
        unit = str(unit).strip() or None

    filename = meta.get("filename")
    if not filename and isinstance(path, (str, Path)):
        filename = str(path).rsplit("/", 1)[-1]

    cal_ver = meta.get("calibration_software_version")
    crds_ctx = _get_nested(meta, "ref_file", "crds", "context")

    prov = dict(
        telescope=telescope,
        instrument=instrument,
        detector=str(detector).strip() if detector else None,
        filter=filt,
        programme=programme,
        target=target,
        observation=observation,
        date=date,
        exposure_s=exposure_s,
        unit=unit,
        file=str(filename) if filename else None,
        calibration=str(cal_ver).strip() if cal_ver else None,
        reference_context=str(crds_ctx).strip() if crds_ctx else None,
        pixel_scale_arcsec=round(scale_arcsec, 5) if scale_arcsec is not None else None,
    )
    prov = {k: v for k, v in prov.items() if v is not None}

    cards = {
        "TELESCOP": raw_tel,
        "INSTRUME": instrument,
        "FILTER": filt,
        "BUNIT": unit,
        "DATE-OBS": date,
        "OBJECT": target,
    }
    cards = {k: v for k, v in cards.items() if v is not None}
    return prov, cards


def read_roman_asdf(path, cutout=None, *, dq_mask: int | None = ROMAN_DQ_MASK, weight="auto"):
    """Read a Roman WFI L2 or L3 ``.asdf`` file into ``(data, wcs, obs_id, meta, cards)``.

    Masks ``roman.dq`` bits matching ``dq_mask`` (default ``DO_NOT_USE | SATURATED | JUMP_DET``)
    and zero-weight pixels in ``roman.weight`` (when ``weight="auto"``) to ``NaN``.
    """
    try:
        import asdf
    except ImportError as exc:
        raise ImportError(
            "Reading Roman .asdf files requires the optional roman extra: pip install astro-render[roman]"
        ) from exc

    from .mosaic import _cutout

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with asdf.open(path, ignore_unrecognized_tag=True, memmap=False) as af:
            root = af["roman"] if "roman" in af else af
            if "data" not in root:
                raise ValueError(f"{path}: no 'data' array found in ASDF tree")
            raw_data = root["data"]
            shape = tuple(raw_data.shape)
            if len(shape) != 2:
                raise ValueError(f"{path}: expected a 2-D science array, got shape {shape}")
            meta_tree = root.get("meta") or {}
            gwcs_obj = meta_tree.get("wcs")
            wcsinfo = meta_tree.get("wcsinfo") or {}

            if callable(gwcs_obj):
                full_wcs, scale_arcsec = _fit_tan_wcs_from_gwcs(gwcs_obj, shape)
            else:
                full_wcs, scale_arcsec = _wcs_from_wcsinfo(wcsinfo, shape)

            box = (slice(None), slice(None))
            if cutout is not None:
                box = _cutout(full_wcs, shape, *cutout)
                y0, y1 = box[0].start or 0, box[0].stop or shape[0]
                x0, x1 = box[1].start or 0, box[1].stop or shape[1]
                if callable(gwcs_obj):
                    wcs, scale_arcsec = _fit_tan_wcs_from_gwcs(gwcs_obj, (y1 - y0, x1 - x0), x0=x0, y0=y0)
                else:
                    wcs = full_wcs[box]
                    wcs.array_shape = (y1 - y0, x1 - x0)
            else:
                wcs = full_wcs

            data = np.asarray(raw_data[box], dtype="f4").copy()

            if dq_mask and "dq" in root and root["dq"] is not None:
                dq = np.asarray(root["dq"][box], dtype=np.uint32)
                data[(dq & np.uint32(dq_mask)) != 0] = np.nan

            if isinstance(weight, str):
                if weight == "auto" and "weight" in root and root["weight"] is not None:
                    wmap = np.asarray(root["weight"][box], dtype="f4")
                    data[~(wmap > 0)] = np.nan
                elif weight != "auto":
                    if weight not in root or root[weight] is None:
                        raise ValueError(f"{path}: no weight array {weight!r} in ASDF tree")
                    wmap = np.asarray(root[weight][box], dtype="f4")
                    data[~(wmap > 0)] = np.nan
            elif weight is not None:
                wmap = np.asarray(weight)[box]
                data[~(wmap > 0)] = np.nan

            prov, cards = _roman_provenance(meta_tree, path, scale_arcsec)

    stem = (
        str(path).rsplit("/", 1)[-1].split(".asdf")[0]
        if isinstance(path, (str, Path))
        else str(prov.get("file") or "roman").split(".asdf")[0]
    )
    parts = [stem]
    det = prov.get("detector")
    filt = prov.get("filter")
    if det and det.lower() not in stem.lower():
        parts.append(det)
    if filt and filt.lower() not in stem.lower():
        parts.append(filt)
    obs_id = " ".join(parts)
    return data, wcs, obs_id, prov, cards


def select_roman_bands(filters) -> tuple[str, ...]:
    """Select two or three wavelength-ordered Roman WFI imaging filters for chromatic grading.

    Ignores non-imaging elements (e.g. ``GRISM``, ``PRISM``, ``DARK``). When four or more
    imaging filters are present, chooses the shortest, the filter closest to the geometric
    wavelength midpoint, and the longest to maximize chromatic separation."""
    unique = []
    for f in filters:
        nf = _normalize_filter(f)
        if nf in ROMAN_WAVELENGTH_UM and nf not in unique:
            unique.append(nf)
    ordered = sorted(unique, key=lambda f: ROMAN_WAVELENGTH_UM[f])
    if len(ordered) < 2:
        raise ValueError(
            f"need at least two Roman WFI imaging filters from {ROMAN_FILTERS}; found {ordered}"
        )
    if len(ordered) <= 3:
        return tuple(ordered)
    lo, hi = ordered[0], ordered[-1]
    target_mid = float(np.sqrt(ROMAN_WAVELENGTH_UM[lo] * ROMAN_WAVELENGTH_UM[hi]))
    mid = min(ordered[1:-1], key=lambda f: abs(ROMAN_WAVELENGTH_UM[f] - target_mid))
    return (lo, mid, hi)


def _same_grid(a_wcs, a_shape, b_wcs, b_shape) -> bool:
    if a_shape != b_shape:
        return False
    if getattr(a_wcs, "sip", None) is not None or getattr(b_wcs, "sip", None) is not None:
        return False
    return bool(a_wcs.wcs.compare(b_wcs.wcs, tolerance=1e-7))


def _auto_grid(tiles, *, center=None, size=None, scale=None):
    """Derive a clean north-up tangent-plane grid covering all input tiles."""
    from .mosaic import tan_grid

    if center is None and size is None and scale is None:
        first = tiles[0]
        if all(_same_grid(t.wcs, t.data.shape, first.wcs, first.data.shape) for t in tiles[1:]):
            g = first.wcs
            g.array_shape = first.data.shape
            return g

    ras, decs, scales = [], [], []
    for t in tiles:
        h, w = t.data.shape
        cx = np.array([0, w - 1, 0, w - 1, (w - 1) / 2.0], dtype="f8")
        cy = np.array([0, 0, h - 1, h - 1, (h - 1) / 2.0], dtype="f8")
        r, d = t.wcs.all_pix2world(cx, cy, 0)
        ras.append(np.asarray(r, dtype="f8"))
        decs.append(np.asarray(d, dtype="f8"))
        ps = t.meta.get("pixel_scale_arcsec")
        if ps is None:
            m = t.wcs.celestial.pixel_scale_matrix
            ps = float(np.sqrt(abs(np.linalg.det(m))) * 3600.0)
        scales.append(float(ps))

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    # Circular mean for RA to stay safe across 0/360 deg
    ra_rad = np.radians(ra_all)
    ra_mean = float(np.degrees(np.arctan2(np.mean(np.sin(ra_rad)), np.mean(np.cos(ra_rad)))) % 360.0)
    dec_mean = float(np.mean(dec_all))
    ra_c, dec_c = (float(center[0]), float(center[1])) if center is not None else (ra_mean, dec_mean)
    px_scale = float(scale) if scale is not None else float(np.median(scales))

    if size is None:
        dra = ((ra_all - ra_c + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec_c))
        ddec = dec_all - dec_c
        span_deg = 2.0 * max(float(np.max(np.abs(dra))), float(np.max(np.abs(ddec))))
        n_px = max(64, int(np.ceil(span_deg * 3600.0 / px_scale)))
        n_px += n_px % 2
    else:
        n_px = int(size)
    return tan_grid(ra_c, dec_c, n_px, px_scale)


def _stitch_band(
    tiles,
    grid,
    *,
    align: bool,
    backgrounds: bool,
    plane: bool,
    feather: int,
    max_hole_px: int,
    step: int,
    use_cuda: bool,
):
    """Stitch all tiles of one Roman filter onto ``grid`` (CUDA/CPU reproject + background match)."""
    from .mosaic import build_mosaic, combine, match_backgrounds, repair_holes, reproject

    if len(tiles) == 1 and _same_grid(tiles[0].wcs, tiles[0].data.shape, grid, grid.array_shape):
        img = tiles[0].data.astype("f4", copy=False)
        img, filled = repair_holes(img, max_hole_px)
        return img, dict(
            obs_ids=[tiles[0].obs_id],
            mode="native_grid",
            covered_fraction=float(np.isfinite(img).mean()),
            repaired_fraction=float(filled.sum() / max(int(np.isfinite(img).sum()), 1)),
            sources=source_rows([tiles[0].meta]) if tiles[0].meta else [],
        )

    if align and len(tiles) > 1:
        work_tiles = tiles
        if use_cuda:
            import cupy as cp

            from .mosaic import Tile

            work_tiles = [Tile(cp.asarray(t.data), t.wcs, t.obs_id, t.meta, t.cards) for t in tiles]
        img, _, log = build_mosaic(
            work_tiles,
            grid,
            plane=plane,
            feather=feather,
            max_hole_px=max_hole_px,
            backgrounds=backgrounds,
            step=step,
        )
        return (img.get() if hasattr(img, "get") else img), log

    # Astrometric WCS mosaic (handles multi-detector 18-chip WFI exposures with chip gaps)
    if use_cuda:
        import cupy as cp

        projected = [reproject(cp.asarray(t.data), t.wcs, grid, step=step)[0].get() for t in tiles]
    else:
        projected = [reproject(t.data, t.wcs, grid, step=step)[0] for t in tiles]

    if len(projected) == 1:
        img, filled = repair_holes(projected[0], max_hole_px)
        return img, dict(
            obs_ids=[tiles[0].obs_id],
            mode="reproject",
            covered_fraction=float(np.isfinite(img).mean()),
            repaired_fraction=float(filled.sum() / max(int(np.isfinite(img).sum()), 1)),
            sources=source_rows([tiles[0].meta]) if tiles[0].meta else [],
        )

    coeff, before, after, links = (
        match_backgrounds(projected, plane=plane)
        if backgrounds
        else (np.zeros((len(projected), 3)), 0.0, 0.0, [])
    )
    mosaic, _, dropped = combine(projected, coeff, feather=feather)
    mosaic, filled = repair_holes(mosaic, max_hole_px)
    return mosaic, dict(
        obs_ids=[t.obs_id for t in tiles],
        mode="wcs_mosaic",
        n_tiles=len(tiles),
        covered_fraction=float(np.isfinite(mosaic).mean()),
        repaired_fraction=float(filled.sum() / max(int(np.isfinite(mosaic).sum()), 1)),
        outliers_dropped=dropped,
        overlap_rms_before=before,
        overlap_rms_after=after,
        background_links=len(links),
        sources=source_rows([t.meta for t in tiles if t.meta]),
    )


def roman_mosaic(
    inputs,
    *,
    grid=None,
    filters=None,
    center=None,
    size=None,
    scale=None,
    cutout=None,
    dq_mask: int | None = ROMAN_DQ_MASK,
    align: bool = False,
    backgrounds: bool = True,
    plane: bool = False,
    feather: int = 60,
    max_hole_px: int = 400,
    step: int = 16,
    look: str | None = "obsidian_prism",
    detail: float = 0.0,
    black: float | None = None,
    bits: int | None = 8,
    linear: bool = False,
    hdr_png=None,
    hdr_mp4=None,
    fps: int = 24,
    transfer: str = "pq",
    use_cuda: bool = False,
) -> RomanMosaicResult:
    """Stitch Roman WFI L2 ``.asdf`` exposures or L3 skycell ``coadd.asdf`` tiles and auto-grade them.

    Groups tiles by WFI imaging filter, orders them from shortest to longest wavelength
    (``F062``..``F213``), stitches each band onto a common tangent-plane grid using
    existing CPU/CUDA resampling and background matching, and grades them via
    :func:`astro_render.auto_grade`. Optionally writes a 16-bit HDR PNG (``hdr_png``)
    and/or a 10-bit HDR MP4 (``hdr_mp4``) with full AVM provenance."""
    from .auto import auto_grade
    from .hdr import write_hdr_mp4, write_hdr_png
    from .mosaic import Tile

    raw_inputs = list(inputs)
    if not raw_inputs:
        raise ValueError("no input tiles or paths given")

    tiles: list[Tile] = []
    seen_ids: dict[str, int] = defaultdict(int)
    for item in raw_inputs:
        if isinstance(item, Tile):
            t = item
        else:
            p = str(item)
            if p.lower().endswith((".fits", ".fits.gz", ".fit", ".fts")):
                t = Tile.from_fits(item, cutout=cutout)
            else:
                t = Tile.from_asdf(item, cutout=cutout, dq_mask=dq_mask)
        base_id = t.obs_id
        seen_ids[base_id] += 1
        if seen_ids[base_id] > 1:
            t = Tile(t.data, t.wcs, f"{base_id}#{seen_ids[base_id]}", t.meta, t.cards)
        tiles.append(t)

    by_filter: dict[str, list[Tile]] = defaultdict(list)
    for t in tiles:
        filt = _normalize_filter(t.meta.get("filter"))
        if filt is not None:
            by_filter[filt].append(t)

    if filters is not None:
        chosen = tuple(_normalize_filter(f) for f in filters)
        missing = [f for f in chosen if f not in by_filter]
        if missing:
            raise ValueError(f"requested Roman filters not present in inputs: {missing}")
    else:
        chosen = select_roman_bands(by_filter.keys())

    selected_tiles = [t for f in chosen for t in by_filter[f]]
    target_grid = grid if grid is not None else _auto_grid(selected_tiles, center=center, size=size, scale=scale)

    bands: dict[str, np.ndarray] = {}
    logs: dict[str, dict] = {}
    for filt in chosen:
        mosaic_img, log = _stitch_band(
            by_filter[filt],
            target_grid,
            align=align,
            backgrounds=backgrounds,
            plane=plane,
            feather=feather,
            max_hole_px=max_hole_px,
            step=step,
            use_cuda=use_cuda,
        )
        bands[filt] = mosaic_img
        logs[filt] = log

    ordered_planes = [bands[f] for f in chosen]
    need_linear = bool(linear or hdr_png is not None or hdr_mp4 is not None)
    hdr_light = (
        auto_grade(ordered_planes, look=look, detail=detail, black=black, linear=True) if need_linear else None
    )
    image = (
        hdr_light
        if linear
        else auto_grade(ordered_planes, look=look, detail=detail, black=black, bits=bits)
    )

    inks = ("accent", "core", "gas") if len(chosen) == 3 else ("accent", "gas")
    layers = []
    for ink, filt in zip(inks, chosen):
        rep = by_filter[filt][0].meta
        layers.append(dict(ink=ink, **rep))
    prov = dict(
        kind="measured",
        recipe="roman_mosaic",
        settings=dict(look=look or "auto", detail=detail, black=black, filters=list(chosen)),
        layers=layers,
        sources=source_rows([t.meta for t in selected_tiles if t.meta]),
        note="Colours are assigned from NASA Roman WFI infrared/optical bands. Display image, not for photometry.",
    )

    if hdr_png is not None:
        write_hdr_png(hdr_png, hdr_light, transfer=transfer, origin="lower", provenance=prov, wcs=target_grid)

    if hdr_mp4 is not None:
        h, w = hdr_light.shape[:2]
        frame = hdr_light[::-1][: h - h % 2, : w - w % 2]
        write_hdr_mp4(hdr_mp4, [frame] * max(1, int(fps)), fps=fps, transfer=transfer)

    return RomanMosaicResult(
        image=image,
        bands=bands,
        filters=chosen,
        grid=target_grid,
        provenance=prov,
        logs=logs,
        linear=hdr_light,
    )
