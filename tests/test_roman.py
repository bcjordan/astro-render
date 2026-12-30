"""Offline unit tests for native NASA Roman Space Telescope WFI ASDF and mosaic support."""

from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np
import pytest
from astropy import coordinates as coord
from astropy import units as u
from astropy.modeling import models

import astro_render as ar
from astro_render import roman as R

asdf = pytest.importorskip("asdf")
gwcs = pytest.importorskip("gwcs")
from gwcs import coordinate_frames as cf  # noqa: E402

ENCODERS = (
    subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if shutil.which("ffmpeg")
    else ""
)


def _make_gwcs(ra_deg: float, dec_deg: float, shape: tuple[int, int], scale_arcsec: float = 0.11, x_off: float = 0.0, y_off: float = 0.0):
    """Build a minimal real GWCS (detector -> ICRS TAN) for synthetic Roman ASDF fixtures."""
    h, w = shape
    cx = (w - 1) / 2.0 - x_off
    cy = (h - 1) / 2.0 - y_off
    scale_deg = scale_arcsec / 3600.0
    shift_x = models.Shift(-cx)
    shift_y = models.Shift(-cy)
    pix2tan = (shift_x & shift_y) | (models.Scale(-scale_deg) & models.Scale(scale_deg))
    tan = models.Pix2Sky_TAN()
    rot = models.RotateNative2Celestial(ra_deg, dec_deg, 180.0)
    transform = pix2tan | tan | rot
    det = cf.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    sky = cf.CelestialFrame(reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg))
    w_obj = gwcs.WCS([(det, transform), (sky, None)])
    w_obj.bounding_box = ((-0.5, w - 0.5), (-0.5, h - 0.5))
    return w_obj


def _synthetic_scene(shape: tuple[int, int], seed: int, x0: int = 0, y0: int = 0, offset: float = 0.0):
    """Generate a smooth star + nebula field on a sub-detector patch."""
    h, w = shape
    rng = np.random.default_rng(100)
    yy, xx = np.mgrid[y0 : y0 + h, x0 : x0 + w].astype("f4")
    # Shared extended spiral/nebula core + stars so different bands have distinct chromatic structure
    r2 = ((xx - 160.0) ** 2 + (yy - 160.0) ** 2) / (2.0 * (38.0 + 6.0 * seed) ** 2)
    img = 5.0 + offset + (60.0 + 18.0 * seed) * np.exp(-r2)
    # Add compact stars at reproducible sky positions
    for _ in range(40):
        sx = float(rng.uniform(20, 300))
        sy = float(rng.uniform(20, 300))
        flux = float(rng.uniform(80, 450)) * (0.7 + 0.25 * seed)
        img += flux * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.8**2))
    img += np.random.default_rng(seed + 10 * x0 + y0).normal(0, 0.35, (h, w)).astype("f4")
    return img.astype("f4")


def _write_roman_l2_asdf(
    path,
    data: np.ndarray,
    wcs_obj,
    *,
    filt: str = "F158",
    detector: str = "WFI01",
    program: int = 1047,
    date: str = "2026-10-15T04:12:00.000",
    dq: np.ndarray | None = None,
):
    tree = {
        "roman": {
            "data": np.asarray(data, dtype="f4"),
            "dq": np.zeros(data.shape, dtype=np.uint32) if dq is None else np.asarray(dq, dtype=np.uint32),
            "meta": {
                "telescope": "ROMAN",
                "filename": path.name,
                "bunit_data": "DN/s",
                "calibration_software_version": "1.2.0",
                "instrument": {
                    "name": "WFI",
                    "detector": detector,
                    "optical_element": filt,
                },
                "observation": {
                    "program": program,
                    "observation_id": f"0{program}01001001",
                },
                "exposure": {
                    "start_time": date,
                    "effective_exposure_time": 120.5,
                },
                "target": {
                    "proposer_name": "LMC_FIELD_01",
                },
                "ref_file": {
                    "crds": {"context": "roman_0104.pmap"},
                },
                "wcs": wcs_obj,
            },
        }
    }
    af = asdf.AsdfFile(tree)
    af.write_to(path)
    return path


def _write_roman_l3_asdf(
    path,
    data: np.ndarray,
    wcs_obj,
    *,
    filt: str = "F158",
    program: int = 1061,
    weight: np.ndarray | None = None,
):
    tree = {
        "roman": {
            "data": np.asarray(data, dtype="f4"),
            "weight": np.ones(data.shape, dtype="f4") if weight is None else np.asarray(weight, dtype="f4"),
            "meta": {
                "telescope": "ROMAN",
                "filename": path.name,
                "bunit_data": "MJy/sr",
                "calibration_software_version": "1.2.0",
                "instrument": {
                    "name": "WFI",
                    "optical_element": filt,
                },
                "observation": {
                    "program": program,
                    "exposure_grouping": "v01001001002001",
                },
                "coadd_info": {
                    "time_first": "2026-11-04T08:00:00.000",
                    "exposure_time": 640.0,
                },
                "wcsinfo": {
                    "skycell_name": "054m53x58y65",
                },
                "wcs": wcs_obj,
            },
        }
    }
    af = asdf.AsdfFile(tree)
    af.write_to(path)
    return path


def test_core_import_does_not_require_asdf_or_gwcs():
    code = "import sys, astro_render; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "asdf" not in loaded.split() and "gwcs" not in loaded.split()


def test_tile_from_asdf_masks_dq_and_extracts_provenance_and_wcs(tmp_path):
    shape = (180, 200)
    data = _synthetic_scene(shape, seed=1)
    dq = np.zeros(shape, dtype=np.uint32)
    dq[10:15, 10:15] = R.DQ_DO_NOT_USE
    dq[20:24, 20:24] = R.DQ_SATURATED
    dq[30:33, 30:33] = R.DQ_JUMP_DET
    dq[40:44, 40:44] = 1 << 10  # unrelated non-masked flag must survive

    w = _make_gwcs(82.5, -68.28, shape, scale_arcsec=0.11)
    p = _write_roman_l2_asdf(tmp_path / "r01047_wfi03_f158_cal.asdf", data, w, filt="F158", detector="WFI03", dq=dq)

    tile = ar.Tile.from_asdf(p)
    assert tile.data.shape == shape and tile.data.dtype == np.float32
    assert np.isnan(tile.data[10:15, 10:15]).all()
    assert np.isnan(tile.data[20:24, 20:24]).all()
    assert np.isnan(tile.data[30:33, 30:33]).all()
    assert np.isfinite(tile.data[40:44, 40:44]).all()

    assert tile.meta["telescope"] == "Nancy Grace Roman Space Telescope"
    assert tile.meta["instrument"] == "WFI"
    assert tile.meta["detector"] == "WFI03"
    assert tile.meta["filter"] == "F158"
    assert tile.meta["programme"] == "1047"
    assert tile.meta["date"] == "2026-10-15"
    assert tile.meta["target"] == "LMC_FIELD_01"
    assert tile.meta["reference_context"] == "roman_0104.pmap"
    assert abs(tile.meta["pixel_scale_arcsec"] - 0.11) < 0.002

    # Verify tangent-plane WCS matches original GWCS to sub-millipixel precision
    ra_g, dec_g = w(99.5, 89.5)
    ra_t, dec_t = tile.wcs.all_pix2world(99.5, 89.5, 0)
    assert np.hypot((ra_t - ra_g) * np.cos(np.radians(dec_g)), dec_t - dec_g) * 3600.0 < 0.001


def test_tile_from_asdf_cutout_and_l3_weight(tmp_path):
    shape = (240, 240)
    data = _synthetic_scene(shape, seed=2)
    weight = np.ones(shape, dtype="f4")
    weight[:15, :] = 0.0
    w = _make_gwcs(54.0, -53.4, shape, scale_arcsec=0.055)
    p = _write_roman_l3_asdf(tmp_path / "r01061_054m53x58y65_f146_coadd.asdf", data, w, filt="F146", weight=weight)

    full = ar.Tile.from_asdf(p)
    assert np.isnan(full.data[:15, :]).all() and np.isfinite(full.data[20:, :]).all()

    ra, dec = (float(v) for v in w(140.0, 110.0))
    sub = ar.Tile.from_asdf(p, cutout=(ra, dec, 3.3))  # ~60 px square at 0.055"/px
    assert 58 <= min(sub.data.shape) <= max(sub.data.shape) <= 68
    x, y = sub.wcs.all_world2pix(ra, dec, 0)
    assert np.isclose(sub.data[round(float(y)), round(float(x))], full.data[110, 140], atol=1e-5)


def test_select_roman_bands_orders_by_wavelength_and_skips_non_imaging():
    assert ar.select_roman_bands(["F213", "GRISM", "F062", "F129", "F158", "DARK", "F087"]) == (
        "F062",
        "F129",
        "F213",
    )
    assert ar.select_roman_bands(["F184", "F062"]) == ("F062", "F184")
    with pytest.raises(ValueError, match="at least two"):
        ar.select_roman_bands(["F158", "GRISM"])


def test_roman_mosaic_stitches_multi_detector_l2_and_grades_all_looks(tmp_path):
    # Simulate 2 adjacent/overlapping WFI detectors per filter across 4 filters (F062, F106, F158, F213)
    ra0, dec0 = 82.5, -68.28
    scale = 0.11
    paths = []
    for f_idx, filt in enumerate(("F213", "F106", "F062", "F158")):
        for det, x0, bg in (("WFI01", 0, 0.0), ("WFI02", 140, 4.5)):
            sub_shape = (240, 180)
            arr = _synthetic_scene(sub_shape, seed=f_idx + 1, x0=x0, y0=40, offset=bg)
            dq = np.zeros(sub_shape, dtype=np.uint32)
            dq[50:53, 50:53] = R.DQ_JUMP_DET
            # Offset detector relative to mosaic center (160, 160)
            cx_det = x0 + (sub_shape[1] - 1) / 2.0
            cy_det = 40 + (sub_shape[0] - 1) / 2.0
            w = _make_gwcs(ra0, dec0, sub_shape, scale_arcsec=scale, x_off=cx_det - 160.0, y_off=cy_det - 160.0)
            p = tmp_path / f"r01047_{det.lower()}_{filt.lower()}_cal.asdf"
            _write_roman_l2_asdf(p, arr, w, filt=filt, detector=det, dq=dq)
            paths.append(p)

    # Automatic wavelength selection picks (F062, F106, F213) from {F062, F106, F158, F213}
    for look in ("obsidian_prism", "natural", "cathedral_void", "molten_void"):
        res = ar.roman_mosaic(paths, size=240, scale=scale, center=(ra0, dec0), look=look, bits=8, feather=20)
        assert res.filters == ("F062", "F106", "F213")
        assert res.image.shape == (240, 240, 3) and res.image.dtype == np.uint8
        check = ar.measure_render(res.image)
        assert check.passed and check.neon_of_lit_pct == 0.0, (look, check.messages)
        assert res.provenance["sources"][0]["telescope"] == "Nancy Grace Roman Space Telescope"


def test_roman_mosaic_l3_writes_hdr_png_and_hdr_mp4(tmp_path):
    shape = (128, 128)
    w = _make_gwcs(54.0, -53.4, shape, scale_arcsec=0.055)
    paths = []
    for idx, filt in enumerate(("F062", "F146", "F213")):
        arr = _synthetic_scene(shape, seed=idx + 1, x0=96, y0=96)
        p = _write_roman_l3_asdf(tmp_path / f"r01061_{filt.lower()}_coadd.asdf", arr, w, filt=filt)
        paths.append(p)

    hdr_png = tmp_path / "roman_hdr.png"
    hdr_mp4 = tmp_path / "roman_hdr.mp4" if "libx265" in ENCODERS else None
    res = ar.roman_mosaic(
        paths,
        look="obsidian_prism",
        bits=8,
        hdr_png=hdr_png,
        hdr_mp4=hdr_mp4,
        fps=4,
    )
    assert res.filters == ("F062", "F146", "F213")
    assert hdr_png.exists() and b"cICP" in hdr_png.read_bytes()[:200]
    prov = ar.read_provenance(hdr_png)
    assert prov is not None and prov["recipe"] == "roman_mosaic"
    assert prov["sources"][0]["telescope"] == "Nancy Grace Roman Space Telescope"
    if hdr_mp4 is not None:
        info = ar.verify_hdr_stream(hdr_mp4, transfer="pq")
        assert info["codec"] in ("hevc", "av1") and info["frames"] == 4
