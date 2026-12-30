import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS, Sip
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from astro_render import mosaic as M


def sky(n=60, size=900, seed=3):
    g = np.random.default_rng(seed)
    return np.c_[g.uniform(20, size - 20, (n, 2)), g.uniform(60, 900, n)]


def shoot(stars, x0, y0, n, wcs_error=(0, 0), level=0.0, seed=0, gaps=0, scale=0.1):
    """A tile cut from a star field at pixel (x0, y0), with a header that is wrong by wcs_error."""
    Y, X = np.mgrid[:n, :n]
    a = np.full((n, n), level, "f4") + np.random.default_rng(seed).normal(0, 1, (n, n)).astype("f4")
    for x, y, flux in stars:
        a += (flux * np.exp(-((X - x + x0) ** 2 + (Y - y + y0) ** 2) / (2 * 1.6**2))).astype("f4")
    for i in range(gaps):
        y, x = np.random.default_rng(seed + i).integers(60, n - 60, 2)
        a[y : y + 5, x : x + 5] = np.nan
    w = WCS(M.tan_grid(83.6, 22.0, 900, scale).to_header())
    w.wcs.crpix = [450.5 - x0 + wcs_error[0], 450.5 - y0 + wcs_error[1]]
    return a, w


def test_star_positions_to_a_twentieth_of_a_pixel():
    s = sky()
    found = M.find_stars(shoot(s, 0, 0, 900)[0])
    d, _ = cKDTree(s[:, :2]).query(found[:, :2])
    assert len(found) > 35 and np.median(d) < 0.05


def test_similarity_recovers_turn_and_scale():
    p, t = sky(80)[:, :2], np.radians(0.4)
    A = 1.001 * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    centre = np.array([450, 450])
    q = p @ A.T + [3.3, -4.7] - A @ centre + centre
    f = M.match_stars(p, q, tol=4, model="similarity")
    assert abs(f["turn_deg"] - 0.4) < 0.002 and abs(f["scale"] - 1.001) < 1e-5
    assert f["rms_px"] < 1e-3 and len(f["residuals_px"]) == f["n"]


def test_unrelated_star_fields_are_refused():
    for s in range(12):
        with pytest.raises(M.AlignmentError):
            M.match_stars(sky(80, seed=100 + s), sky(80, seed=200 + s))


def test_mosaic_undoes_known_header_and_background_errors():
    s = sky(170)
    truth = [  # x0, y0, background, header error
        (0, 0, 0.0, (0, 0)),
        (330, 20, 14.0, (3.4, -2.6)),
        (40, 340, -9.0, (-5.2, 1.7)),
        (335, 335, 22.0, (1.1, 6.3)),
    ]
    tiles = [
        M.Tile(*shoot(s, x, y, 560, e, b, i, 3), f"tile{i}", dict(filter="F1"))
        for i, (x, y, b, e) in enumerate(truth)
    ]
    grid = M.tan_grid(83.6, 22.0, 900, 0.1)
    _, _, log = M.build_mosaic(tiles, grid, feather=40)
    entries = log["tiles"]
    k = next(i for i, t in enumerate(entries) if t["role"] == "sets the frame")
    origin = np.array(truth[k][3])
    for t, (_, _, _, error) in zip(entries, truth):
        assert np.hypot(*(np.array(t["shift_px"]) - error + origin)) < 0.06, t
    got = np.array([t["background"][0] for t in entries])
    want = -np.array([t[2] for t in truth])
    assert abs((got - got.mean()) - (want - want.mean())).max() < 0.25
    assert log["alignment_rms_px"] < 0.12
    assert log["overlap_rms_after"] < 0.1 * log["overlap_rms_before"]
    assert 0 <= log["repaired_fraction"] < 0.001
    assert log["seam"]["at_edges"] < 3 * log["seam"]["elsewhere"] + 0.1
    assert json.dumps(log)
    first = [M.reproject(t.data, t.wcs, grid)[0] for t in tiles]
    raw = M.combine(first, None, feather=1)[0]
    assert M.seam_step(raw, first)["at_edges"] > 5 * log["seam"]["at_edges"]


def test_tilted_backgrounds():
    # 300 is not a multiple of the block size, which once scaled the slope by 288 / 300
    yy, xx = np.mgrid[:300, :300] / 300 - 0.5
    a, b = np.full((300, 300), 5.0, "f4"), (5 + 3 * xx - 2 * yy).astype("f4")
    a[:, 200:], b[:, :60] = np.nan, np.nan
    c, before, after, links = M.match_backgrounds([a, b], plane=True)
    assert links == [(0, 1)] and after < 0.02 * before
    assert np.allclose(c[1] - c[0], [0, -3, 2], atol=0.05)


def test_only_small_holes_are_filled():
    a = np.full((300, 300), 5, "f4")
    a[50:56, 50:56] = a[100:160, 100:160] = a[:20] = np.nan
    b, filled = M.repair_holes(a)
    assert filled.sum() == 36 and np.allclose(b[50:56, 50:56], 5, atol=1e-3)
    assert np.isnan(b[130, 130]) and np.isnan(b[5, 5])


def test_blank_sky_is_refused():
    tiles = [M.Tile(*shoot([], 0, 0, 400, seed=i), f"t{i}") for i in range(2)]
    with pytest.raises(M.AlignmentError):
        M.build_mosaic(tiles, M.tan_grid(83.6, 22.0, 900, 0.1))


# --------------------------------------------------------------------------- headers
def webb_file(path, data, wcs):
    primary = fits.PrimaryHDU()
    cards = dict(
        TELESCOP="JWST", INSTRUME="NIRCAM", FILTER="F150W2", PUPIL="F162M", PROGRAM="01947",
        EFFEXPTM=1200.5, CRDS_CTX="jwst_1234.pmap", FILENAME="x_i2d.fits",
    )  # fmt: skip
    primary.header.update(cards | {"DATE-OBS": "2022-11-05"})
    image = fits.ImageHDU(data, wcs.to_header(), name="SCI")
    image.header["BUNIT"] = "MJy/sr"
    fits.HDUList([primary, image]).writeto(path)


def test_tile_from_fits_reads_provenance(tmp_path):
    a, w = shoot(sky(5), 0, 0, 200)
    a[:10] = np.nan
    a[20, 20] = 0
    webb_file(tmp_path / "x_i2d.fits", a, w)
    t = M.Tile.from_fits(tmp_path / "x_i2d.fits")
    assert np.isnan(t.data[:10]).all() and t.data[20, 20] == 0 and t.obs_id == "x_i2d F150W2+F162M"
    want = dict(
        telescope="James Webb Space Telescope", instrument="NIRCAM", filter="F150W2+F162M",
        programme="1947", date="2022-11-05", exposure_s=1200.5, unit="MJy/sr",
        reference_context="jwst_1234.pmap",
    )  # fmt: skip
    assert {k: t.meta.get(k) for k in want} == want


def test_missing_cards_are_left_out_not_guessed():
    assert M.provenance(fits.Header()) == {}
    h = fits.Header(dict(TELESCOP="HST", FILTER1="CLEAR1S", FILTER2="F435W"))
    assert M.provenance(h) == dict(telescope="Hubble Space Telescope", filter="F435W")


def test_source_rows_group_by_programme():
    base = dict(telescope="T", programme="1", instrument="I")
    rows = M.source_rows(
        [
            base | dict(filter="B", date="2020-01-02"),
            base | dict(filter="A", date="2019-01-01"),
            base | dict(programme="2", filter="A", date="2021-05-05"),
        ]
    )
    assert rows[0] == base | dict(filters="A, B", dates="2019-01-01 to 2020-01-02")
    assert len(rows) == 2 and rows[1]["dates"] == "2021-05-05"


def test_zero_counts_are_kept_and_blanks_are_found(tmp_path):
    a = np.arange(400, dtype="f4").reshape(20, 20) - 5
    a[3, 3] = 0
    weight = np.ones((20, 20), "f4")
    weight[:4, :2] = 0
    images = [fits.PrimaryHDU(), fits.ImageHDU(a, name="SCI"), fits.ImageHDU(weight, name="WHT")]
    fits.HDUList(images).writeto(tmp_path / "w.fits")
    path = tmp_path / "w.fits"
    t = M.Tile.from_fits(path).data
    assert np.isnan(t[:4, :2]).all() and np.isfinite(t).sum() == 392 and t[3, 3] == 0
    assert np.isfinite(M.Tile.from_fits(path, weight=None).data).all()
    assert np.isnan(M.Tile.from_fits(path, zero_is_blank=True).data[3, 3])
    assert np.isnan(M.Tile.from_fits(path, weight=np.zeros((20, 20))).data).all()
    with pytest.raises(ValueError, match="no weight extension"):
        M.Tile.from_fits(path, weight="COVERAGE")
    whole = fits.PrimaryHDU(np.where(a < 0, -99, a).astype("i2"))
    whole.header["BLANK"] = -99
    whole.writeto(tmp_path / "i.fits")
    t = M.Tile.from_fits(tmp_path / "i.fits").data
    assert np.isnan(t[0, :5]).all() and np.isfinite(t).sum() == 395


def test_cutout_reads_the_same_pixels(tmp_path):
    a, w = shoot(sky(5), 0, 0, 300)
    fits.writeto(tmp_path / "a.fits", a, w.to_header())
    whole = M.Tile.from_fits(tmp_path / "a.fits")
    ra, dec = (float(v) for v in w.all_pix2world(100, 200, 0))
    part = M.Tile.from_fits(tmp_path / "a.fits", cutout=(ra, dec, 5))
    assert 50 <= min(part.data.shape) <= max(part.data.shape) <= 56
    x, y = part.wcs.all_world2pix(ra, dec, 0)
    assert part.data[round(float(y)), round(float(x))] == whole.data[200, 100]
    with pytest.raises(ValueError, match="outside"):
        M.Tile.from_fits(tmp_path / "a.fits", cutout=(ra + 2, dec, 5))


def test_step_one_is_exact_and_the_error_of_larger_steps_is_reported():
    a, w = shoot(sky(60), 150, 150, 600)
    grid = M.tan_grid(83.6, 22.0, 500, 0.1)
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    bend = np.zeros((3, 3))
    bend[2, 0] = 2e-5
    w.sip = Sip(bend, bend, None, None, w.wcs.crpix)
    w.wcs.set()
    y, x = np.mgrid[:500, :500]
    sx, sy = w.all_world2pix(*grid.all_pix2world(x.ravel(), y.ravel(), 0), 0)
    want = map_coordinates(a, [sy.reshape(500, 500), sx.reshape(500, 500)], order=3, cval=0)
    got, keep = M.reproject(a, w, grid, step=1)
    assert keep.mean() > 0.95 and abs(got - want)[keep].max() < 0.01
    errors = [M.wcs_sampling_error(w, grid, s) for s in (1, 8, 32)]
    assert errors[0] == 0 < errors[1] < errors[2] / 8


def test_identical_tangent_plane_keeps_the_full_footprint():
    grid = M.tan_grid(359.999, -70.0, 63, 0.1)
    a = np.random.default_rng(7).normal(size=grid.array_shape).astype("f4")
    same, keep = M.reproject(a, grid, grid)
    assert keep.all()
    np.testing.assert_allclose(same, a, atol=1e-7, rtol=0)


def test_joined_header_keeps_the_shared_cards():
    grid = M.tan_grid(83.6, 22.0, 100, 0.1)
    base = {"TELESCOP": "HST", "INSTRUME": "WFC3", "FILTER": "F502N", "BUNIT": "ELECTRONS/S", "OBJECT": "M1"}
    tiles = [
        M.Tile(np.zeros((9, 9)), grid, f"t{i}", {}, base | {"DATE-OBS": d, "FILTER": f})
        for i, (d, f) in enumerate((("2024-03-01", "F502N"), ("2024-02-01", "F673N")))
    ]
    h = M.mosaic_header(tiles, grid)
    assert (h["TELESCOP"], h["BUNIT"], h["OBJECT"]) == ("HST", "ELECTRONS/S", "M1")
    assert h["DATE-OBS"] == "2024-02-01" and h["FILTER"] == "MULTIPLE" and h["NCOMBINE"] == 2
    assert "FILTER=F673N" in str(h["HISTORY"]) and h["CTYPE1"] == "RA---TAN"
    tiles[0].cards["BUNIT"] = "MJy/sr"
    with pytest.raises(ValueError, match="different units"):
        M.mosaic_header(tiles, grid)


@pytest.mark.parametrize(
    "cards, name",
    [
        (dict(TELESCOP="Simonyi Survey Telescope"), "Vera C. Rubin Observatory"),
        (dict(TELESCOP="EUCLID"), "Euclid"),
        (dict(TELESCOP="ROMAN"), "Nancy Grace Roman Space Telescope"),
        (dict(TELESCOP="ESO-VLT-U4"), "Very Large Telescope"),
        (dict(TELESCOP="P48", INSTRUME="ZTF/MOSAIC"), "Zwicky Transient Facility"),
        (dict(TELESCOP="P48", INSTRUME="CFH12K"), "P48"),
        (dict(TELESCOP="2.5m", ORIGIN="SDSS"), "Sloan Digital Sky Survey"),
        (dict(TELESCOP="Spitzer"), "Spitzer Space Telescope"),
        (dict(TELESCOP="MeerKAT"), "MeerKAT"),
        (dict(TELESCOP="ASKAP"), "Australian SKA Pathfinder"),
        (dict(TELESCOP="My 10 inch"), "My 10 inch"),
    ],
)
def test_telescope_names(cards, name):
    assert M.provenance(fits.Header(cards))["telescope"] == name


def test_filters_that_are_not_in_a_filter_card():
    assert M.provenance(fits.Header(dict(TELESCOP="WISE", BAND=3)))["filter"] == "W3"
    assert M.provenance(fits.Header(dict(TELESCOP="Spitzer", CHNLNUM=2)))["filter"] == "channel 2"
