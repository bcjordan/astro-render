import struct
import zlib

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from astro_render import grade as G
from astro_render import read_provenance, tan_grid
from astro_render.qa import measure_render
from astro_render.styles import STYLES


def test_oklch_known_values():
    lightness, chroma, hue = G.oklch(np.float32([[1, 1, 1], [1, 0, 0], [0, 0, 1]]))
    assert np.allclose(lightness, [1, 0.628, 0.452], atol=0.002)
    assert np.allclose(chroma, [0, 0.258, 0.313], atol=0.002)
    assert np.allclose(hue[1:], [29.2, 264.1], atol=0.3)


@pytest.mark.parametrize("name", G.PALETTES)
def test_palettes_are_smooth_and_pass_the_check(name, field):
    t = G.lut(name)
    lightness = G.oklch(t[None])[0][0]
    assert t[0].max() == 0 and t.max() <= G.CEILING
    assert (np.diff(lightness) > -1e-3).all()
    assert abs(np.diff(t, axis=0)).max() < 0.006
    assert measure_render(G.to8(G.colorize(field(), name))).passed


# rgb and natural are vivid on purpose, and the styles print in their own way: see test_styles.py
MUTED = [p for p in G.PALETTES if p not in STYLES and p not in ("rgb", "natural")]


@pytest.mark.parametrize("name", MUTED)
@pytest.mark.parametrize("tone", ["ratio", "agx", "filmic"])
def test_developed_layers_do_not_go_neon_or_clip(name, tone, field):
    star = np.zeros((600, 600), "f4")
    star[300, 300] = 4e4
    layers = [
        (field(600) * 6, "gas"),
        (gaussian_filter(star, 9), "core"),
        (field(600, 5) * 4, "accent"),
        (field(600, 8), "dust"),
    ]
    r = measure_render(G.to8(G.develop(layers, name, tone, detail=0.3)))
    assert r.passed, r.messages


def test_agx_is_monotonic_and_never_clips():
    v = np.repeat(np.geomspace(1e-4, 1e4, 500)[:, None], 3, 1).astype("f4")
    y = G.agx(v)
    assert (np.diff(y[:, 0]) >= -1e-4).all()
    assert y.max() <= G.CEILING
    assert G.agx(np.zeros((1, 3), "f4")).max() == 0


@pytest.mark.parametrize("shape", [(128, 128), (173, 129), (31, 563)])
def test_contrast_matches_reflected_gaussians(shape):
    image = np.random.default_rng(91).random((*shape, 3), dtype="f4")
    image[0, 0] = 20
    image[-1, -1] = 0
    log = np.log(G.dot3(image, (0.25, 0.6, 0.15)) + 0.03)
    scales = ((0.2, 0.4), (1.6, -0.1), (34.0, 0.27))
    detail = sum(w * (log - gaussian_filter(log, s * 4, truncate=3)) for s, w in scales)
    expected = image * np.exp(np.clip(0.4 * detail, -0.9, 0.75))[..., None]
    actual = G.local_contrast(image, scales=iter(scales))
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


def test_contrast_does_not_spread_missing_data_beyond_support():
    image = np.ones((160, 160, 3), dtype="f4")
    image[0, 0] = np.nan
    actual = G.local_contrast(image, scales=((4, 0.4),))
    missing = np.zeros(image.shape, dtype=bool)
    missing[:49, :49] = True
    np.testing.assert_array_equal(np.isnan(actual), missing)
    np.testing.assert_array_equal(actual[~missing], 1.0)


def test_ratio_curve_is_monotonic_and_keeps_the_mix():
    mix = np.float32([0.9, 0.5, 0.2])
    y = G.ratio(np.geomspace(1e-4, 1e4, 400, dtype="f4")[:, None] * mix, shadow=0)
    lightness, chroma, hue = G.oklch(y)
    assert (np.diff(lightness) >= -1e-3).all() and y.max() <= G.CEILING
    seen = (lightness > 0.1) & (chroma > 0.02)
    assert np.ptp(hue[seen]) < 12  # one hue from faint to bright
    assert G.ratio(np.zeros((1, 3), "f4")).max() == 0


def test_finish_never_leaves_neon():
    x = np.random.default_rng(7).gamma(0.4, 1.0, (120, 120, 3)).astype("f4")
    for tone in ("ratio", "lupton", "agx", "filmic"):
        assert measure_render(G.to8(G.finish(x, tone))).neon_of_lit_pct == 0
    with pytest.raises(ValueError):
        G.finish(x, "aces")


def test_mineral_inks_have_similar_luminance():
    inks = G.PALETTES["obsidian_copper_synchrotron"].inks
    light = [float(np.dot(inks[k], G.LUMA)) for k in ("gas", "core", "accent")]
    assert max(light) / min(light) < 2


def test_black_and_missing_pixels_stay_black():
    assert G.to8(np.zeros((50, 50, 3), "f4")).max() == 0
    assert G.colorize(np.full((4, 4), np.nan, "f4"), "solar_prominence").max() == 0


def test_stretch_end_points_and_shoulder():
    y = G.stretch(np.float32([0, 1, 9, 100]), 0, 9)
    assert y[0] == 0 and abs(y[2] - 1) < 1e-6 and 1 < y[3] < 2
    with pytest.raises(ValueError):
        G.stretch(np.ones(3), 2, 2)


def test_restrain_keeps_lightness():
    x = np.random.default_rng(11).random((80, 80, 3)).astype("f4") * 0.8
    y = G.restrain(x)
    assert abs(G.oklch(x)[0] - G.oklch(y)[0]).mean() < 0.01
    assert measure_render(np.uint8(y * 255)).neon_of_lit_pct < 0.5


def test_develop_rejects_bad_input():
    with pytest.raises(ValueError):
        G.develop([], "solar_prominence")
    with pytest.raises(ValueError):
        G.develop([(np.ones((4, 4)), "gas")], "solar_prominence", tone="aces")
    with pytest.raises(KeyError):
        G.colorize(np.ones((4, 4)), "viridis")


@pytest.mark.parametrize("dtype", ["u1", "u2"])
def test_png_round_trip(tmp_path, dtype):
    """Decode the file by hand, because Pillow reduces 16-bit RGB to 8 bits."""
    top = np.iinfo(dtype).max
    a = np.random.default_rng(0).integers(0, top, (13, 17, 3), endpoint=True).astype(dtype)
    raw = G.write_png(tmp_path / "a.png", a).read_bytes()
    pos, data = 8, b""
    while pos < len(raw):
        n, kind = struct.unpack(">I4s", raw[pos : pos + 8])
        body = raw[pos + 8 : pos + 8 + n]
        assert zlib.crc32(kind + body) == struct.unpack(">I", raw[pos + 8 + n : pos + 12 + n])[0]
        data += body if kind == b"IDAT" else b""
        pos += 12 + n
    size = a.itemsize
    rows = np.frombuffer(zlib.decompress(data), "u1").reshape(13, -1)
    assert (rows[:, 0] == 1).all()
    pixels = rows[:, 1:].reshape(13, 17, 3 * size)
    back = np.cumsum(pixels, axis=1, dtype="u1")
    assert np.array_equal(back.copy().view(f">u{size}").reshape(a.shape), a)
    assert np.array_equal(G.load_rgb(tmp_path / "a.png"), a if size == 1 else a >> 8)


def test_png_rows_in_fits_order(tmp_path):
    a = np.random.default_rng(1).integers(0, 255, (9, 7, 3)).astype("u1")
    G.write_png(tmp_path / "a.png", a, origin="lower")
    assert np.array_equal(G.load_rgb(tmp_path / "a.png"), a[::-1])
    with pytest.raises(ValueError):
        G.write_png(tmp_path / "a.png", a, origin="left")


LAYER = dict(
    telescope="James Webb Space Telescope", instrument="MIRI", filter="F770W", programme="1947",
    date="2022-08-04", exposure_s=1332.0, target="Cassiopeia A <south>", file="x_i2d.fits",
)  # fmt: skip


def test_png_carries_its_sources(tmp_path):
    from xml.etree import ElementTree

    from PIL import Image

    record = dict(kind="measured", layers=[LAYER, LAYER | dict(filter="F1280W")], note="Naïve colours.")
    path = G.write_png(tmp_path / "a.png", np.zeros((20, 30, 3), "u1"), provenance=record)
    assert read_provenance(path) == record
    text = Image.open(path).text
    assert text["Software"].startswith("astro-render ") and text["Description"] == "Naïve colours."
    xml = text["XML:com.adobe.xmp"]
    root = ElementTree.fromstring(xml[xml.index("<x:") : xml.rindex("<?xpacket")])
    ns = "{http://www.communicatingastronomy.org/avm/1.0/}"
    bands = root.find(f".//{ns}Spectral.Bandpass")
    assert [e.text for e in bands.iter() if e.text and e.text.strip()] == ["F770W", "F1280W"]
    assert root.find(f".//{ns}Type").text == "Observation"
    bare = G.write_png(tmp_path / "b.png", np.zeros((20, 30, 3), "u1"))
    assert read_provenance(bare) is None


def test_metadata_reads_back_through_pyavm(tmp_path):
    pyavm = pytest.importorskip("pyavm")
    grid = tan_grid(350.87, 58.81, 30, 0.5)
    record = dict(kind="measured", layers=[LAYER])
    path = G.write_png(tmp_path / "a.png", np.zeros((30, 30, 3), "u1"), provenance=record, wcs=grid)
    avm = pyavm.AVM.from_image(str(path))
    assert list(avm.Facility) == [LAYER["telescope"]] and list(avm.Spectral.Bandpass) == ["F770W"]
    back = avm.to_wcs()
    here = grid.all_pix2world([[0, 0], [29, 0], [3, 27]], 0)
    assert np.allclose(back.all_world2pix(here, 0), [[0, 0], [29, 0], [3, 27]], atol=1e-3)


def test_lupton_matches_astropy():
    from astropy.visualization import make_lupton_rgb

    x = np.random.default_rng(4).gamma(0.5, 1.0, (60, 60, 3)).astype("f4")
    theirs = make_lupton_rgb(*np.moveaxis(x, -1, 0), stretch=0.5, Q=8)
    ours = G.lupton(x, stretch=0.5, Q=8) / G.CEILING * 255
    assert abs(ours - theirs).max() <= 1.01  # they cut to whole numbers


def test_lupton_keeps_ratios_through_develop():
    faint = np.full((4, 4), 0.02, "f4")
    layers = [(faint, "gas"), (3 * faint, "accent")]
    ratio = [
        (v := G.develop([(a * k, i) for a, i in layers], "obsidian_copper_synchrotron", "lupton"))[0, 0]
        / v[0, 0].max()
        for k in (1, 10, 1000)
    ]
    assert np.allclose(ratio[0], ratio[1], atol=1e-5) and np.allclose(ratio[0], ratio[2], atol=1e-5)


def test_grade_bands_uses_the_documented_defaults(field):
    a, b = field(300, 1) * 9 + 2, field(300, 2) * 40
    got, levels = G.grade_bands([(a, "gas"), (b, "accent")])
    want = [(2.3 * G.normalize(q, *v), i) for (q, i), v in zip(((a, "gas"), (b, "accent")), levels)]
    curve = dict(softening=60, gamma=1.5, shadow=4.0)
    want = G.restrain(G.develop(want, "obsidian_copper_synchrotron", "ratio", **curve), 0.076)
    assert np.allclose(got, want, atol=1e-5)
    got, levels = G.grade_bands([(a, "gas"), (b, "accent")], "agx")
    want = [
        (0.6 * G.stretch(q, *np.percentile(q, [20, 99.7]), 20, 2.2), i)
        for q, i in ((a, "gas"), (b, "accent"))
    ]
    assert np.allclose(got, G.develop(want, "obsidian_copper_synchrotron", "agx", saturation=1.8), atol=1e-5)
    assert np.allclose(levels[1], np.percentile(b, [20, 99.7]))
    linear, _ = G.grade_bands([(a, "gas"), (b, "accent")], "lupton", Q=5)
    want = [(G.normalize(q, *v), i) for (q, i), v in zip(((a, "gas"), (b, "accent")), levels)]
    assert np.allclose(linear, G.develop(want, "obsidian_copper_synchrotron", "lupton", Q=5), atol=1e-5)
    with pytest.raises(ValueError, match="flat"):
        G.grade_bands(np.ones((9, 9)))
    with pytest.raises(TypeError, match="no gain"):
        G.grade_bands(a, gain=2)


def test_large_strided_pictures_match_serial_rows():
    # Cross both the threading threshold and a partial final strip.
    a = np.random.default_rng(3).random((515, 503, 3), dtype="f4")[:, ::-1]
    a[5, 9] = np.nan
    original = a.copy()
    for transform in (G.agx, G.lupton, G.ratio, G.filmic, G.restrain):
        result = transform(a)
        expected = np.concatenate([transform(part) for part in np.array_split(a, 3)])
        np.testing.assert_array_equal(result, expected)
    layers = [(a[..., i], ink) for i, ink in enumerate(("gas", "accent", "core"))]
    name = "obsidian_copper_synchrotron"
    light = sum(np.nan_to_num(x)[..., None] * np.float32(G.PALETTES[name].inks[ink]) for x, ink in layers)
    np.testing.assert_array_equal(G.develop(layers, name), G.ratio(light))
    np.testing.assert_array_equal(a, original)


def test_levels_exclude_nonfinite_pixels_without_reordering():
    a = np.array([[np.nan, -32, 0, 1, 3], [4, 2, -np.inf, np.inf, 9]], "f4")
    a.setflags(write=False)
    want = np.percentile(a[np.isfinite(a)], [20, 99.7])
    np.testing.assert_array_equal(G.percentile_levels(a, 20, 99.7), want)


@pytest.mark.parametrize("size", [524288, 524289, 1048576, 1048619])
def test_parallel_png_blocks_are_one_complete_zlib_stream(size):
    from astro_render._metadata import compress_rows

    data = np.random.default_rng(4).integers(0, 256, size, dtype="u1")
    decoder = zlib.decompressobj()
    assert decoder.decompress(compress_rows(data)) == data.tobytes()
    assert decoder.eof and not decoder.unused_data
