"""auto_grade() on the three Webb images that come with the package, and on made-up scenes."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import astro_render as ar
from astro_render import LOOKS, auto_grade, measure_render

ORDER = ("accent", "core", "gas")  # short to long wavelength


@pytest.fixture(scope="module")
def webb():
    files = ar.sample_files()
    return [ar.Tile.from_fits(files[ink]).data for ink in ORDER]


@pytest.fixture(scope="module")
def small(webb):
    return [a[:480, :480].reshape(240, 2, 240, 2).mean((1, 3)) for a in webb]


@pytest.fixture(scope="module")
def plain(small):
    return auto_grade(small)


@pytest.mark.parametrize("look", LOOKS)
def test_every_look_passes_the_check(webb, look):
    picture = auto_grade(webb, look=look, bits=8)
    result = measure_render(picture)
    assert picture.shape == (*webb[0].shape, 3) and picture.dtype == np.uint8
    assert result.passed and result.neon_of_lit_pct == 0, result.messages
    assert (picture.max(-1) > 60).mean() > 0.05  # a picture, not a dark frame


def test_looks_differ(small, plain):
    for look in LOOKS:
        gap = abs(auto_grade(small, look=look) - plain).mean()
        assert (gap == 0) == (look == "auto"), look


def test_true_black_looks_have_a_black_sky():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:300, :300] - 150
    cloud = 60 * np.exp(-(x * x + y * y) / 800)
    bands = [10 + k * cloud + rng.normal(0, 0.5, (300, 300)) for k in (1, 0.7, 1.4)]
    for look in (
        "obsidian_prism",
        "prism",
        "cathedral_void",
        "molten_void",
        "slide_1970_void",
        "deep_space_void",
    ):
        picture = auto_grade(bands, look=look, bits=8)
        assert np.median(picture[:60, :60]) == 0 and picture[150, 150].max() > 120, look


def test_ways_to_pass_the_bands(small, plain):
    assert np.array_equal(auto_grade(np.stack(small)), plain)
    pairs = dict(zip(ORDER, small))
    shuffled = [(pairs[i], i) for i in ("gas", "accent", "core")]
    assert np.array_equal(auto_grade(shuffled), plain)
    assert np.array_equal(auto_grade(small, look=None), auto_grade(small, look="auto"))
    two = auto_grade([small[0], small[2]], bits=8)
    assert measure_render(two).passed and two.max() > 120


def test_scale_and_offset_of_a_band_do_not_matter(small, plain):
    moved = [a * k + c for a, k, c in zip(small, (1e-3, 40, 7), (0.2, -90, 1000))]
    assert abs(auto_grade(moved) - plain).mean() < 0.004


def test_bits(small, plain):
    eight, sixteen = auto_grade(small, bits=8), auto_grade(small, bits=16)
    assert eight.dtype == np.uint8 and sixteen.dtype == np.uint16 and plain.dtype == np.float32
    assert 0 <= plain.min() and plain.max() <= 1
    assert abs(eight / 255 - plain).max() < 0.01 and abs(sixteen / 65535 - plain).max() < 1e-4


def test_detail_changes_local_contrast(small):
    def fine(a):
        a = a.mean(-1)
        return float(abs(a - gaussian_filter(a, 2)).mean())

    assert fine(auto_grade(small, detail=0.5)) > fine(auto_grade(small, detail=-0.3))


def test_missing_pixels_stay_black(small):
    holed = [a.copy() for a in small]
    for a in holed:
        a[:90, :90] = np.nan
    picture = auto_grade(holed)
    assert np.isfinite(picture).all() and picture[:40, :40].max() == 0


def test_black_point_for_a_field_full_of_cloud(field):
    bands = [40 + 60 * field(300, s) for s in (1, 2, 3)]
    low, high = (auto_grade(bands, black=b).mean() for b in (1, 30))
    assert low > high


def test_linear_light_follows_the_picture_and_goes_above_white(webb, small, plain):
    from astro_render._color import to_linear

    light = auto_grade(small, linear=True)
    assert (light >= to_linear(plain) - 1e-5).all()
    dim = plain.max(-1) < 0.3
    assert np.allclose(light[dim], to_linear(plain)[dim], atol=1e-3)
    assert auto_grade(webb, linear=True).max() > 1.2  # bright knots


def test_bad_input(small):
    with pytest.raises(ValueError, match="unknown look"):
        auto_grade(small, look="neon")
    with pytest.raises(ValueError, match="bits"):
        auto_grade(small, bits=12)
    with pytest.raises(ValueError, match="linear"):
        auto_grade(small, bits=8, linear=True)
    with pytest.raises(ValueError):
        auto_grade(small[:1])
    with pytest.raises(ValueError):
        auto_grade([small[0], small[1][:-1]])
