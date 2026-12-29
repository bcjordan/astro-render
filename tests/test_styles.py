"""The named palettes of grade_bands(): vivid RGB, natural RGB and the finished styles."""

import numpy as np
import pytest

import astro_render as ar
from astro_render import PALETTES, grade_bands, measure_render
from astro_render.palettes import SHORT
from astro_render.styles import FILMS, INK_STYLES, STYLES

ORDER = ("accent", "core", "gas")
VIVID = ("rgb", "sapphire_crimson")  # they fail the neon check, and the documents say so


@pytest.fixture(scope="module")
def webb():
    files = ar.sample_files()
    return [
        (ar.Tile.from_fits(files[ink]).data[:480, :480].reshape(240, 2, 240, 2).mean((1, 3)), ink)
        for ink in ORDER
    ]


def test_all_names_are_there():
    asked = """rgb natural mineral sapphire_crimson cathedral_dust molten_amber slide_film_1970 archival_1980
    cobalt_ember verdigris_amber cinnabar_ink glass_plate cyanotype_plate nordic_glacial terracotta_sage
    solar_prominence ivory_bronze titanium_mono velvet_brass""".split()
    assert set(asked) <= set(PALETTES)
    assert set(STYLES) == set(FILMS) | set(INK_STYLES) and len(STYLES) == 14
    for short, name in SHORT.items():
        assert PALETTES[short].inks == PALETTES[name].inks


@pytest.mark.parametrize("name", [p for p in PALETTES if p not in VIVID])
def test_palettes_pass_the_check_on_webb_data(webb, name):
    picture, levels = grade_bands(webb, palette=name)
    result = measure_render(ar.to8(picture))
    assert result.passed, result.messages
    assert picture.shape == (240, 240, 3) and 0 <= picture.min() and picture.max() <= 1
    assert len(levels) == 3 and all(lo < hi for lo, hi in levels)


@pytest.mark.parametrize("name", VIVID)
def test_vivid_palettes_fail_the_check(webb, name):
    assert measure_render(ar.to8(grade_bands(webb, palette=name)[0])).neon_of_lit_pct > 5


def test_rgb_is_the_lupton_curve_with_pure_primaries(webb):
    blue, green, red = (0, 0, 1), (0, 1, 0), (1, 0, 0)
    primaries = [(a, c) for (a, _), c in zip(webb, (blue, green, red))]
    want = grade_bands(primaries, "lupton")[0]
    vivid = grade_bands(webb, palette="rgb")[0]
    assert np.allclose(vivid, want, atol=1e-5)
    assert np.allclose(grade_bands(webb, palette="natural")[0], ar.restrain(vivid, 0.070), atol=1e-5)


def test_bare_arrays_get_the_inks_in_order(webb):
    bare = [a for a, _ in webb]
    for name in ("rgb", "mineral", "cobalt_ember"):
        assert np.array_equal(grade_bands(bare, palette=name)[0], grade_bands(webb, palette=name)[0])


def test_mineral_is_the_default(webb):
    assert np.array_equal(grade_bands(webb, palette="mineral")[0], grade_bands(webb)[0])


@pytest.mark.parametrize("name", ["slide_film_1970", "cathedral_dust"])
def test_effects_can_be_left_out(webb, name):
    a, b = (grade_bands(webb, palette=name, effects=e)[0] for e in (True, False))
    assert abs(a - b).mean() > 1e-4
    assert np.array_equal(b, grade_bands(webb, palette=name, effects=False)[0])


@pytest.mark.parametrize("name", STYLES)
def test_styles_take_one_band(field, name):
    picture, levels = grade_bands(field(200), palette=name)
    assert picture.shape == (200, 200, 3) and np.isfinite(picture).all() and len(levels) == 1
    assert picture.max() > 0.4


def test_missing_pixels_do_not_spread(webb):
    holed = [(a.copy(), ink) for a, ink in webb]
    for a, _ in holed:
        a[:50, :50] = np.nan
    for name in ("cobalt_ember", "molten_amber", "rgb"):
        assert np.isfinite(grade_bands(holed, palette=name)[0]).all()


def test_unknown_names_and_settings(webb):
    with pytest.raises((KeyError, ValueError)):
        grade_bands(webb, palette="viridis")
    with pytest.raises(TypeError):
        grade_bands(webb, palette="cobalt_ember", sparkle=2)
