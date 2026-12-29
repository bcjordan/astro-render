"""Each fault is caught on its own, and by its own check."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from astro_render import qa


def failures(image, **k):
    """Codes of the failed checks."""
    with pytest.raises(qa.RenderCheckError) as e:
        qa.check_render(image, **k)
    assert not e.value.result.passed
    return e.value.result.codes


@pytest.mark.parametrize(
    "colour,code",
    [
        ((235, 70, 190), "pink_violet"),
        ((150, 60, 235), "pink_violet"),
        ((0, 215, 215), "cyan_teal"),
        ((40, 70, 240), "electric_blue"),
        ((60, 230, 90), "acid_green"),
    ],
)
def test_neon_patch_is_caught(picture, colour, code):
    picture[100:300, 100:300] = colour
    assert code in failures(picture)


def test_small_neon_object_on_black_sky_is_caught():
    im = np.zeros((1000, 1000, 3), "u1")
    y, x = np.mgrid[:1000, :1000]
    im[np.hypot(y - 500, x - 500) < 37] = (235, 70, 190)
    assert failures(im) == ("neon_of_lit",)


def test_wine_red_and_slate_blue_are_allowed(field):
    im = np.zeros((600, 600, 3), "u1")
    g = field(600)[..., None]
    im[:, :300] = (g * (92, 26, 44))[:, :300]
    im[:, 300:] = (g * (110, 128, 160))[:, 300:]
    r = qa.measure_render(im)
    assert r.pink_violet_pct == 0 and not set(r.codes) & set(qa.FAMILIES)


def test_clipping_is_caught(picture):
    picture[:30, :30] = 255
    assert "clipped" in failures(picture)


def test_box_edge_is_caught(picture):
    im = np.zeros((1200, 700, 3), "u1")
    im[250:950] = picture
    assert "seam" in failures(im)
    assert qa.measure_render(picture).seam_levels < 0.5


def test_tile_step_is_located_in_a_noisy_sky():
    rng = np.random.default_rng(11)
    sky = 40 + 900 * gaussian_filter(rng.normal(size=(700, 700)), 40) + rng.normal(0, 1, (700, 700))

    def seam(z):
        return qa.measure_render(np.uint8(np.repeat(z[..., None], 3, 2).clip(0, 253)))

    assert seam(sky).seam_levels < 0.5
    sky[350:] += 4
    r = seam(sky)
    assert r.seam_levels > 1.5 and r.seam_at in ("row 349", "row 350", "row 351")


def test_text_is_caught(picture):
    pytest.importorskip("rapidocr")
    from PIL import Image, ImageDraw, ImageFont

    clean = qa.measure_render(picture, check_text=True)
    assert clean.passed and clean.text_checked and clean.text == ()
    im = Image.fromarray(picture)
    font = ImageFont.load_default(60)
    ImageDraw.Draw(im).text((60, 560), "Hubble 2024", font=font, fill=(240, 235, 220))
    assert failures(im, check_text=True) == ("text",)
    unseen = qa.measure_render(im)
    assert unseen.passed and not unseen.text_checked


def test_text_is_optional_and_never_claimed_without_a_reader(monkeypatch, picture):
    monkeypatch.setattr(qa, "_reader", lambda: None)
    r = qa.check_render(picture)  # the default works on a plain install
    assert r.passed and r.text_checked is False
    assert failures(picture, check_text=True) == ("text_unavailable",)


def test_result_is_structured_and_serialises(picture):
    import json

    picture[:30, :30] = 255
    r = qa.measure_render(picture)
    f = r.failures[0]
    assert (f.code, f.limit) == ("clipped", 0.1) and f.value > f.limit and f.value == r.clipped_pct
    assert json.loads(json.dumps(r.to_dict()))["failures"][0]["code"] == "clipped"


def test_limits_can_be_set(picture):
    picture[100:300, 100:300] = (40, 70, 240)
    assert failures(picture) == ("electric_blue", "neon_of_lit", "seam")
    loose = qa.RenderLimits(electric_blue=50, neon_of_lit=100, seam_levels=255)
    assert qa.check_render(picture, loose).passed


def test_transparency_and_sixteen_bits(tmp_path):
    from PIL import Image

    Image.new("RGBA", (400, 400), (255, 0, 200, 0)).save(tmp_path / "a.png")
    assert qa.load_rgb(tmp_path / "a.png").max() == 0
    assert qa.load_rgb(np.full((9, 9), 65535, "u2"))[0, 0].tolist() == [255] * 3
    with pytest.raises(FileNotFoundError):
        qa.check_render(tmp_path / "none.png")


def test_seams_are_not_judged_in_small_pictures(field):
    im = np.uint8(np.repeat(40 + 60 * field(700)[..., None], 3, 2))
    im[350:] += 20
    big, small = qa.measure_render(im), qa.measure_render(im[100:600, 100:600])
    assert big.seam_checked and big.codes == ("seam",)
    assert not small.seam_checked and small.passed and small.seam_levels == 0
