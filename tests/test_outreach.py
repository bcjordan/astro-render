import shutil

import numpy as np
import pytest

from astro_render import grade as G
from astro_render import outreach as C

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def test_feather_reaches_exact_black():
    m = C.feather_mask((0, 420, 1080, 1080))
    assert m[:421].max() == 0 and m[1499:].max() == 0 and m[960].min() == 1
    assert np.diff(m[420:960, 5]).min() >= 0
    m = C.feather_mask((0, 0, 1080, 1920), feather=(0.1, 0.1))
    assert max(m[0].max(), m[-1].max(), m[:, 0].max(), m[:, -1].max()) == 0


@pytest.mark.parametrize(
    "size,box",
    [
        ((2160, 2160), (0, 420, 1080, 1080)),
        ((1080, 1920), (0, 0, 1080, 1920)),
        ((1200, 1920), (0, 0, 1080, 1920)),
    ],
)
def test_placement(size, box):
    assert C.placement(*size)[4] == box


@pytest.mark.parametrize("mode", C.MODES)
def test_sound_is_quiet_repeatable_and_fades(mode):
    x = C.generate_harmonic_bed(6, 55, mode, seed=4)
    assert x.shape == (288000, 2) and np.isfinite(x).all() and abs(x).max() < 0.794
    assert abs(x[:20]).max() < 1e-3 and abs(x[-20:]).max() < 1e-3
    assert np.array_equal(x, C.generate_harmonic_bed(6, 55, mode, seed=4))
    assert -23 < 20 * np.log10(np.sqrt((x**2).mean())) < -17


@pytest.mark.parametrize("args", [(0, 55, "wind"), (3, 5, "wind"), (3, 55, "disco")])
def test_sound_rejects_nonsense(args):
    with pytest.raises(ValueError):
        C.generate_harmonic_bed(*args)


def test_every_film_needs_a_kind():
    frames = [np.zeros((20, 20, 3), "u1")]
    for f in (
        lambda: C.write_film(frames, "x.mp4", "real"),
        lambda: C.compose_short("a.png", "b.mp4", "rendered"),
        lambda: C.join([("a.mp4", "measured"), ("b.mp4", "model")], "c.mp4"),
    ):
        with pytest.raises(ValueError, match="kind"):
            f()


@pytest.fixture(scope="module")
def short(tmp_path_factory):
    from conftest import smooth_field

    d = tmp_path_factory.mktemp("film")
    G.write_png(d / "s.png", G.to8(G.colorize(smooth_field(), "solar_prominence")))
    entry = C.compose_short(
        d / "s.png", d / "a.mp4", "measured", audio="wind", duration=1.2, preset="ultrafast", crf=24
    )
    return d, entry


@needs_ffmpeg
def test_short_from_a_still(short):
    d, entry = short
    r = C.verify_video_deliverable(d / "a.mp4", d / "c.png", seconds=1.2)
    assert r["frames"] == 36 and r["rim_max"] <= 1 and (d / "c.png").exists()
    assert r["label"] == entry["kind"] == "measured"
    assert "not derived from telescope data" in entry["audio"]["kind"]


@needs_ffmpeg
def test_checker_catches_each_fault(short, ffmpeg):
    d, _ = short

    def found(name, **k):
        r = C.verify_video_deliverable(d / name, strict=False, colour=False, **k)
        return " | ".join(r["failures"])

    a = d / "a.mp4"
    box = "color=gray:t=fill"
    ffmpeg("-i", a, "-an", "-c", "copy", d / "mute.mp4")
    assert "audio streams" in found("mute.mp4") and "index" in found("mute.mp4")
    ffmpeg("-i", a, "-vf", f"drawbox=enable='eq(n,20)':{box}", "-c:a", "copy", d / "flash.mp4")
    assert "one-frame flash at 0.67" in found("flash.mp4", black_rim=None)
    part = f"drawbox=enable='gte(n,20)':x=200:y=500:w=600:h=900:{box}"
    ffmpeg("-i", a, "-vf", part, "-c:a", "copy", d / "jump.mp4")
    assert "sudden jump at 0.67" in found("jump.mp4")
    assert "jump" not in found("jump.mp4", allow_jumps=[0.667])
    ffmpeg(
        *("-i", a, "-map", "0:v", "-map", "0:a", "-c:v", "copy"),
        *("-af", "atrim=0:0.6", "-c:a", "aac", d / "cut.mp4"),
    )
    assert "sound lasts" in found("cut.mp4")
    assert "expected 9" in found("a.mp4", seconds=9)
    with pytest.raises(C.DeliverableError):
        C.verify_video_deliverable(d / "mute.mp4", colour=False)


@needs_ffmpeg
def test_sequence_and_join_keep_data_and_model_apart(tmp_path):
    ys = np.linspace(0.1, 0.8, 128)[:, None, None] * np.ones((128, 128, 3))
    stills = [ys, ys[::-1], ys * 0.5]
    quick = dict(preset="ultrafast", crf=20)
    a = C.sequence_film(stills, tmp_path / "a.mp4", "measured", hold=0.5, dissolve=0.3, **quick)
    assert a["frames"] == 3 * 15 + 2 * 9 and "not measurements" in a["note"]
    assert a["stills_shown_s"] == [[0.0, 0.5], [0.8, 1.3], [1.6, 2.1]]
    C.sequence_film(stills[::-1], tmp_path / "b.mp4", "simulated", hold=0.5, dissolve=0.3, **quick)
    parts = [(tmp_path / "a.mp4", "measured"), (tmp_path / "b.mp4", "simulated")]
    j = C.join(parts, tmp_path / "j.mp4", dissolve=0.5, preset="ultrafast")
    kinds = [t["kind"] for t in j["timeline"]]
    assert kinds == ["measured", "mixture of measured and simulated", "simulated"]
    assert j["timeline"][1] == dict(start_s=1.6, end_s=2.1, kind=kinds[1])
    r = C.verify_video_deliverable(
        tmp_path / "j.mp4", size=(128, 128), sound=False, black_rim=None, colour=False
    )
    assert r["frames"] == j["frames"] == 111 and r["label"].startswith("measured 0-1.6 s")


def test_frames_of_different_shapes_are_refused(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    frames = [np.zeros((20, 20, 3), "u1"), np.zeros((20, 22, 3), "u1")]
    with pytest.raises(ValueError, match="same shape"):
        C.write_film(frames, tmp_path / "x.mp4", "measured")
