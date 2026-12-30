"""Check blue noise, one-shot encoding, metadata and the fused grade."""

import shutil
import subprocess

import numpy as np
import pytest

import astro_render as ar
from astro_render import _stbn, hdr
from astro_render._color import to_linear

ENCODERS = (
    subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if shutil.which("ffmpeg")
    else ""
)


def test_blue_noise_spectrum_and_rank():
    a = _stbn.volume()
    assert a.shape == (64, 64, 64) and not a.flags.writeable
    np.testing.assert_array_equal(
        np.sort(a.reshape(64, -1), axis=1), np.broadcast_to((np.arange(4096) + 0.5) / 4096 - 0.5, (64, 4096))
    )
    f = np.fft.fftfreq(64)
    spatial = abs(np.fft.fft2(a)) ** 2
    temporal = abs(np.fft.fft(a, axis=0)) ** 2
    assert spatial[:, f[:, None] ** 2 + f**2 < 0.1**2].mean() < 0.1 * spatial.mean()
    assert temporal[abs(f) < 0.1].mean() < 0.1 * temporal.mean()


def test_black_and_periodicity():
    rgb = np.full((68, 130, 3), 0.25 / 876, "f4")
    rgb[:8] = 0
    data = hdr._yuv420p10(rgb, 0)
    assert data == hdr._yuv420p10(rgb, 64) != hdr._yuv420p10(rgb, 1)
    y = np.frombuffer(data, "<u2")[: 68 * 130].reshape(68, 130)
    assert np.all(y[:8] == 64)
    assert np.array_equal(y[:, 0:64], y[:, 64:128])
    assert abs(y[8:].mean() - 64.25) < 0.01


def ramp():
    for i in range(4):
        a = np.zeros((96, 128, 3), "f4")
        a[:, 16:] = np.linspace(0.08, 0.13, 112)[None, :, None]
        a[-16:, -16:] = i + 1
        yield a


@pytest.mark.parametrize("codec,encoder", [("hevc", "libx265"), ("av1", "libsvtav1")])
@pytest.mark.parametrize("transfer", ["pq", "hlg"])
def test_streaming_metadata_and_quality(codec, encoder, transfer, tmp_path):
    if encoder not in ENCODERS:
        pytest.skip("encoder not installed")
    path = ar.write_hdr_mp4(
        tmp_path / "test.mp4", ramp(), codec=codec, encoder=encoder, preset="fast", transfer=transfer
    )
    info = ar.verify_hdr_stream(path, ramp(), transfer)
    assert info["frames"] == 4 and info["codec"] == codec
    assert (info["levels"] is None) == (transfer == "hlg")
    assert info["PSNR_Y"] > 35 and info["SSIM"] > 0.94
    assert info["dark_spans"] > 0 and info["dark_flat_fraction"] < 0.5
    with pytest.raises(ValueError, match="color_transfer"):
        ar.verify_hdr_stream(path, transfer="pq" if transfer == "hlg" else "hlg")
    if transfer == "pq":
        # Corrupt only the keyframe metadata, leaving the MP4 tags intact.
        from astro_render._hdr_mp4 import _index

        with path.open("r+b") as f:
            _, _, (start, size) = _index(f)
            f.seek(start)
            sample = f.read(size)
            marker = b"\x89\x18" if codec == "hevc" else b"\x2a\x1a\x02"
            f.seek(start + sample.index(marker) + len(marker))
            f.write(b"\xff")
        with pytest.raises(ValueError, match="keyframe"):
            ar.verify_hdr_stream(path)


@pytest.mark.skipif("libx265" not in ENCODERS, reason="needs libx265")
def test_one_shot_and_cleanup(monkeypatch, tmp_path):
    original = subprocess.Popen
    processes = []

    def observe(cmd, **kwargs):
        if "pipe:0" in cmd:
            processes.append(cmd)
        return original(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", observe)
    path = tmp_path / "kept.mp4"
    path.write_bytes(b"existing")

    def frames():
        yield next(ramp())
        assert processes and not list(tmp_path.rglob("*.yuv"))
        raise LookupError("producer failed")

    with pytest.raises(LookupError, match="producer failed"):
        ar.write_hdr_mp4(path, frames(), encoder="libx265")
    assert path.read_bytes() == b"existing" and list(tmp_path.iterdir()) == [path]


def test_nvenc_fallback(monkeypatch):
    def missing(*args):
        raise RuntimeError("no device")

    monkeypatch.setattr("astro_render._ffmpeg.run", missing)
    for codec, software in [("av1", "libsvtav1"), ("hevc", "libx265")]:
        assert software in hdr._choose_encoder(codec, "auto", "pq", "slow", 16, "1920x1080", 60)
        args = hdr._encoder_args(codec, codec + "_nvenc", "pq", "slow", 16)
        for key, value in [
            ("spatial-aq", "1"),
            ("aq-strength", "10"),
            ("temporal-aq", "1"),
            ("rc-lookahead", "32"),
        ]:
            assert args[args.index("-" + key) + 1] == value


@pytest.mark.parametrize("tone", ["ratio", "agx", "lupton"])
@pytest.mark.parametrize("transfer,bits", [(None, 16), ("pq", 10), ("hlg", 10)])
def test_fused_grade(tone, transfer, bits):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no device")
    a = np.random.default_rng(23).random((3, 133, 215), dtype="f4")
    a[:, :10] = 0
    a[:, 12, :] = np.nan
    a[:, 30:33] *= 20
    rgb, levels = ar.grade_bands(a[:, :, ::-1], tone=tone)
    if transfer:
        fn = ar.linear_to_pq_bt2020 if transfer == "pq" else ar.linear_to_hlg_bt2020
        rgb = fn(to_linear(rgb.astype("f4")))
    delta = _stbn.plane(13, 133, 215)[..., None]
    expected = np.where(rgb > 0, np.floor(rgb.astype("f4") * ((1 << bits) - 1) + delta + 0.5), 0)
    output, got = ar.grade_fused_cuda(
        cp.asarray(a)[:, :, ::-1], tone=tone, transfer=transfer, bits=bits, frame=13
    )
    assert got == levels and output.dtype == np.uint16
    assert np.all(output.get()[:10] == 0)
    assert np.max(np.abs(output.get() - expected)) <= 1


def test_p010_layout():
    a = np.random.default_rng(1).random((76, 126, 3), dtype="f4")
    n = a.shape[0] * a.shape[1]
    planar = np.frombuffer(hdr._yuv420p10(a, 61), "<u2")
    p010 = np.frombuffer(hdr._yuv420p10(a, 61, p010=True), "<u2")
    np.testing.assert_array_equal(p010[:n], planar[:n] << 6)
    np.testing.assert_array_equal(p010[n:].reshape(-1, 2), planar[n:].reshape(2, -1).T << 6)


def test_device_p010():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no device")
    a = np.random.default_rng(4).random((46, 100, 3), dtype="f4")
    a[0] = 0
    want = hdr._frame420(a, "pq", "linear", None, 1000.0, 4, p010=True)
    gpu = hdr._frame420(cp.asarray(a), "pq", "linear", None, 1000.0, 4, p010=True)
    assert want[0] == gpu[0]
    np.testing.assert_allclose(want[1], gpu[1], rtol=1e-7)


def test_histogram_separates_nearly_equal_floats():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no device")
    from astro_render.grade import percentile_levels

    # All ranks share the same exponent and most of the mantissa.
    x = (np.arange(400, dtype="u4") + 0x3F800000).view("f4")
    for a in (x, -x):
        values = np.repeat(a, 101)
        values[::9] = np.nan
        expected = percentile_levels(values, 19.3, 93.47)
        assert percentile_levels(cp.asarray(values), 19.3, 93.47) == expected


@pytest.mark.skipif("libx265" not in ENCODERS, reason="needs libx265")
def test_encoded_black_has_no_eligible_gradients(tmp_path):
    black = np.zeros((64, 64, 3), dtype="f4")
    path = ar.write_hdr_mp4(tmp_path / "black.mp4", [black], signal="encoded", encoder="libx265")
    info = ar.verify_hdr_stream(path, [black], signal="encoded")
    assert info["levels"] == (0, 0)
    assert info["dark_flat_fraction"] is None
    with pytest.raises(ValueError, match="MaxCLL"):
        ar.verify_hdr_stream(path, [black + 1])
    with pytest.raises(ValueError, match="count"):
        ar.verify_hdr_stream(path, [])
