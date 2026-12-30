"""PQ and HLG against their published reference points, and the files read back."""

import json
import shutil
import struct
import subprocess
import zlib

import numpy as np
import pytest

import astro_render as ar
from astro_render import hdr as H

needs_x265 = pytest.mark.skipif(
    not shutil.which("ffmpeg")
    or "libx265"
    not in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout,
    reason="needs ffmpeg with libx265",
)


def probe(path, entries):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", entries, "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(r.stdout)["streams"][0]


def grey(value):
    return np.full((2, 2, 3), value, "f4")


def test_pq_reference_points():
    nits = np.float32([0, 0.1, 1, 100, 203, 1000, 4000, 10000])  # ST 2084, and BT.2408 for 203 nits
    want = [0, 0.0623, 0.1499, 0.5081, 0.5807, 0.7518, 0.9026, 1]
    assert np.allclose(H.pq_encode(nits), want, atol=1e-4)
    assert np.allclose(H.pq_decode(H.pq_encode(nits)), nits, rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("bits", [10, 16])
def test_direct_pq_codes_are_rounded_once(bits):
    # Adjacent float inputs at the decision boundaries for each full-range code.
    maximum = 2**bits - 1
    mid = H.pq_decode((np.arange(maximum) + 0.5) / maximum)
    nits = np.stack((np.nextafter(mid, np.float32(0)), mid, np.nextafter(mid, np.float32(1e4))))
    p = (nits.astype("f8") / 10000) ** (2610 / 16384)
    reference = ((3424 / 4096 + 2413 / 128 * p) / (1 + 2392 / 128 * p)) ** (2523 / 32)
    codes = H.pq_encode(nits, bits=bits)
    assert codes.dtype == np.uint16
    np.testing.assert_array_equal(codes, np.rint(reference * maximum))
    assert H.linear_to_pq_bt2020(grey(0), bits=bits).max() == 0
    with pytest.raises(ValueError, match="bits"):
        H.pq_encode(nits, bits=12)


def test_hlg_reference_points():
    assert np.allclose(H.hlg_encode(grey(203.0)), 0.75, atol=2e-3)  # BT.2408 reference white
    assert np.allclose(H.hlg_encode(grey(1000.0)), 1, atol=1e-3) and H.hlg_encode(grey(0.0)).max() == 0
    x = np.random.default_rng(1).random((9, 9, 3)).astype("f4") * 500 + 1
    assert np.allclose(H.hlg_decode(H.hlg_encode(x)), x, rtol=5e-3)
    blue = np.float32([[[100, 200, 1000]]])  # more light than HLG can show in blue
    shown = H.hlg_decode(H.hlg_encode(blue))
    assert shown.max() < 1000 and np.allclose(shown / shown.max(), blue / 1000, atol=1e-3)


@pytest.mark.parametrize("convert,decode,white", [(ar.linear_to_pq_bt2020, H.pq_decode, 180), (ar.linear_to_hlg_bt2020, H.hlg_decode, 203)])  # fmt: skip
def test_white_black_and_peak(convert, decode, white):
    assert np.allclose(decode(convert(grey(1.0))), white, rtol=5e-3)
    assert convert(grey(0.0)).max() == 0
    ramp = np.geomspace(0.01, 1e5, 300, dtype="f4")[:, None, None] * np.ones((1, 1, 3), "f4")
    nits = decode(convert(ramp))[:, 0, 0]
    assert (np.diff(nits) >= -0.01).all() and 900 < nits.max() <= 1000.5


def test_highlights_keep_their_hue_and_709_red_lands_in_2020():
    red = H.pq_decode(ar.linear_to_pq_bt2020(np.float32([[[1, 0, 0]]])))[0, 0] / 180
    assert np.allclose(red, [0.6274, 0.0691, 0.0164], atol=1e-3)
    mix = np.float32([[[0.9, 0.5, 0.2]]])
    low, high = (H.pq_decode(ar.linear_to_pq_bt2020(mix * k))[0, 0] for k in (0.5, 50))
    assert np.allclose(low / low.max(), high / high.max(), atol=5e-3)


def test_missing_values_and_bad_input():
    dirty = np.float32([[[np.nan, np.inf, -3]]])
    assert np.isfinite(ar.linear_to_pq_bt2020(dirty)).all()
    with pytest.raises(ValueError, match="height x width x 3"):
        ar.linear_to_pq_bt2020(np.ones((4, 4), "f4"))
    with pytest.raises(ValueError, match="diffuse_white_nits"):
        ar.linear_to_pq_bt2020(grey(1.0), diffuse_white_nits=2000)
    with pytest.raises(ValueError, match="1000 nits"):
        ar.linear_to_hlg_bt2020(grey(1.0), peak_nits=4000)


def test_light_levels_and_preview():
    light = np.zeros((10, 10, 3), "f4")
    light[0, 0] = 1
    most, mean = H.light_levels(ar.linear_to_pq_bt2020(light))
    assert abs(most - 180) < 1 and abs(mean - 1.8) < 0.02
    back = H.hdr_to_sdr(ar.linear_to_pq_bt2020(grey(0.2)))
    assert np.allclose(back, 0.4845, atol=3e-3)  # sRGB of 0.2


def chunks(raw):
    at, out = 8, {}
    while at < len(raw):
        n, kind = struct.unpack(">I4s", raw[at : at + 8])
        body = raw[at + 8 : at + 8 + n]
        assert zlib.crc32(kind + body) == struct.unpack(">I", raw[at + 8 + n : at + 12 + n])[0]
        out[kind] = out.get(kind, b"") + body
        at += 12 + n
    return out


@pytest.mark.parametrize("transfer,code", [("pq", 16), ("hlg", 18)])
def test_png_is_16_bit_and_tagged(tmp_path, transfer, code):
    light = np.random.default_rng(2).random((11, 17, 3)).astype("f4") * 3
    record = dict(kind="simulated", note="A test.")
    path = ar.write_hdr_png(tmp_path / "a.png", light, transfer, origin="lower", provenance=record)
    parts = chunks(path.read_bytes())
    assert struct.unpack(">IIBB", parts[b"IHDR"][:10]) == (17, 11, 16, 2)
    assert parts[b"cICP"] == bytes((9, code, 0, 1)) and ar.read_provenance(path) == record
    rows = np.frombuffer(zlib.decompress(parts[b"IDAT"]), "u1").reshape(11, -1)
    assert (rows[:, 0] == 2).all()
    back = np.cumsum(rows[:, 1:], 0, dtype="u1").copy().view(">u2").reshape(11, 17, 3) / 65535
    want = (ar.linear_to_pq_bt2020 if transfer == "pq" else ar.linear_to_hlg_bt2020)(light)[::-1]
    assert abs(back - want).max() < 1e-5
    assert (b"cLLI" in parts) == (b"mDCV" in parts) == (transfer == "pq")
    if transfer == "pq":
        most, mean = (v / 10000 for v in struct.unpack(">II", parts[b"cLLI"]))
        assert np.allclose((most, mean), H.light_levels(want), rtol=1e-3)


def test_png_rejects_bad_settings(tmp_path):
    for bad in (dict(transfer="gamma"), dict(signal="log"), dict(origin="left")):
        with pytest.raises(ValueError):
            ar.write_hdr_png(tmp_path / "a.png", grey(1.0), **bad)


@needs_x265
def test_hdr10_film(tmp_path):
    def frames():
        for i in range(6):
            f = np.zeros((64, 96, 3), "f4")
            f[10:40, 10 + 4 * i : 40 + 4 * i] = 1 + i
            yield f

    path = ar.write_hdr_mp4(tmp_path / "a.mp4", frames(), fps=24)
    s = probe(path, "stream=codec_name,codec_tag_string,profile,pix_fmt,width,height,color_range,color_space,color_transfer,color_primaries,nb_frames:stream_side_data")  # fmt: skip
    assert (s["codec_name"], s["codec_tag_string"], s["profile"], s["pix_fmt"]) == (
        "hevc",
        "hvc1",
        "Main 10",
        "yuv420p10le",
    )
    assert (s["color_primaries"], s["color_transfer"], s["color_space"]) == (
        "bt2020",
        "smpte2084",
        "bt2020nc",
    )
    assert s["color_range"] == "tv" and int(s["nb_frames"]) == 6 and (s["width"], s["height"]) == (96, 64)
    light = next(d for d in s["side_data_list"] if "Content light" in d["side_data_type"])
    want = [H.light_levels(ar.linear_to_pq_bt2020(f)) for f in frames()]
    assert light["max_content"] == int(np.ceil(max(a for a, _ in want)))
    assert light["max_average"] == int(np.ceil(max(b for _, b in want)))
    data = path.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat") and b"mdcv" in data and b"clli" in data
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"], capture_output=True, check=True).stdout  # fmt: skip
    luma = np.frombuffer(raw, "<u2")[: 64 * 96].reshape(64, 96)
    assert abs(luma[25, 25] - (64 + 876 * float(H.pq_encode(np.float32(180))))) < 6 and luma[55, 80] == 64


@needs_x265
def test_hlg_film_needs_no_light_levels(tmp_path):
    path = ar.write_hdr_mp4(
        tmp_path / "a.mp4", (np.full((32, 32, 3), 0.5, "f4") for _ in range(3)), 24, "hlg"
    )
    s = probe(path, "stream=color_transfer,codec_tag_string:stream_side_data")
    assert (
        s["color_transfer"] == "arib-std-b67"
        and s["codec_tag_string"] == "hvc1"
        and "side_data_list" not in s
    )


@needs_x265
def test_film_rejects_bad_frames(tmp_path):
    out = tmp_path / "a.mp4"
    with pytest.raises(ValueError, match="no frames"):
        ar.write_hdr_mp4(out, [])
    with pytest.raises(ValueError, match="same size"):
        ar.write_hdr_mp4(out, [np.ones((8, 8, 3), "f4"), np.ones((8, 10, 3), "f4")])
    with pytest.raises(ValueError, match="even"):
        ar.write_hdr_mp4(out, [np.ones((9, 8, 3), "f4")])
    assert not out.exists()
