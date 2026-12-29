"""HDR stills and films from linear light: PQ (HDR10) or HLG, with BT.2020 primaries.

    import astro_render as ar
    light = ar.auto_grade(bands, linear=True)            # 1.0 is display white, highlights go above it
    ar.write_hdr_png("still.png", light)                 # 16 bits, tagged BT.2020 / PQ
    ar.write_hdr_mp4("film.mp4", frames, fps=24)         # frames: any iterable of such pictures

Linear light of 1.0 is diffuse white and is shown at diffuse_white_nits. Brighter values keep their own
brightness up to a soft shoulder that approaches peak_nits and never reaches it. How far highlights open
is a choice for display, not a measurement of the brightness of the object.

Films need ffmpeg with libx265. An HDR10 film carries MaxCLL and MaxFALL as CTA-861.3 defines them, from
the largest of R, G and B per pixel. They are measured from the frames, so frames go to a temporary file
first and the encoder starts when both numbers are known."""

from __future__ import annotations

import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np

from ._color import LUMA, dot3, matmul3, namespace, to_display

__all__ = [
    "hdr_to_sdr",
    "hlg_decode",
    "hlg_encode",
    "light_levels",
    "linear_to_hlg_bt2020",
    "linear_to_pq_bt2020",
    "pq_decode",
    "pq_encode",
    "write_hdr_mp4",
    "write_hdr_png",
]

# ITU-R BT.2087: linear Rec.709 to linear Rec.2020, both with a D65 white
_TO_2020 = np.array(
    [[0.6274039, 0.3292830, 0.0433131], [0.0690973, 0.9195404, 0.0113623], [0.0163914, 0.0880133, 0.8955953]]
)
_TO_709 = np.linalg.inv(_TO_2020)
_LUMA_2020 = (0.2627, 0.6780, 0.0593)
# SMPTE ST 2084
_M1, _M2, _C1, _C2, _C3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
# ITU-R BT.2100 hybrid log-gamma, for a display of 1000 nits
_A, _B, _C, _GAMMA, _HLG_PEAK = 0.17883277, 0.28466892, 0.55991073, 1.2, 1000.0
# mastering display: P3 primaries and a D65 white, in steps of 0.00002
_P3 = dict(G=(13250, 34500), B=(7500, 3000), R=(34000, 16000), WP=(15635, 16450))
_TRANSFER = dict(pq=16, hlg=18)  # code points of ITU-T H.273


# --------------------------------------------------------------------------- transfer functions
def pq_encode(nits):
    """Luminance in cd/m2 to the PQ signal, 0 to 1. No light gives exactly no signal."""
    xp = namespace(nits)
    y = xp.clip(nits, 0, 10000).astype("f8") / 10000
    p = y**_M1
    return xp.where(y > 0, ((_C1 + _C2 * p) / (1 + _C3 * p)) ** _M2, 0).astype("f4")


def pq_decode(signal):
    """PQ signal, 0 to 1, to luminance in cd/m2."""
    xp = namespace(signal)
    p = xp.clip(signal, 0, 1).astype("f8") ** (1 / _M2)
    return (10000 * (xp.maximum(p - _C1, 0) / (_C2 - _C3 * p)) ** (1 / _M1)).astype("f4")


def hlg_encode(nits):
    """H x W x 3 light in cd/m2 with BT.2020 primaries to the HLG signal, for a display of 1000 nits."""
    xp = namespace(nits)
    x = xp.clip(nits / _HLG_PEAK, 0, 1).astype("f8")
    y = dot3(x, _LUMA_2020)[..., None]
    scene = x * xp.maximum(y, 1e-12) ** ((1 - _GAMMA) / _GAMMA)
    scene = scene / xp.maximum(
        scene.max(-1, keepdims=True), 1
    )  # a pure blue ends below 1000 nits; keep its hue
    high = _A * xp.log(xp.maximum(12 * scene - _B, 1e-9)) + _C
    return xp.clip(xp.where(scene <= 1 / 12, xp.sqrt(3 * scene), high), 0, 1).astype("f4")


def hlg_decode(signal):
    """HLG signal, H x W x 3, to light in cd/m2 on a display of 1000 nits."""
    xp = namespace(signal)
    s = xp.clip(signal, 0, 1).astype("f8")
    scene = xp.where(s <= 0.5, s * s / 3, (xp.exp((s - _C) / _A) + _B) / 12)
    y = dot3(scene, _LUMA_2020)[..., None]
    return (_HLG_PEAK * scene * xp.maximum(y, 1e-12) ** (_GAMMA - 1)).astype("f4")


def _nits(light, white, peak, knee):
    """Linear Rec.709 light to cd/m2 in BT.2020. One factor per pixel bends highlights, so hue stays."""
    xp = namespace(light)
    light = xp.nan_to_num(xp.asarray(light, "f4"), nan=0.0, posinf=1e6, neginf=0.0)
    if light.ndim != 3 or light.shape[-1] != 3:
        raise ValueError("expected a height x width x 3 array of linear light")
    if not 0 < white <= peak <= 10000:
        raise ValueError("diffuse_white_nits must lie between 0 and peak_nits, and peak_nits below 10000")
    nits = xp.maximum(matmul3(light, _TO_2020), 0) * white
    top = nits.max(-1, keepdims=True)
    start = knee * peak
    over = xp.maximum(top - start, 0) / (peak - start)
    return nits * xp.where(over > 0, (start + (peak - start) * over / (1 + over)) / xp.maximum(top, 1e-9), 1)


def linear_to_pq_bt2020(light, diffuse_white_nits=180.0, peak_nits=1000.0, knee=0.35):
    """Linear Rec.709 light, where 1 is diffuse white, to a PQ signal with BT.2020 primaries, 0 to 1.

    Nothing changes below knee * peak_nits. Above it the curve bends toward peak_nits."""
    return pq_encode(_nits(light, diffuse_white_nits, peak_nits, knee))


def linear_to_hlg_bt2020(light, diffuse_white_nits=203.0, peak_nits=1000.0, knee=0.35):
    """The same as linear_to_pq_bt2020 for hybrid log-gamma. White at 203 nits gives a signal of 0.75."""
    if peak_nits > _HLG_PEAK:
        raise ValueError("HLG is written for a display of 1000 nits; peak_nits cannot be higher")
    return hlg_encode(_nits(light, diffuse_white_nits, peak_nits, knee))


def _signal(picture, transfer, given, white, peak):
    if transfer not in _TRANSFER:
        raise ValueError("transfer must be pq or hlg")
    if given not in ("linear", "encoded"):
        raise ValueError("signal must be linear or encoded")
    if given == "encoded":
        return picture
    if transfer == "pq":
        return linear_to_pq_bt2020(picture, white or 180.0, peak)
    return linear_to_hlg_bt2020(picture, white or 203.0, peak)


def hdr_to_sdr(signal, transfer="pq", diffuse_white_nits=180.0, headroom=1.0):
    """Preview of an HDR signal on an ordinary screen: sRGB display values, 0 to 1.

    Highlights bend softly just above diffuse white. A larger headroom darkens the picture instead, to
    show what is inside them."""
    xp = namespace(signal)
    nits = pq_decode(signal) if transfer == "pq" else hlg_decode(signal)
    light = xp.maximum(matmul3(nits, _TO_709), 0) / (diffuse_white_nits * headroom)
    top = light.max(-1, keepdims=True)
    over = xp.maximum(top - 0.75, 0) / 0.25
    held = xp.where(over > 0, (0.75 + 0.25 * over / (1 + over)) / xp.maximum(top, 1e-9), 1)
    return to_display(light * held).astype("f4")


def light_levels(signal, transfer="pq"):
    """(brightest pixel, average of the picture) in cd/m2, both of the largest of R, G and B."""
    top = pq_decode(signal.max(-1)) if transfer == "pq" else hlg_decode(signal).max(-1)
    return float(top.max()), float(top.mean())


def open_highlights(light, picture):
    """Linear light for HDR from scene light and its finished picture.

    Below display white it equals the picture. The brightness that the tone curve pressed together above
    a luminance of 1 opens again, gently at first."""
    from ._color import to_linear

    xp = namespace(light)
    over = xp.maximum(dot3(light, LUMA) - 1, 0)
    return (to_linear(picture) * (1 + over * over / (over + 2.5))[..., None]).astype("f4")


# --------------------------------------------------------------------------- stills
def _numpy(a):
    return a if isinstance(a, np.ndarray) else a.get()


def write_hdr_png(
    path, light, transfer="pq", *, signal="linear", diffuse_white_nits=None, peak_nits=1000.0, origin="upper",
    provenance=None, wcs=None,
):  # fmt: skip
    """Write a 16-bit PNG in PQ or HLG with BT.2020 primaries; returns the path.

    light is linear Rec.709 light, or a finished signal with signal="encoded". Diffuse white is 180
    nits in PQ and 203 in HLG unless you say otherwise. A cICP chunk names the colour space, and PQ files
    also hold the mastering display and the measured light levels. origin, provenance and wcs are as in
    write_png(). A viewer that does not know cICP shows the picture pale and flat."""
    from ._metadata import chunk, png_chunks

    if origin not in ("upper", "lower"):
        raise ValueError("origin must be upper or lower")
    s = _numpy(_signal(light, transfer, signal, diffuse_white_nits, peak_nits))
    s = s[::-1] if origin == "lower" else s
    a = np.round(np.clip(s, 0, 1) * 65535).astype(">u2")
    h, w = a.shape[:2]
    rows = np.frombuffer(a.tobytes(), "u1").reshape(h, -1)
    up = rows.copy()
    up[1:] -= rows[:-1]  # PNG filter 2: difference from the row above
    body = np.concatenate([np.full((h, 1), 2, "u1"), up], 1)
    tags = chunk(b"cICP", bytes((9, _TRANSFER[transfer], 0, 1)))
    if transfer == "pq":
        most, mean = light_levels(s)
        tags += chunk(
            b"mDCV", struct.pack(">8HII", *_P3["R"], *_P3["G"], *_P3["B"], *_P3["WP"], 10_000_000, 1)
        )
        tags += chunk(b"cLLI", struct.pack(">II", round(most * 10000), round(mean * 10000)))
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
        + tags
        + png_chunks(provenance, wcs)
        + chunk(b"IDAT", zlib.compress(body.tobytes(), 6))
        + chunk(b"IEND", b"")
    )
    return Path(path)


# --------------------------------------------------------------------------- films
def _yuv420p10(signal, seed):
    """BT.2020 RGB signal to planar 10-bit 4:2:0 bytes in limited range.

    Chroma sits on the top left luma sample. One level of dither hides steps in smooth skies, and exact
    black stays at code 64."""
    xp = namespace(signal)
    h, w = signal.shape[:2]
    if h % 2 or w % 2:
        raise ValueError("a film needs an even width and height")
    r, b = signal[..., 0], signal[..., 2]
    y = dot3(signal, _LUMA_2020)
    noise = xp.random.default_rng(seed).random((2, h, w), dtype="f4") - 0.5
    luma = xp.where(y > 0, 64 + 876 * y + noise[0], 64)

    def half(c):
        c = xp.pad(c, 1, mode="edge")
        c = c[1:-1, :-2] * 0.25 + c[1:-1, 1:-1] * 0.5 + c[1:-1, 2:] * 0.25
        c = xp.pad(c, ((1, 1), (0, 0)), mode="edge")
        return (c[:-2] * 0.25 + c[1:-1] * 0.5 + c[2:] * 0.25)[::2, ::2]

    out = [luma.ravel()]
    for k, c in enumerate(((b - y) / 1.8814, (r - y) / 1.4746)):
        c = half(c)
        out.append(xp.where(c != 0, 512 + 896 * c + noise[1, k::2, ::2] * 0.9, 512).ravel())
    return _numpy(xp.clip(xp.concatenate(out) + 0.5, 4, 1019).astype("<u2")).tobytes()


def _box(name, body):
    return struct.pack(">I", 8 + len(body)) + name + body


def _boxes(data, at, end):
    """(start, end, name, header length) of every MP4 box in a range."""
    while at < end:
        size, name = struct.unpack(">I4s", data[at : at + 8])
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", data[at + 8 : at + 16])[0], 16
        size = size or end - at
        yield at, at + size, name, head
        at += size


def _add_light_levels(path, most, mean):
    """Write the mdcv and clli boxes into the video track. The index must be the last box of the file."""
    data = path.read_bytes()
    display = struct.pack(">8HII", *_P3["G"], *_P3["B"], *_P3["R"], *_P3["WP"], 10_000_000, 1)
    extra = _box(b"mdcv", display) + _box(b"clli", struct.pack(">HH", most, mean))

    def grow(buf, route):
        for a, b, name, head in _boxes(buf, 0, len(buf)):
            if name != route[0]:
                continue
            old = buf[a:b]
            if len(route) == 1:
                new = old if b"mdcv" in old and b"clli" in old else old + extra
            else:
                head += 8 if name == b"stsd" else 0
                inner = grow(old[head:], route[1:])
                if inner is None:
                    continue
                new = old[:head] + inner
            return buf[:a] + struct.pack(">I", len(new)) + new[4:] + buf[b:]
        return None

    start = next(a for a, _, name, _ in _boxes(data, 0, len(data)) if name == b"moov")
    index = grow(data[start:], [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"hvc1"])
    if index is None:
        raise RuntimeError("the film holds no hvc1 track")
    path.write_bytes(data[:start] + index)


def write_hdr_mp4(
    path, frames, fps=24, transfer="pq", *, signal="linear", diffuse_white_nits=None, peak_nits=1000.0, crf=16,
    preset="slow",
):  # fmt: skip
    """Encode a 10-bit HEVC film with BT.2020 primaries; returns the path. Needs ffmpeg with libx265.

    frames is any iterable of height x width x 3 pictures of one size, in linear Rec.709 light, or as a
    finished signal with signal="encoded". transfer="pq" makes HDR10, with the mastering display and the
    measured MaxCLL and MaxFALL in the stream and in the container. transfer="hlg" needs no such numbers and
    also plays on older screens. Diffuse white is 180 nits in PQ and 203 in HLG unless you say otherwise.

    The file is tagged hvc1, so browsers and phones that know HEVC play it. Offer an 8-bit film beside it."""
    from ._ffmpeg import run

    path = Path(path)
    most = mean = 0.0
    size = None
    with tempfile.TemporaryDirectory() as folder:
        raw, plain = Path(folder) / "frames.yuv", Path(folder) / "plain.mp4"
        with open(raw, "wb") as f:
            for i, frame in enumerate(frames):
                s = _signal(frame, transfer, signal, diffuse_white_nits, peak_nits)
                if size not in (None, s.shape):
                    raise ValueError("all frames must have the same size")
                size = s.shape
                a, b = light_levels(s, transfer)
                most, mean = max(most, a), max(mean, b)
                f.write(_yuv420p10(s, i))
        if size is None:
            raise ValueError("no frames")
        most, mean = int(np.ceil(most)), int(np.ceil(mean))
        curve = dict(pq="smpte2084", hlg="arib-std-b67")[transfer]
        params = f"repeat-headers=1:colorprim=bt2020:transfer={curve}:colormatrix=bt2020nc:range=limited:chromaloc=2:aq-mode=3:log-level=error"
        if transfer == "pq":
            display = "".join(f"{k}({v[0]},{v[1]})" for k, v in _P3.items()) + "L(10000000,1)"
            params += f":hdr10=1:hdr10-opt=1:master-display={display}:max-cll={most},{mean}"
        colour = [
            "-color_range",
            "tv",
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            curve,
        ]
        try:
            run(
                *"ffmpeg -v error -y -f rawvideo -pix_fmt yuv420p10le".split(), "-s", f"{size[1]}x{size[0]}",
                "-r", fps, "-i", raw, "-c:v", "libx265", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p10le",
                "-profile:v", "main10", "-tag:v", "hvc1", *colour, "-chroma_sample_location", "topleft",
                "-x265-params", params, "-an", plain,
            )  # fmt: skip
        except RuntimeError as e:
            if "libx265" in str(e):
                raise RuntimeError("this ffmpeg has no libx265 encoder, which HDR films need") from None
            raise
        if transfer == "pq":
            _add_light_levels(plain, most, mean)
        run(
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            plain,
            "-c",
            "copy",
            "-tag:v",
            "hvc1",
            "-movflags",
            "+faststart",
            path,
        )
    return path
