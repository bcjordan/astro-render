"""HDR stills and films from linear light: PQ (HDR10) or HLG, with BT.2020 primaries.

    import astro_render as ar
    light = ar.auto_grade(bands, linear=True)            # 1.0 is display white, highlights go above it
    ar.write_hdr_png("still.png", light)                 # 16 bits, tagged BT.2020 / PQ
    ar.write_hdr_mp4("film.mp4", frames, fps=24)         # frames: any iterable of such pictures

Linear light of 1.0 is diffuse white and is shown at diffuse_white_nits. Brighter values keep their own
brightness up to a soft shoulder that approaches peak_nits and never reaches it. How far highlights open
is a choice for display, not a measurement of the brightness of the object.

Films stream 10-bit frames to FFmpeg. HDR10 light levels use the brightest channel
per pixel and are inserted after the final frame, without staging raw video."""

from __future__ import annotations

import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import _stbn
from ._color import LUMA, dot3, matmul3, namespace, peak3, to_display
from ._filters import pointwise

__all__ = [
    "hdr_to_sdr",
    "hlg_decode",
    "hlg_encode",
    "light_levels",
    "linear_to_hlg_bt2020",
    "linear_to_pq_bt2020",
    "pq_decode",
    "pq_encode",
    "verify_hdr_stream",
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
def _check_bits(bits):
    if bits is not None and (not isinstance(bits, (int, np.integer)) or bits not in (10, 16)):
        raise ValueError("PQ codes require 10 or 16 bits")
    return None if bits is None else int(bits)


def pq_encode(nits, *, bits=None):
    """Luminance in cd/m2 to the PQ signal, 0 to 1. No light gives exactly no signal.

    Set bits to 10 or 16 for full-range uint16 codes rounded directly from
    the transfer function, avoiding a second rounding through float32.
    """
    bits = _check_bits(bits)
    xp = namespace(nits)
    if xp is not np and nits.dtype == np.float32:
        from . import _cuda

        return _cuda.pq_encode(nits, bits)
    y = xp.clip(nits, 0, 10000).astype("f8") / 10000
    p = y**_M1
    signal = xp.where(y > 0, ((_C1 + _C2 * p) / (1 + _C3 * p)) ** _M2, 0)
    if bits is not None:
        return xp.rint(signal * (2**bits - 1)).astype("u2")
    return signal.astype("f4")


def pq_decode(signal):
    """PQ signal, 0 to 1, to luminance in cd/m2."""
    xp = namespace(signal)
    if xp is not np and signal.dtype == np.float32:
        from . import _cuda

        return _cuda.pq_decode(signal)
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


def _check_light(light, white, peak):
    if light.ndim != 3 or light.shape[-1] != 3:
        raise ValueError("expected a height x width x 3 array of linear light")
    if not 0 < white <= peak <= 10000:
        raise ValueError("diffuse_white_nits must lie between 0 and peak_nits, and peak_nits below 10000")


def _nits(light, white, peak, knee):
    """Linear Rec.709 light to cd/m2 in BT.2020. One factor per pixel bends highlights, so hue stays."""
    xp = namespace(light)
    light = xp.nan_to_num(xp.asarray(light, "f4"), nan=0.0, posinf=1e6, neginf=0.0)
    _check_light(light, white, peak)
    nits = xp.maximum(matmul3(light, _TO_2020), 0) * white
    top = peak3(nits)
    start = knee * peak
    over = xp.maximum(top - start, 0) / (peak - start)
    return nits * xp.where(over > 0, (start + (peak - start) * over / (1 + over)) / xp.maximum(top, 1e-9), 1)


@pointwise
def linear_to_pq_bt2020(light, diffuse_white_nits=180.0, peak_nits=1000.0, knee=0.35, *, bits=None):
    """Linear Rec.709 light, where 1 is diffuse white, to a PQ signal with BT.2020 primaries, 0 to 1.

    Nothing changes below knee * peak_nits. Above it the curve bends toward peak_nits.
    As in pq_encode, bits=10 or bits=16 gives full-range integer codes."""
    if namespace(light) is not np:
        from . import _cuda

        _check_light(light, diffuse_white_nits, peak_nits)
        bits = _check_bits(bits)
        return _cuda.linear_to_pq(light.astype("f4", copy=False), diffuse_white_nits, peak_nits, knee, bits)
    return pq_encode(_nits(light, diffuse_white_nits, peak_nits, knee), bits=bits)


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
    top = pq_decode(peak3(signal)[..., 0]) if transfer == "pq" else hlg_decode(signal).max(-1)
    return float(top.max()), float(top.mean(dtype="f8"))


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
    nits in PQ and 203 in HLG unless you say otherwise. A cICP chunk names the color space, and PQ files
    also hold the mastering display and the measured light levels. origin, provenance and wcs are as in
    write_png(). A viewer that does not know cICP shows the picture pale and flat."""
    from ._metadata import chunk, compress_rows, png_chunks

    if origin not in ("upper", "lower"):
        raise ValueError("origin must be upper or lower")
    s = _signal(light, transfer, signal, diffuse_white_nits, peak_nits)
    s = s[::-1] if origin == "lower" else s
    xp = namespace(s)
    a = np.ascontiguousarray(_numpy(xp.round(xp.clip(s, 0, 1) * 65535).astype("u2")), dtype=">u2")
    h, w = a.shape[:2]
    rows = a.view("u1").reshape(h, -1)
    body = np.empty((h, rows.shape[1] + 1), "u1")
    body[:, 0], body[0, 1:] = 2, rows[0]
    np.subtract(rows[1:], rows[:-1], out=body[1:, 1:])  # PNG Up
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
        + chunk(b"IDAT", compress_rows(body))
        + chunk(b"IEND", b"")
    )
    return Path(path)


# --------------------------------------------------------------------------- films
def _yuv420p10(signal, seed, *, buffer=False, p010=False):
    """BT.2020 RGB signal to planar 10-bit 4:2:0 bytes in limited range.

    Chroma sits on the top left luma sample. One level of dither hides steps in smooth skies, and exact
    black stays at code 64."""
    xp = namespace(signal)
    h, w = signal.shape[:2]
    if h % 2 or w % 2:
        raise ValueError("a film needs an even width and height")
    if (
        xp is not np
        and signal.dtype == np.float32
        and signal.shape == (h, w, 3)
        and h
        and w
        and isinstance(seed, (int, np.integer))
        and seed >= 0
    ):
        from . import _cuda

        return _cuda.pack(signal, seed, p010=p010)
    r, b = signal[..., 0], signal[..., 2]
    y = dot3(signal, _LUMA_2020)
    noise = xp.asarray(_stbn.plane(seed, h, w))
    luma = xp.where(y > 0, 64 + 876 * y + noise, 64)

    def half(c):
        # Only the even samples survive decimation. The last input sample is always odd.
        c = xp.pad(c, ((0, 0), (1, 0)), mode="edge")
        c = c[:, :-2:2] * 0.25 + c[:, 1::2] * 0.5 + c[:, 2::2] * 0.25
        c = xp.pad(c, ((1, 0), (0, 0)), mode="edge")
        return c[:-2:2] * 0.25 + c[1::2] * 0.5 + c[2::2] * 0.25

    out = [luma.ravel()]
    for k, c in enumerate(((b - y) / 1.8814, (r - y) / 1.4746)):
        c = half(c)
        out.append(
            xp.where(
                c != 0,
                512 + 896 * c + xp.asarray(_stbn.plane(int(seed) + 21 * (k + 1), h // 2, w // 2)) * 0.9,
                512,
            ).ravel()
        )
    if p010:
        out = [out[0], xp.stack(out[1:], axis=1).ravel()]
    packed = _numpy(xp.clip(xp.concatenate(out) + 0.5, 4, 1019).astype("<u2"))
    if p010:
        packed <<= 6
    return memoryview(packed).cast("B") if buffer else packed.tobytes()


def _frame420(picture, transfer, signal, white, peak, seed, host=None, *, p010=False):
    """Pack a film frame and measure its brightest channel after encoding."""
    if transfer == "pq" and signal == "linear" and namespace(picture) is not np:
        from . import _cuda

        white = white or 180.0
        _check_light(picture, white, peak)
        h, w = picture.shape[:2]
        if h % 2 or w % 2:
            raise ValueError("a film needs an even width and height")
        if h and w:
            return _cuda.pack(
                picture.astype("f4", copy=False),
                seed,
                white=white,
                peak=peak,
                levels=True,
                host=host,
                p010=p010,
            )
    s = _signal(picture, transfer, signal, white, peak)
    if (
        s.ndim != 3
        or s.shape[-1] != 3
        or not s.shape[0]
        or not s.shape[1]
        or s.shape[0] % 2
        or s.shape[1] % 2
    ):
        raise ValueError("expected nonempty even height and width and 3 channels")
    if transfer == "pq" and namespace(s) is not np and s.dtype == np.float32:
        from . import _cuda

        return _cuda.pack(s, seed, levels=True, host=host, p010=p010)
    return _yuv420p10(s, seed, buffer=True, p010=p010), light_levels(s, transfer)


def _encoder_args(codec, encoder, transfer, preset, crf):
    hevc = codec == "hevc"
    curve = "smpte2084" if transfer == "pq" else "arib-std-b67"
    if encoder.endswith("_nvenc"):
        speed = {"slow": "p6", "medium": "p4", "fast": "p2"}.get(preset, preset)
        options = [
            "-preset",
            speed,
            "-rc",
            "vbr",
            "-cq",
            crf,
            "-b:v",
            "0",
            "-pix_fmt",
            "p010le",
            "-spatial-aq",
            "1",
            "-aq-strength",
            "10",
            "-temporal-aq",
            "1",
            "-rc-lookahead",
            "32",
        ]
    elif hevc:
        params = f"colorprim=bt2020:transfer={curve}:colormatrix=bt2020nc:range=limited:chromaloc=2:aq-mode=3:log-level=error"
        if transfer == "pq":
            params += ":hdr10-opt=1"
        options = ["-preset", preset, "-crf", crf, "-x265-params", params]
    else:
        speed = {"slow": 4, "medium": 6, "fast": 9}.get(preset, preset)
        # Older SVT builds ignore the newer variance boost option.
        options = [
            "-preset",
            speed,
            "-crf",
            crf,
            "-svtav1-params",
            "lp=4:aq-mode=2:enable-variance-boost=1:film-grain=0",
        ]
    if hevc:
        options += ["-profile:v", "main10"]
        bsf = "hevc_metadata=colour_primaries=9:video_full_range_flag=0:chroma_sample_loc_type=2"
    else:
        bsf = "av1_metadata=color_primaries=9:color_range=tv:chroma_sample_position=2"
    bsf += f":transfer_characteristics={_TRANSFER[transfer]}:matrix_coefficients=9"
    return list(
        map(
            str,
            [
                "-an",
                "-c:v",
                encoder,
                *options,
                "-tag:v",
                "hvc1" if hevc else "av01",
                "-color_range",
                "tv",
                "-colorspace",
                "bt2020nc",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                curve,
                "-chroma_sample_location",
                "topleft",
                "-bsf:v",
                bsf,
            ],
        )
    )


def _choose_encoder(codec, encoder, transfer, preset, crf, size, fps):
    from ._ffmpeg import run

    software = "libx265" if codec == "hevc" else "libsvtav1"
    hardware = codec + "_nvenc"
    if encoder not in ("auto", software, hardware):
        raise ValueError(f"encoder must be auto, {software} or {hardware}")
    if encoder == "auto":
        # Listing an encoder doesn't mean the driver can open it. Test the
        # requested dimensions and options before consuming a one-shot iterable.
        try:
            run(
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=s={size}:r={fps}",
                "-frames:v",
                "1",
                *_encoder_args(codec, hardware, transfer, preset, crf),
                "-f",
                "null",
                "-",
            )
            encoder = hardware
        except RuntimeError:
            encoder = software
    return _encoder_args(codec, encoder, transfer, preset, crf)


def _stream(command, frames, shape, transfer, signal, white, peak, host, p010):
    most = mean = 0.0
    broken = None
    # Never leave an unread stderr pipe that can deadlock a long encode.
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        except FileNotFoundError:
            raise RuntimeError("ffmpeg was not found. Install ffmpeg.") from None
        with process:
            try:
                with process.stdin as pipe:
                    for i, frame in enumerate(frames):
                        if np.shape(frame) != shape:
                            raise ValueError("all frames must have the same size")
                        data, (a, b) = _frame420(frame, transfer, signal, white, peak, i, host, p010=p010)
                        most, mean = max(most, a), max(mean, b)
                        pipe.write(data)
            except BrokenPipeError as exc:
                broken = exc
            except BaseException:
                process.kill()
                raise
        if process.returncode:
            errors.seek(max(0, errors.tell() - 1200))
            raise RuntimeError("ffmpeg failed: " + errors.read().decode(errors="replace"))
    if broken is not None:
        raise broken
    return int(np.ceil(most)), int(np.ceil(mean))


def write_hdr_mp4(
    path,
    frames,
    fps=24,
    transfer="pq",
    *,
    signal="linear",
    diffuse_white_nits=None,
    peak_nits=1000.0,
    crf=16,
    preset="slow",
    codec="hevc",
    encoder="auto",
):
    """Stream 10-bit BT.2020 video to FFmpeg, returning the completed MP4 path.

    Accepts a single pass over even-sized H x W x 3 linear Rec.709 frames or
    encoded BT.2020 frames (signal="encoded"). PQ uses 180 nits for white and
    HLG uses 203 by default. Choose codec="hevc" or "av1". Auto probes NVENC
    before using libx265 or libsvtav1. Specify an encoder to require it.

    Only compressed video is staged. After the last PQ frame, insert measured
    light levels and mastering data in each keyframe and the fast-start index.
    """
    from ._hdr_mp4 import finish

    if codec not in ("hevc", "av1"):
        raise ValueError("codec must be hevc or av1")
    if transfer not in _TRANSFER:
        raise ValueError("transfer must be pq or hlg")
    frames = iter(frames)
    try:
        first = next(frames)
    except StopIteration:
        raise ValueError("no frames") from None
    shape = np.shape(first)
    if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) <= 0:
        raise ValueError("expected a height x width x 3 array")
    h, w = shape[:2]
    if h % 2 or w % 2:
        raise ValueError("a film needs an even width and height")
    host = None
    if transfer == "pq" and namespace(first) is not np:
        from . import _cuda

        host = _cuda.pinned_frame(3 * h * w)
    size = f"{w}x{h}"
    options = _choose_encoder(codec, encoder, transfer, preset, crf, size, fps)
    p010 = "p010le" in options

    def stream_frames(initial):
        yield initial
        del initial
        yield from frames

    stream = stream_frames(first)
    del first
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        plain = Path(folder) / "compressed.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "p010le" if p010 else "yuv420p10le",
            "-s",
            size,
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            *options,
        ]
        if transfer == "hlg":
            cmd += ["-movflags", "+faststart"]
        most, mean = _stream(
            [*cmd, plain],
            stream,
            shape,
            transfer,
            signal,
            diffuse_white_nits,
            peak_nits,
            host,
            p010,
        )
        if transfer == "pq":
            display = struct.pack(">8HII", *_P3["G"], *_P3["B"], *_P3["R"], *_P3["WP"], 10_000_000, 1)
            final = Path(folder) / "tagged.mp4"
            with plain.open("rb") as src, final.open("wb") as dst:
                finish(src, dst, codec, display, struct.pack(">HH", most, mean))
        else:
            final = plain
        final.replace(path)
    return path


def _ssim_y(x, y):
    """Mean luma SSIM over complete, nonoverlapping 8 by 8 windows."""
    xp = namespace(x)
    h, w = x.shape

    def blocks(a):
        return a[: h // 8 * 8, : w // 8 * 8].astype("f8").reshape(h // 8, 8, w // 8, 8)

    a, b = blocks(x), blocks(y)

    def mean(v):
        return xp.mean(v, axis=(1, 3))

    u, v = mean(a), mean(b)
    c1, c2 = (0.01 * 1023) ** 2, (0.03 * 1023) ** 2
    contrast = (2 * (mean(a * b) - u * v) + c2) / (mean(a * a) - u * u + mean(b * b) - v * v + c2)
    return float((((2 * u * v + c1) / (u * u + v * v + c1)) * contrast).mean())


def verify_hdr_stream(
    path,
    frames=None,
    transfer="pq",
    *,
    signal="linear",
    diffuse_white_nits=None,
    peak_nits=1000.0,
    check_levels=True,
):
    """Validate tags and decode every frame, raising ValueError on mismatches.

    Supply the original RGB iterable for luma PSNR (1023 peak), 8x8 SSIM,
    and a banding diagnostic. Over dark horizontal and vertical spans of
    eight pixels, count how often a 2 to 8 code change becomes completely
    flat at its endpoints. The fraction is None without eligible spans.
    Set check_levels=False only when comparing to a different master.
    """
    from ._ffmpeg import probe
    from ._hdr_mp4 import inspect_metadata

    if transfer not in _TRANSFER:
        raise ValueError("transfer must be pq or hlg")
    streams = [s for s in probe(path)["streams"] if s["codec_type"] == "video"]
    if len(streams) != 1:
        raise ValueError("expected one video stream")
    s = streams[0]
    codec = s["codec_name"]
    if codec not in ("av1", "hevc"):
        raise ValueError("expected HEVC or AV1")
    expected = dict(
        codec_tag_string="hvc1" if codec == "hevc" else "av01",
        color_transfer="smpte2084" if transfer == "pq" else "arib-std-b67",
        color_range="tv",
        color_space="bt2020nc",
        color_primaries="bt2020",
        pix_fmt="yuv420p10le",
    )
    for key, value in expected.items():
        if s.get(key) != value:
            raise ValueError(f"expected {key}={value}, got {s.get(key)}")
    display = struct.pack(">8HII", *_P3["G"], *_P3["B"], *_P3["R"], *_P3["WP"], 10_000_000, 1)
    levels = inspect_metadata(path, codec, display, transfer == "pq")
    if levels:
        side = {e["side_data_type"]: e for e in s.get("side_data_list", [])}
        cll = side.get("Content light level metadata")
        if cll and (cll["max_content"], cll["max_average"]) != levels:
            raise ValueError("inconsistent FFmpeg content light data")
    h, w = s["height"], s["width"]
    result = dict(codec=codec, width=w, height=h, levels=levels, **expected)
    refs = iter(frames) if frames is not None else None
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
        "-pix_fmt",
        "yuv420p10le",
        "-f",
        "rawvideo",
        "-",
    ]
    count = eligible = lost = 0
    ss = error = most = mean = 0.0
    limit = (
        float(pq_encode(np.float32(50)))
        if transfer == "pq"
        else float(hlg_encode(np.full((1, 1, 3), 50.0))[0, 0, 0])
    )
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            while raw := proc.stdout.read(h * w * 3):
                if len(raw) != h * w * 3:
                    raise ValueError("short decoded frame")
                count += 1
                if refs is None:
                    continue
                frame = next(refs, None)
                if frame is None or np.shape(frame) != (h, w, 3):
                    raise ValueError("reference frame count or size mismatch")
                rgb = _signal(frame, transfer, signal, diffuse_white_nits, peak_nits)
                xp = namespace(rgb)
                if levels and check_levels:
                    a, b = light_levels(rgb, transfer)
                    most, mean = max(most, a), max(mean, b)
                x = 64 + 876 * dot3(rgb, _LUMA_2020)
                y = xp.asarray(np.frombuffer(raw, "<u2", h * w).reshape(h, w), dtype="f4")
                error += float(xp.mean((x - y) ** 2, dtype="f8"))
                ss += _ssim_y(x, y)
                for r, d in ((x, y), (x.T, y.T)):
                    change = xp.abs(r[:, 8:] - r[:, :-8])
                    dark = (r >= 64) & (r <= 64 + 876 * limit)
                    mask = dark[:, 8:] & dark[:, :-8] & (change >= 2) & (change <= 8)
                    eligible += int(mask.sum())
                    lost += int((mask & (d[:, 8:] == d[:, :-8])).sum())
        except BaseException:
            proc.kill()
            raise
    if proc.returncode or not count or count != int(s.get("nb_frames", count)):
        raise ValueError("failed to decode all frames")
    result.update(frames=count)
    if refs is not None:
        if next(refs, None) is not None:
            raise ValueError("reference frame count mismatch")
        if levels and check_levels and levels != (int(np.ceil(most)), int(np.ceil(mean))):
            raise ValueError("measured MaxCLL or MaxFALL differs from stream")
        result.update(
            PSNR_Y=float(10 * np.log10(1023**2 * count / error)) if error else float("inf"),
            SSIM=ss / count,
            dark_spans=eligible,
            dark_flat_fraction=lost / eligible if eligible else None,
        )
    return result
