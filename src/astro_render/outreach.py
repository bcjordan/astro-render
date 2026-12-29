"""Optional, for outreach: films from telescope or model frames, a synthetic sound bed, and a checker.

Nothing else in the package needs this module. It wants ffmpeg and ffprobe on the path, which
pip cannot install, and the ``outreach`` extra for reading text in frames.

    from astro_render.outreach import compose_short, sequence_film, verify_video_deliverable
    sequence_film([f770w, f1280w, f2550w], "bands.mp4", kind="measured")
    compose_short("bands.mp4", "short.mp4", kind="measured", audio="wind", seed=3)
    verify_video_deliverable("short.mp4", contact_sheet="short.png")

Every function that writes a film needs ``kind``: "measured" for telescope data or
"simulated" for a model. The label is returned in the manifest entry and written into the
file's comment tag. This module does not render models; it takes frames you made elsewhere.

The sound is invented. It is not data and not a sonification, and the manifest says so."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from ._ffmpeg import probe
from ._ffmpeg import run as _run

W, H, FPS, SAMPLE_RATE = 1080, 1920, 30, 48000
KINDS = ("measured", "simulated")
MODES = ("pulsar", "shock", "wind")
AUDIO_LABEL = "synthetic accompaniment; not recorded, not derived from telescope data"
BETWEEN = "Frames between stills are cross-fades, not measurements."

_COLOUR = "-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv".split()
_TO_YUV = (
    "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+lanczos,format=yuv420p"
)


def _video_stream(path):
    return next(s for s in probe(path)["streams"] if s["codec_type"] == "video")


def _rate(stream):
    a, b = map(int, stream["r_frame_rate"].split("/"))
    return a / b


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_kind(kind):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")


def _encoder(crf, preset, maxrate, fps):
    buffer = f"{2 * int(maxrate[:-1])}M"
    return (
        *f"-c:v libx264 -profile:v high -preset {preset} -crf {crf}".split(),
        *f"-maxrate {maxrate} -bufsize {buffer} -aq-mode 3 -bf 2 -g {2 * fps}".split(),
        *_COLOUR,
    )


# --------------------------------------------------------------------------- picture
def feather_mask(box, size=(W, H), feather=(0.0, 0.16)):
    """Cosine fall-off from 1 inside ``box`` (x, y, w, h) to 0 on its rim and outside.

    feather is a share of the box width and height. By default only the top and bottom fade
    and the picture runs off the sides of the screen: a square faded on all four sides still
    reads as a box floating on black."""
    x, y, w, h = box

    def side(n, start, length, share):
        p = np.arange(n) - start
        if share <= 0 and start <= 0 and start + length >= n:
            return np.ones(n)
        d = np.minimum(p, length - 1 - p) - 1
        return 0.5 - 0.5 * np.cos(np.pi * np.clip(d / max(share * length, 1), 0, 1))

    rows, cols = side(size[1], y, h, feather[1]), side(size[0], x, w, feather[0])
    return np.outer(rows, cols).astype("f4")


def placement(src_w, src_h, fit="auto", size=(W, H), zoom=1.0):
    """Where a picture lands on the canvas: (width, height, x, y, visible box).

    "contain" shows the whole picture, "cover" fills the frame and crops, and "auto" covers
    only when that keeps at least 80% of the picture. zoom above 1 enlarges and crops."""
    w, h = size
    shapes = src_w / src_h, w / h
    if fit == "auto":
        fit = "cover" if min(shapes) / max(shapes) >= 0.8 else "contain"
    if fit not in ("cover", "contain"):
        raise ValueError("fit must be auto, cover or contain")
    k = (max if fit == "cover" else min)(w / src_w, h / src_h) * max(zoom, 1.0)
    a, b = round(src_w * k / 2) * 2, round(src_h * k / 2) * 2
    x, y = (w - a) // 2, (h - b) // 2
    return a, b, x, y, (max(x, 0), max(y, 0), min(a, w), min(b, h))


def _write_mask(path, mask):
    head = b"P5 %d %d 65535\n" % mask.shape[::-1]
    values = np.uint16(np.clip(mask, 0, 1) * 65535 + 0.5).astype(">u2")
    Path(path).write_bytes(head + values.tobytes())


def write_film(
    frames, dst, kind, fps=FPS, audio=None, base_hz=55.0, seed=0, crf=16, preset="slow",
    maxrate="28M", note=None,
):  # fmt: skip
    """Encode an iterable of height x width x 3 uint8 or uint16 arrays as H.264.

    Returns the manifest entry. Only one frame is held in memory at a time."""
    _check_kind(kind)
    dst = Path(dst)
    with tempfile.TemporaryDirectory() as t:
        silent, pipe, n, shape = Path(t) / "v.mp4", None, 0, None
        errors = open(Path(t) / "log", "w+b")
        for frame in frames:
            a = np.asarray(frame)
            if pipe is None:
                shape, depth = a.shape, "rgb48le" if a.dtype == np.uint16 else "rgb24"
                if a.ndim != 3 or a.shape[2] != 3 or a.shape[0] % 2 or a.shape[1] % 2:
                    raise ValueError("frames must be height x width x 3 with even sides")
                source = f"-f rawvideo -pix_fmt {depth} -s {shape[1]}x{shape[0]} -r {fps} -i -"
                pipe = subprocess.Popen(
                    ["ffmpeg", "-v", "error", "-y", *source.split(), "-vf", _TO_YUV]
                    + [*_encoder(crf, preset, maxrate, fps), str(silent)],
                    stdin=subprocess.PIPE,
                    stderr=errors,
                )
            if a.shape != shape:
                raise ValueError("all frames must have the same shape")
            pipe.stdin.write(np.ascontiguousarray(a).tobytes())
            n += 1
        if pipe is None:
            raise ValueError("no frames")
        pipe.stdin.close()
        if pipe.wait():
            errors.seek(0)
            raise RuntimeError("ffmpeg failed: " + errors.read().decode(errors="replace")[-600:])
        errors.close()
        sound = mux(silent, dst, audio, n / fps, base_hz, seed, label=kind)
    out = dict(
        file=dst.name, kind=kind, size=[shape[1], shape[0]], fps=fps, frames=n, seconds=n / fps,
        sha256=_sha256(dst), audio=sound,
    )  # fmt: skip
    return out | (dict(note=note) if note else {})


def sequence_film(stills, dst, kind, hold=1.2, dissolve=0.8, loop=False, fps=FPS, **encoder):
    """A film that steps through stills (wavelengths, dates, model times) with cross-fades.

    stills are display RGB arrays, uint8 or float in 0 to 1, all the same shape. The manifest
    entry records when each still is fully shown and says that the fades are not data."""
    stills = [np.asarray(s) for s in stills]
    if len(stills) < 2:
        raise ValueError("at least two stills are needed")
    stills = [s.astype("f4") / 255 if s.dtype == np.uint8 else s.astype("f4") for s in stills]
    if loop:
        stills.append(stills[0])
    n_hold, n_fade = max(round(hold * fps), 1), max(round(dissolve * fps), 1)

    def frames():
        for i, s in enumerate(stills):
            full = np.uint16(np.clip(s, 0, 1) * 65535 + 0.5)
            for _ in range(n_hold):
                yield full
            if i + 1 < len(stills):
                for j in range(n_fade):
                    u = (j + 1) / (n_fade + 1)
                    u = u * u * (3 - 2 * u)
                    mix = s * (1 - u) + stills[i + 1] * u
                    yield np.uint16(np.clip(mix, 0, 1) * 65535 + 0.5)

    entry = write_film(frames(), dst, kind, fps=fps, note=BETWEEN, **encoder)
    step = n_hold + n_fade
    entry["stills_shown_s"] = [
        [round(i * step / fps, 3), round((i * step + n_hold) / fps, 3)] for i in range(len(stills))
    ]
    return entry


def compose_short(
    src, dst, kind, size=(W, H), fit="auto", feather=(0.0, 0.16), zoom=1.0, audio=None,
    base_hz=55.0, seed=0, start=0.0, duration=None, crf=16, maxrate="26M", preset="slow", gain=1.0,
):  # fmt: skip
    """Place a film, or a still with ``duration``, on a black canvas; vertical by default.

    audio is None, a mode name, an (n, 2) array or a WAV path. Returns the manifest entry."""
    _check_kind(kind)
    src, dst = Path(src), Path(dst)
    v = _video_stream(src)
    still = v["codec_name"] in ("png", "mjpeg", "webp", "tiff")
    if still and not duration:
        raise ValueError("a still picture needs duration=seconds")
    available = 1e9 if still else float(v.get("duration") or probe(src)["format"]["duration"]) - start
    n = int(round(min(duration or available, available) * FPS))
    if n < 1:
        raise ValueError("nothing to encode: start is past the end of the film")
    w, h = size
    a, b, x, y, box = placement(v["width"], v["height"], fit, size, zoom)
    with tempfile.TemporaryDirectory() as t:
        mask, silent = Path(t) / "mask.pgm", Path(t) / "v.mp4"
        _write_mask(mask, feather_mask(box, size, feather) * gain)
        source = ("-loop", 1, "-framerate", FPS) if still else ("-ss", start)
        # 16-bit planes until the last step, so the long dark fall-off is dithered, not banded
        graph = (
            f"[0:v]fps={FPS},scale={a}:{b}:in_color_matrix=bt709:"
            "flags=lanczos+accurate_rnd+full_chroma_int,format=gbrp16le,"
            f"crop={min(a, w)}:{min(b, h)}:{max(-x, 0)}:{max(-y, 0)},"
            f"pad={w}:{h}:{max(x, 0)}:{max(y, 0)}:black,setsar=1[p];"
            "[1:v]format=gray16le,format=gbrp16le[m];"
            f"[p][m]blend=all_mode=multiply:shortest=1,{_TO_YUV}[o]"
        )
        _run(
            *"ffmpeg -v error -y".split(), *source, "-i", src,
            *f"-loop 1 -framerate {FPS} -i".split(), mask, "-filter_complex", graph,
            *f"-map [o] -frames:v {n} -r {FPS}".split(), *_encoder(crf, preset, maxrate, FPS),
            *"-map_metadata -1 -fflags +bitexact".split(), silent,
        )  # fmt: skip
        sound = mux(silent, dst, audio, n / FPS, base_hz, seed, label=kind)
    return dict(
        file=dst.name, source=src.name, kind=kind, size=[w, h], fps=FPS, frames=n, seconds=n / FPS,
        placement=dict(scaled=[a, b], box=list(box)), feather=list(feather), sha256=_sha256(dst),
        audio=sound,
    )  # fmt: skip


def join(parts, dst, dissolve=1.5, audio=None, base_hz=55.0, seed=0, crf=16, preset="slow",
         maxrate="28M"):  # fmt: skip
    """Dissolve films into one. parts is [(path, kind), ...]; the sound of the parts is dropped.

    The manifest entry carries a timeline, so a viewer can tell where data ends and a model
    begins. A dissolve between the two is labelled as a mixture, never as either."""
    paths, kinds = [p for p, _ in parts], [k for _, k in parts]
    for k in kinds:
        _check_kind(k)
    streams = [_video_stream(p) for p in paths]
    counts = [int(s["nb_frames"]) for s in streams]
    d = round(dissolve * FPS)
    if len({(s["width"], s["height"]) for s in streams}) != 1:
        raise ValueError("all parts must have the same size")
    if len(parts) < 2 or min(counts) <= 2 * d:
        raise ValueError("the dissolve is too long for the shortest part, or there is only one part")
    # equal frame timing first; without it xfade drops and repeats frames
    graph = [f"[{i}:v]settb=1/{FPS},setpts=N,fps={FPS}[p{i}]" for i in range(len(parts))]
    last, at, timeline = "p0", counts[0], []
    begin = 0
    for i in range(1, len(parts)):
        graph.append(
            f"[{last}][p{i}]xfade=transition=fade:duration={d / FPS:.6f}:offset={(at - d) / FPS:.6f}[x{i}]"
        )
        timeline.append((begin, at - d, kinds[i - 1]))
        mixed = kinds[i - 1] if kinds[i - 1] == kinds[i] else "mixture of measured and simulated"
        timeline.append((at - d, at, mixed))
        last, begin = f"x{i}", at
        at += counts[i] - d
    timeline.append((begin, at, kinds[-1]))
    merged = []
    for a, b, k in timeline:
        if merged and merged[-1]["kind"] == k:
            merged[-1]["end_s"] = round(b / FPS, 3)
        else:
            merged.append(dict(start_s=round(a / FPS, 3), end_s=round(b / FPS, 3), kind=k))
    label = "; ".join(f"{m['kind']} {m['start_s']:g}-{m['end_s']:g} s" for m in merged)
    with tempfile.TemporaryDirectory() as t:
        silent = Path(t) / "v.mp4"
        _run(
            *"ffmpeg -v error -y".split(), *[q for p in paths for q in ("-i", p)],
            "-filter_complex", ";".join(graph) + f";[{last}]{_TO_YUV}[o]",
            *f"-map [o] -frames:v {at} -r {FPS}".split(), *_encoder(crf, preset, maxrate, FPS),
            *"-map_metadata -1 -fflags +bitexact".split(), silent,
        )  # fmt: skip
        sound = mux(silent, dst, audio, at / FPS, base_hz, seed, label=label)
    return dict(
        file=Path(dst).name, frames=at, seconds=at / FPS, timeline=merged, sha256=_sha256(dst),
        audio=sound,
    )  # fmt: skip


# --------------------------------------------------------------------------- sound
def generate_harmonic_bed(duration_s, base_hz=55.0, mode="pulsar", seed=0, pulse_hz=1.5, hit_s=0.6):
    """Quiet stereo drone, float32 (n, 2) at 48 kHz, RMS near -19 dBFS, peak below -2 dBFS.

    Invented sound: label it with AUDIO_LABEL. "pulsar" adds a soft tick every 1 / pulse_hz
    seconds, "shock" one low swell at hit_s that slowly decays, "wind" filtered air."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if not duration_s > 0:
        raise ValueError("duration must be positive")
    if not 25 <= base_hz <= 220:
        raise ValueError("base_hz should be 25 to 220")
    tau = 6.2832
    n = int(round(duration_s * SAMPLE_RATE))
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng([seed, MODES.index(mode)])
    out = np.zeros((n, 2))
    swell = min(1.0, duration_s / 10)
    # open fifths and octaves: neither major nor minor
    voices = (
        (1, 0.40), (1.5, 0.36), (2, 0.32), (3, 0.22), (4, 0.12), (4.5, 0.07), (6, 0.05), (8, 0.025),
    )  # fmt: skip
    for ratio, level in voices:
        f, p = base_hz * ratio, rng.uniform(0, 6.28, 3)
        rate = rng.uniform(0.035, 0.11)
        for ch in (0, 1):
            breath = 0.62 + 0.36 * swell * np.sin(tau * rate * t + p[0] + ch * 1.1)
            drift = 0.5 * np.sin(tau * 0.13 * t + p[2])
            detune = 1 + (0.0009 if ch else -0.0009)
            out[:, ch] += level * breath * np.sin(tau * f * detune * t + p[1] + drift)
    freq = np.maximum(np.fft.rfftfreq(n, 1 / SAMPLE_RATE), 1)

    def air(centre, width):
        shape = np.exp(-0.5 * (np.log2(freq / centre) / width) ** 2)
        z = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
        return z / max(z.std(), 1e-9)

    if mode == "pulsar":
        u = np.mod(t, 1 / pulse_hz)
        envelope = np.exp(-u * 9) * (1 - np.exp(-u * 220))
        tone = np.sin(tau * base_hz * 4 * t) + 0.35 * np.sin(tau * base_hz * 8 * t)
        tick = envelope * tone
        out += 0.30 * np.c_[tick, np.roll(tick, int(0.011 * SAMPLE_RATE))]
    if mode == "shock":
        u = np.maximum(t - hit_s, 0)
        phase = tau * base_hz * (0.75 * u + 0.10 * (1 - np.exp(-3 * u)))
        low = np.sin(phase) * np.exp(-u / 1.8) * (1 - np.exp(-u * 12))
        out += 1.1 * low[:, None]
        for ch in (0, 1):
            out[:, ch] += 0.16 * air(260, 0.9) * np.exp(-u / 2.6) * (1 - np.exp(-u * 6))
    level, centre = (0.30, 420) if mode == "wind" else (0.05, 300)
    for ch in (0, 1):
        gust = 0.55 + 0.45 * np.sin(tau * t / max(duration_s, 7) * 2 + ch * 0.8 - 1.2)
        out[:, ch] += level * air(centre, 1.0) * gust
    k = min(1.4, duration_s / 4)
    e = np.clip(t / k, 0, 1) * np.clip((duration_s - t) / (1.3 * k), 0, 1)
    out *= (e * e * (3 - 2 * e))[:, None]
    out = np.tanh(out * 1.05)
    out *= 10 ** (-19 / 20) / max(np.sqrt((out**2).mean()), 1e-9)
    return (out * min(1, 0.78 / max(abs(out).max(), 1e-9))).astype("f4")


def write_wav(path, samples):
    """Write float samples (n, 2) in -1 to 1 as 16-bit stereo."""
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(np.int16(np.clip(samples, -1, 1) * 32767).tobytes())


def mux(video, dst, audio, seconds, base_hz=55.0, seed=0, label=None):
    """Copy the picture and add sound; returns the manifest entry for the sound.

    The sound is encoded alone first, because encoding both at once can end it early."""
    tail = [*"-movflags +faststart -map_metadata -1 -fflags +bitexact".split()]
    if label:
        tail += ["-metadata", f"comment={label}"]
    if audio is None:
        _run(*"ffmpeg -v error -y -i".split(), video, "-c", "copy", *tail, dst)
        return None
    with tempfile.TemporaryDirectory() as t:
        aac = Path(t) / "a.m4a"
        if isinstance(audio, (str, Path)) and str(audio) not in MODES:
            wav, entry = Path(audio), dict(kind="supplied file", file=Path(audio).name)
        else:
            wav, entry = Path(t) / "a.wav", dict(kind=AUDIO_LABEL)
            if isinstance(audio, str):
                write_wav(wav, generate_harmonic_bed(seconds, base_hz, audio, seed))
                entry |= dict(mode=audio, base_hz=base_hz, seed=seed)
            else:
                write_wav(wav, audio)
        codec = f"-af apad -t {seconds:.6f} -c:a aac -b:a 192k -ac 2 -ar {SAMPLE_RATE}".split()
        _run(*"ffmpeg -v error -y -i".split(), wav, *codec, aac)
        both = [*"ffmpeg -v error -y -i".split(), video, "-i", aac]
        _run(*both, *"-map 0:v -map 1:a -c copy".split(), *tail, dst)
    return entry


# --------------------------------------------------------------------------- checks
class DeliverableError(AssertionError):
    """Raised by verify_video_deliverable. ``report`` holds every measurement."""

    def __init__(self, name, report):
        self.report = report
        super().__init__(f"{name}: " + "; ".join(report["failures"]))


def faststart(path):
    """True when the index comes before the picture data, so playback starts at once."""
    with open(path, "rb") as f:
        pos, n = 0, Path(path).stat().st_size
        while pos + 8 <= n:
            f.seek(pos)
            q = f.read(16)
            size, kind = int.from_bytes(q[:4], "big"), q[4:8]
            if kind in (b"moov", b"mdat"):
                return kind == b"moov"
            if size == 1:
                size = int.from_bytes(q[8:16], "big")
            if size < 8:
                return False
            pos += size
    return False


def _frame_times(path):
    cmd = "ffprobe -v error -select_streams v -show_entries packet=pts_time -of csv=p=0".split()
    return np.sort([float(x.strip(",")) for x in _run(*cmd, path).stdout.decode().split()])


def _decode(path, w, h):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v"]
    cmd += "-vf scale=in_color_matrix=bt709 -f rawvideo -pix_fmt rgb24 -".split()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as r:
        while len(b := r.stdout.read(w * h * 3)) == w * h * 3:
            yield np.frombuffer(b, "u1").reshape(h, w, 3)


def _check_sound(path, stream, seconds, need, report):
    length = float(stream.get("duration", 0))
    found = (stream["codec_name"], stream["channels"], stream["sample_rate"])
    need(
        found == ("aac", 2, str(SAMPLE_RATE)),
        f"sound is {found[0]}, {found[1]} channels, {found[2]} Hz",
    )
    need(abs(length - seconds) < 0.06, f"sound lasts {length:.2f} s, picture {seconds:.2f} s")
    raw = _run(*"ffmpeg -v error -i".split(), path, *"-map 0:a -f f32le -".split()).stdout
    x = np.frombuffer(raw, "f4")
    peak, rms = (float(20 * np.log10(max(q, 1e-9))) for q in (abs(x).max(), np.sqrt((x**2).mean())))
    report |= dict(audio_peak_dbfs=round(peak, 2), audio_rms_dbfs=round(rms, 2))
    need(peak <= -1, f"sound peaks at {peak:.1f} dBFS (limit -1)")
    need(rms > -45, "sound is silent")


def _check_motion(change, skip, fps, allowed, need):
    """Cuts, one-frame flashes and repeats, from frame-to-frame differences in 8-bit levels.

    A flash differs from both neighbours while those two match each other. Steps below 1.5
    levels are ignored: they are usually keyframe refreshes."""

    def meant(i):
        return any(abs((i + 1) / fps - t) < 0.1 for t in allowed)

    e = np.r_[change[1], change, change[-2]]
    jump = change > np.maximum(6 * np.maximum(e[:-2], e[2:]), 1.5)
    jump = [i for i in np.where(jump)[0] if not meant(i)]
    flash = np.minimum(change[:-1], change[1:]) > np.maximum(3 * skip, 1.5)
    flash = [i for i in np.where(flash)[0] if not meant(i)]
    around = np.minimum(change[:-2], change[2:])
    still = np.where((change[1:-1] < 0.02 * around) & (around > 0.15))[0]
    for name, found, offset in (
        ("sudden jump", jump, 1),
        ("one-frame flash", flash, 1),
        ("repeated frame", still, 2),
    ):
        if len(found):
            need(False, f"{name} at {(found[0] + offset) / fps:.2f} s")


def verify_video_deliverable(
    path, contact_sheet=None, size=(W, H), fps=FPS, seconds=None, sound=True, black_rim="ends",
    frames=6, colour=True, check_text=False, strict=True, allow_jumps=(),
):  # fmt: skip
    """Decode every frame and check the file; raises DeliverableError or returns the report.

    black_rim: "ends" wants true black along top and bottom, "all" on every side, None skips it.
    colour runs measure_render on the contact-sheet frames only, and check_text also looks for
    text there. allow_jumps lists times in
    seconds of cuts or flashes that are meant to be there. strict=False never raises for a
    failed check, and the failures are in the report."""
    path = Path(path)
    info, bad = probe(path), []

    def need(ok, message):
        if not ok:
            bad.append(message)

    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    report = dict(
        file=path.name,
        bytes=path.stat().st_size,
        label=info["format"].get("tags", {}).get("comment"),
    )
    need(len(video) == 1, f"{len(video)} video streams")
    need(len(audio) == int(sound), f"{len(audio)} audio streams, expected {int(sound)}")
    if not video:
        raise DeliverableError(path.name, report | dict(failures=bad, passed=False))
    v = video[0]
    w, h, rate = v["width"], v["height"], _rate(v)
    need((w, h) == tuple(size), f"size {w}x{h}, expected {size[0]}x{size[1]}")
    need(abs(rate - fps) < 1e-6, f"{rate:g} frames per second, expected {fps}")
    codec = f"{v['codec_name']} {v['pix_fmt']}"
    need(codec == "h264 yuv420p", f"{codec}, expected h264 yuv420p")
    tags = f"{v.get('color_space')} {v.get('color_range')}"
    need(tags == "bt709 tv", f"colour tags {tags}, expected bt709 tv")
    need(faststart(path), "the index is at the end of the file, so playback cannot start at once")
    decoder = _run(*"ffmpeg -v error -i".split(), path, *"-map 0 -f null -".split())
    complaint = decoder.stderr.decode().strip()
    need(not complaint, "decoder complained: " + complaint[:200])
    times = _frame_times(path)
    n = len(times)
    length = n / rate
    report |= dict(frames=n, seconds=length)
    even = n < 2 or abs(np.diff(times) - 1 / rate).max() < 2e-3
    need(even, "frames are not evenly spaced")
    if seconds:
        need(abs(length - seconds) <= 1.01 / rate, f"{length:.3f} s long, expected {seconds:.3f} s")
    if audio:
        _check_sound(path, audio[0], length, need, report)

    sampled = np.linspace(0, n - 1, frames + 2).round().astype(int)[1:-1]
    wanted = set(sampled.tolist()) if n > frames + 2 else set(range(n))
    keep, means, change, skip = {}, [], [], []
    previous = before = None
    rim = seen = 0
    for q in _decode(path, w, h):
        cells = q[: h // 6 * 6, : w // 6 * 6, 1].reshape(h // 6, 6, w // 6, 6)
        small = cells.mean((1, 3), dtype="f4")
        means.append(float(small.mean()))
        edges = [q[0], q[-1]] + ([q[:, 0], q[:, -1]] if black_rim == "all" else [])
        rim = max(rim, *(int(e.max()) for e in edges))
        if previous is not None:
            change.append(float(abs(small - previous).mean()))
        if before is not None:
            skip.append(float(abs(small - before).mean()))
        before, previous = previous, small
        if seen in wanted:
            keep[seen] = q
        seen += 1
    need(seen == n, f"{seen} frames decoded, {n} in the file")
    if not means:
        raise DeliverableError(path.name, report | dict(failures=bad, passed=False))
    means, change, skip = np.array(means), np.array(change), np.array(skip)
    margin = len(means) // 10
    middle = means[margin : max(len(means) - margin, 1)]
    report |= dict(
        darkest_mean=round(float(middle.min()), 2),
        rim_max=rim,
        largest_frame_change=round(float(change.max()), 3) if len(change) else 0,
        median_frame_change=round(float(np.median(change)), 3) if len(change) else 0,
    )
    need(middle.min() > 0.5, f"blank frame near {(int(middle.argmin()) + margin) / rate:.2f} s")
    if black_rim:
        need(rim <= 1, f"the rim of the frame reaches level {rim}; it should be black")
    if len(change) > 8:
        _check_motion(change, skip, rate, allow_jumps, need)
    report["text_checked"] = False
    if colour:
        from .qa import measure_render

        report["check"] = {}
        for i, q in keep.items():
            g = measure_render(q, check_text=check_text)
            at = f"{i / rate:.2f} s"
            report["check"][at] = g.to_dict()
            report["text_checked"] = g.text_checked
            bad += [f"at {at}, {m}" for m in g.messages]
    if contact_sheet:
        contact(list(keep.values()), contact_sheet)
        report["contact_sheet"] = Path(contact_sheet).name
        report["contact_frames"] = [int(i) for i in keep]
    report |= dict(failures=bad, passed=not bad)
    if bad and strict:
        raise DeliverableError(path.name, report)
    return report


def contact(frames, out, width=2160, gap=6):
    """Frames side by side on dark grey, so that a black frame edge stays visible."""
    from PIL import Image

    h, w = frames[0].shape[:2]
    cols = len(frames) if h > w else 3
    tw = (width - gap * (cols + 1)) // cols
    th = tw * h // w
    rows = -(-len(frames) // cols)
    sheet = Image.new("RGB", (width, rows * (th + gap) + gap), (38, 38, 38))
    for i, f in enumerate(frames):
        at = gap + i % cols * (tw + gap), gap + i // cols * (th + gap)
        sheet.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), at)
    sheet.save(out)
    return out
