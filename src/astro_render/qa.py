"""Measure a finished picture and refuse neon colour, clipping, box edges and, if asked, stray text.

    from astro_render import check_render, measure_render
    result = measure_render("still.png")     # never raises for a failed check
    result.passed, result.neon_of_lit_pct, [f.code for f in result.failures]
    check_render("still.png")                # the same, but raises RenderCheckError

"Neon" means bright AND vivid as the eye sees it: OKLab lightness above 0.35 and chroma
above 0.08, in a pink, violet, blue, teal or green hue. Dark wine red and slate blue pass.
The limits are an editorial standard, not a law of colour. They were chosen by looking at
pictures of nebulae, and passing them does not make a picture good or accurate. Real blue light,
such as young stars in a spiral galaxy, can fail them. Pass your own RenderLimits there."""

from __future__ import annotations

import functools
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._color import LUMA, oklch


@dataclass(frozen=True)
class RenderLimits:
    """Percentages of the frame unless noted."""

    min_lightness: float = 0.35
    min_chroma: float = 0.08
    pink_violet: float = 0.5  # hue 285 to 5 degrees: violet, magenta, hot pink
    cyan_teal: float = 0.5  # 160 to 225
    electric_blue: float = 2.0  # 255 to 285
    acid_green: float = 0.5  # 130 to 160
    neon_of_lit: float = 5.0  # all of these, as a share of lit pixels, so black sky cannot hide them
    clipped: float = 0.1  # pixels with every channel at 254 or 255
    seam_levels: float = 1.5  # straight step a quarter of the longer side in length, in 8-bit levels


#: Longer side in pixels below which the seam check is not run. On nine public fields it raised no
#: false alarm in complete pictures at full size, but it did in pictures of 266 to 533 pixels, where
#: one filament can cross the four neighbouring blocks that have to agree.
MIN_SEAM_SIZE = 640

#: Hue ranges in degrees (OKLCh) for each hue family.
FAMILIES = dict(pink_violet=(285, 365), cyan_teal=(160, 225), electric_blue=(255, 285), acid_green=(130, 160))


@dataclass(frozen=True)
class Failure:
    """One failed check. code is stable and meant for programs; message is for people."""

    code: str  # a name in FAMILIES, or neon_of_lit, clipped, seam, text, text_unavailable
    value: float | None
    limit: float | None
    message: str


@dataclass(frozen=True)
class CheckResult:
    """Every number behind the verdict. Shares are percentages of the frame unless named otherwise."""

    passed: bool
    failures: tuple[Failure, ...]
    text_checked: bool  # False means that nobody looked for text, not that there is none
    text: tuple[tuple[str, float], ...]  # (text, score) pairs
    size: tuple[int, int]  # width, height
    lit_pct: float
    pink_violet_pct: float
    cyan_teal_pct: float
    electric_blue_pct: float
    acid_green_pct: float
    neon_of_lit_pct: float  # share of the lit pixels
    clipped_pct: float
    any_channel_clipped_pct: float
    seam_checked: bool  # False for pictures whose longer side is under MIN_SEAM_SIZE
    seam_levels: float
    seam_at: str

    @property
    def codes(self):
        """The codes of the failed checks, in order."""
        return tuple(f.code for f in self.failures)

    @property
    def messages(self):
        return tuple(f.message for f in self.failures)

    def to_dict(self):
        """Plain data for json.dumps."""
        return asdict(self)


class RenderCheckError(AssertionError):
    """Raised by check_render. ``result`` is the CheckResult."""

    def __init__(self, name, result):
        self.result = result
        super().__init__(f"{name}: " + "; ".join(result.messages))


def load_rgb(image):
    """8-bit RGB from a path, a Pillow image or an array.

    16-bit input is reduced to 8 bits and transparency is flattened onto black."""
    if isinstance(image, np.ndarray):
        a = image
    else:
        from PIL import Image

        im = image
        if not isinstance(im, Image.Image):
            with warnings.catch_warnings():  # finished masters are often above Pillow's size warning
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                im = Image.open(image)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
        a = np.asarray(im, np.uint16) if im.mode.startswith("I;16") else np.asarray(im.convert("RGB"))
    if a.dtype == np.uint16:
        a = (a >> 8).astype("u1")
    elif a.dtype.kind == "f":
        a = np.uint8(np.clip(a, 0, 1) * 255 + 0.5)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    return a[..., :3]


def _horizontal_seam(luma, need=4, off=7, wide=16):
    """The strongest straight horizontal step, as (levels, row).

    At the edge of a pasted box or a mosaic tile nearly every pixel jumps the same way at the
    same row, and the picture stays at its new level. The width is cut into blocks one
    sixteenth of the longer side. Each block scores the jump that 90% of its pixels exceed,
    both right at the row and between the ``wide`` rows on either side, so a filament that
    falls back again does not count. ``need`` neighbouring blocks must agree. The score a few
    rows away is taken off, which removes smooth slopes. Strong texture on both sides can
    still hide a faint step."""
    from scipy.ndimage import uniform_filter1d

    h, w = luma.shape
    blocks = 16 * w // max(h, w)
    if h < 4 * wide or blocks < need or w < blocks * 12:
        return 0.0, -1
    smooth = uniform_filter1d(luma, 7, axis=1)
    total = np.vstack([np.zeros((1, w)), np.cumsum(smooth, 0, dtype="f8")])
    y = np.arange(wide + 1, h - wide - 1)

    def jump(n):  # mean of n rows after y minus mean of n rows before it
        return ((total[y + 1 + n] - total[y + 1]) - (total[y] - total[y - n])) / n

    def low(steps):
        out = []
        for b in np.array_split(steps, blocks, 1):
            i, j = int(0.1 * b.shape[1]), int(0.9 * b.shape[1])
            part = np.partition(b, (i, j), 1)
            out.append((part[:, i], -part[:, j]))
        return np.moveaxis(np.array(out), 0, 1)  # sign, block, row

    near = np.maximum(low(jump(2)), 0)
    far = np.maximum(low(jump(wide)), 0)[..., off:-off]
    slope = np.maximum(near[..., 2 * off :], near[..., : -2 * off])
    v = np.minimum(np.maximum(near[..., off:-off] - slope, 0), far)
    run = np.max([v[:, i : i + need].min(1) for i in range(blocks - need + 1)], 0).max(0)
    k = int(run.argmax())
    return float(run[k]), int(y[k + off])


@functools.lru_cache(maxsize=1)
def _reader():
    try:
        from rapidocr import RapidOCR
    except ImportError:
        return None
    return RapidOCR(params={"Global.log_level": "error"})


def find_text(rgb8, min_score=0.6, min_chars=3):
    """Text read by OCR at 1600 px as [(text, score)], or None when no reader is installed.

    Short scraps are ignored, because stars often look like dots and dashes."""
    reader = _reader()
    if reader is None:
        return None
    from PIL import Image

    im = Image.fromarray(rgb8)
    k = 1600 / max(im.size)
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    found = reader(np.ascontiguousarray(np.asarray(im)[..., ::-1]))
    return [
        (t, round(float(q), 2))
        for t, q in zip(found.txts or (), found.scores or ())
        if float(q) >= min_score and sum(c.isalnum() for c in t) >= min_chars
    ]


def _shrink(a, longest=1600):
    from PIL import Image

    h, w = a.shape[:2]
    k = min(1.0, longest / max(h, w))
    if k == 1:
        return a, k
    size = (max(1, round(w * k)), max(1, round(h * k)))
    return np.asarray(Image.fromarray(a).resize(size, Image.BOX)), k


def measure_render(image, limits=RenderLimits(), check_text=False):
    """Measure a picture and return a CheckResult. Does not raise for a failed check.

    Text is not looked for unless check_text=True, and ``text_checked`` in the result says so.
    That needs the ``ocr`` extra. Asking for it without the extra gives a failure with the code
    ``text_unavailable``, because a check you asked for must not pass when it did not run."""
    a = load_rgb(image)
    h, w = a.shape[:2]
    small, k = _shrink(a)
    light, chroma, hue = oklch(small.astype("f4") / 255)
    lit = light > 0.30
    vivid = (light > limits.min_lightness) & (chroma > limits.min_chroma)
    families = {n: vivid & ((hue >= lo) & (hue < hi) | (hue + 360 < hi)) for n, (lo, hi) in FAMILIES.items()}
    share = {n: float(m.mean() * 100) for n, m in families.items()}
    neon = np.logical_or.reduce(list(families.values()))
    neon_of_lit = float(neon.sum() / max(lit.sum(), 1) * 100)
    clipped = float((a.min(-1) >= 254).mean() * 100)

    luma = small.astype("f4") @ LUMA
    seam_checked = max(h, w) >= MIN_SEAM_SIZE
    (rows, at_row), (cols, at_col) = (
        (_horizontal_seam(luma), _horizontal_seam(luma.T)) if seam_checked else ((0.0, 0), (0.0, 0))
    )
    seam = max(rows, cols)
    seam_at = f"row {at_row / k:.0f}" if rows >= cols else f"column {at_col / k:.0f}"
    text = find_text(a) if check_text else None

    bad = []

    def fail(code, value, limit, message):
        bad.append(Failure(code, value, limit, message))

    for n, v in share.items():
        limit = getattr(limits, n)
        if v > limit:
            fail(n, v, limit, f"{n.replace('_', ' ')} covers {v:.2f}% of the frame (limit {limit:g}%)")
    if neon_of_lit > limits.neon_of_lit and neon.mean() > 1e-4:
        limit = limits.neon_of_lit
        fail(
            "neon_of_lit",
            neon_of_lit,
            limit,
            f"{neon_of_lit:.1f}% of the lit pixels are neon (limit {limit:g}%)",
        )
    if clipped >= limits.clipped:
        limit = limits.clipped
        fail("clipped", clipped, limit, f"{clipped:.3f}% of pixels are clipped white (limit {limit:g}%)")
    if seam > limits.seam_levels:
        limit = limits.seam_levels
        fail(
            "seam",
            seam,
            limit,
            f"straight brightness step of {seam:.1f} levels at {seam_at} (limit {limit:g})",
        )
    if check_text and text is None:
        fail("text_unavailable", None, None, "text was not checked: install astro-render[ocr]")
    elif text:
        fail("text", float(len(text)), 0.0, "text found: " + ", ".join(repr(t) for t, _ in text))
    return CheckResult(
        passed=not bad,
        failures=tuple(bad),
        text_checked=text is not None,
        text=tuple(text or ()),
        size=(w, h),
        lit_pct=float(lit.mean() * 100),
        **{n + "_pct": v for n, v in share.items()},
        neon_of_lit_pct=neon_of_lit,
        clipped_pct=clipped,
        any_channel_clipped_pct=float((a.max(-1) >= 254).mean() * 100),
        seam_checked=seam_checked,
        seam_levels=float(seam),
        seam_at=seam_at if seam > 0 else "",
    )


def check_render(image, limits=RenderLimits(), check_text=False):
    """Like measure_render, but raises RenderCheckError when a check fails. Returns the CheckResult."""
    result = measure_render(image, limits, check_text)
    if not result.passed:
        name = Path(image).name if isinstance(image, (str, Path)) else "image"
        raise RenderCheckError(name, result)
    return result
