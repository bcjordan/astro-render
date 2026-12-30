"""CuPy kernels for device-resident pictures. Imported only for CuPy inputs."""

from functools import cache, lru_cache
from threading import Lock

import cupy as cp
import numpy as np

from . import _color

# Keep the rounding between operations used by the NumPy reference, especially in
# the AgX polynomial and the near-neutral colors in OKLab.
_OPTIONS = ("--fmad=false",)


def _matrix(name, rows):
    """Build the device transform from the same coefficients as the CPU."""
    dots = []
    for row in rows:
        dots.append(" + ".join(f"{float(v):.17e}f * p.{c}" for c, v in zip("xyz", row)))
    return f"__device__ float3 {name}(float3 p) {{ return make_float3({', '.join(dots)}); }}\n"


@cache
def _preamble():
    from .grade import _AGX_IN, _AGX_OUT, CEILING
    from .hdr import _TO_2020

    return (
        f"#define CEILING {CEILING}f\n"
        + _matrix("to_cones", _color._RGB_TO_LMS)
        + _matrix("to_lab", _color._LMS_TO_LAB)
        + _matrix("from_lab", _color._LAB_TO_LMS)
        + _matrix("from_cones", _color._LMS_TO_RGB)
        + _matrix("agx_in", _AGX_IN)
        + _matrix("agx_out", _AGX_OUT)
        + _matrix("to_2020", _TO_2020)
        + r"""
__device__ float unit(float x) { return fminf(fmaxf(x, 0.f), 1.f); }
__device__ float display(float x) {
    return x <= .0031308f ? x * 12.92f : 1.055f * powf(x, 1.f/2.4f) - .055f;
}
__device__ float linear(float x) {
    return x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f);
}
__device__ float ramp(float x) { x = unit(x); return x*x*(3.f - 2.f*x); }
__device__ float agx_curve(float v) {
    float x = unit((log2f(fmaxf(v, 1.e-10f)) + 12.47393f) / 16.5f);
    return (((((15.5f*x-40.14f)*x+31.96f)*x-6.868f)*x+.4298f)*x+.1191f)*x-.00232f;
}
__device__ float finite_light(float x) {
    return isfinite(x) ? x : (x > 0 ? 1.e6f : 0.f);
}
"""
    )


@cache
def _rgb_kernel(name, params, body):
    # CUDA fmaxf ignores NaNs. The standalone tone and chroma transforms
    # propagate a missing channel to the entire pixel, like NumPy maximum.
    body += """
    if (isnan(r) || isnan(g) || isnan(b)) red = green = blue = __int_as_float(0x7fc00000);
    """
    return cp.ElementwiseKernel(
        "float32 r, float32 g, float32 b, " + params,
        "float32 red, float32 green, float32 blue",
        body,
        "render_" + name,
        preamble=_preamble(),
        options=_OPTIONS,
    )


def _rgb(image, name, params, body, *args):
    out = cp.empty(image.shape, "f4")
    _rgb_kernel(name, params, body)(
        image[..., 0], image[..., 1], image[..., 2], *args, out[..., 0], out[..., 1], out[..., 2]
    )
    return out


_RATIO_BODY = """
        float x[3] = {fmaxf(0.f,r)*gain, fmaxf(0.f,g)*gain, fmaxf(0.f,b)*gain};
        float y = .2126f*x[0] + .7152f*x[1] + .0722f*x[2];
        float l = top*tanhf(powf(asinhf(soft*y)/denom, gamma)/top);
        float want = l*l*l;
        float dim = fmaxf(1.f - l/.5f, 0.f);
        float k = want / fmaxf(y, 1.e-12f);
        for (int c=0; c<3; c++)
            x[c] = fmaxf(want + (x[c]*k - want)*(1.f+shadow*(dim*dim)), 0.f);
        y = .2126f*x[0] + .7152f*x[1] + .0722f*x[2];
        k = want / fmaxf(y, 1.e-12f);
        for (int c=0; c<3; c++) x[c] *= k;
        float peak = fmaxf(x[0], fmaxf(x[1], x[2]));
        if (peak > 1.f) {
            k = (1.f-want) / fmaxf(peak-want, 1.e-6f);
            for (int c=0; c<3; c++) x[c] = want+(x[c]-want)*k;
        }
        red = display(x[0])*CEILING; green = display(x[1])*CEILING; blue = display(x[2])*CEILING;
        """


def ratio(rgb, exposure, softening, gamma, shadow, top):
    return _rgb(
        rgb,
        "ratio",
        "float32 gain, float32 soft, float32 denom, float32 gamma, float32 shadow, float32 top",
        _RATIO_BODY,
        2.0**exposure,
        softening,
        np.arcsinh(softening),
        gamma,
        shadow,
        top,
    )


_LUPTON_BODY = """
    float x = fmaxf(0.f,r*gain), y = fmaxf(0.f,g*gain), z = fmaxf(0.f,b*gain);
    float mean = (x+y+z)/3.f;
    double k = asinhf(mean*scale)*slope/fmaxf(mean,1.e-20f);
    double peak = fmax(1., fmax(x*k, fmax(y*k, z*k)));
    red = x*k/peak*ceiling; green = y*k/peak*ceiling; blue = z*k/peak*ceiling;
    if (isnan(r) || isnan(g) || isnan(b)) red = green = blue = __int_as_float(0x7fc00000);
    """


_lupton = cp.ElementwiseKernel(
    "float32 r, float32 g, float32 b, float32 gain, float32 scale, float64 slope, float64 ceiling",
    "float64 red, float64 green, float64 blue",
    _LUPTON_BODY,
    "render_lupton",
    options=_OPTIONS,
)


def lupton(rgb, exposure, stretch, q):
    from .grade import CEILING

    out = cp.empty(rgb.shape, "f8")
    _lupton(
        rgb[..., 0],
        rgb[..., 1],
        rgb[..., 2],
        2.0**exposure,
        q / stretch,
        0.1 / np.arcsinh(0.1 * q),
        CEILING,
        out[..., 0],
        out[..., 1],
        out[..., 2],
    )
    return out


_AGX_BODY = """
        float3 v = agx_in(make_float3(fmaxf(r*gain,0.f), fmaxf(g*gain,0.f), fmaxf(b*gain,0.f)));
        float x = agx_curve(v.x), y = agx_curve(v.y), z = agx_curve(v.z);
        float grey = .2126f*x + .7152f*y + .0722f*z;
        v = agx_out(make_float3(fmaxf(grey + (x-grey)*sat, 0.f), fmaxf(grey + (y-grey)*sat, 0.f),
                                fmaxf(grey + (z-grey)*sat, 0.f)));
        red = unit(v.x)*CEILING; green = unit(v.y)*CEILING; blue = unit(v.z)*CEILING;
        """


def agx(rgb, exposure, saturation):
    return _rgb(
        rgb,
        "agx",
        "float32 gain, float32 sat",
        _AGX_BODY,
        2.0**exposure,
        saturation,
    )


_fold_log = cp.ElementwiseKernel(
    "raw float32 rgb, int32 h, int32 w",
    "float32 log_y",
    """
    int y = 2 * (i / w), x = 2 * (i % w);
    int p = 3 * ((y < h ? y : 2*h-1-y)*w + (x < w ? x : 2*w-1-x));
    log_y = logf(.25f*rgb[p] + .60f*rgb[p+1] + .15f*rgb[p+2] + .03f);
    """,
    "render_fold_log",
    options=_OPTIONS,
)


@lru_cache(maxsize=16)
def _filter_axis(device, n, sigmas):
    from ._filters import gaussian_responses

    response = gaussian_responses(n, sigmas)
    a, b = response[:, :n], response[:, :0:-1]
    phase = np.pi * np.arange(n) / n
    table = np.column_stack((np.cos(phase), np.sin(phase), (a + b).T * 0.5, (a - b).T * 0.5))
    return cp.asarray(table.astype("f4"), blocking=True)


# Order each axis as the even samples followed by the odd samples in reverse.
# For its FFT F, the real and imaginary parts of exp(-i*pi*k/(2*n))*F[k]
# give the cosine modes k and n-k (up to a sign). Filtering both and undoing
# the phase gives A*F[k] + B*exp(i*pi*k/n)*F[-k], with A,B the half-sum
# and half-difference of their responses. Apply this identity in both axes.
# The two missing bins of the real FFT are conjugates of the two loaded bins.
_filter_spectrum = cp.ElementwiseKernel(
    "raw complex64 freq, raw float32 rows, raw float32 cols, raw float32 weights, "
    "int32 h, int32 pitch, int32 count",
    "complex64 out",
    """
    int y = i / pitch, x = i % pitch;
    int r = y*(2+2*count), c = x*(2+2*count);
    complex<float> py(rows[r], rows[r+1]), px(cols[c], cols[c+1]);
    float aa = 0, ab = 0, ba = 0, bb = 0;
    for (int j=0; j<count; ++j) {
        float ay = rows[r+2+j], by = rows[r+2+count+j];
        float ax = cols[c+2+j], bx = cols[c+2+count+j], w = weights[j];
        aa += w*(1.f-ay*ax);
        ab -= w*ay*bx;
        ba -= w*by*ax;
        bb -= w*by*bx;
    }
    complex<float> f = freq[i], g = freq[(y ? h-y : 0)*pitch+x];
    out = aa*f + ab*px*conj(g) + ba*py*g + bb*px*py*conj(f);
    """,
    "render_filter_spectrum",
)


_apply_contrast = cp.ElementwiseKernel(
    "float32 r, float32 g, float32 b, raw float32 detail, int32 h, int32 w, float32 amount",
    "float32 red, float32 green, float32 blue",
    """
    int y = i / w, x = i % w;
    int p = (y%2 ? h-1-y/2 : y/2)*w + (x%2 ? w-1-x/2 : x/2);
    float k = expf(fminf(.75f, fmaxf(-.9f, amount*detail[p])));
    red = r*k; green = g*k; blue = b*k;
    """,
    "render_apply_contrast",
)


def local_contrast(rgb, amount, sigmas, weights):
    """All scales of reflected local contrast in one real FFT and its inverse."""
    h, w = rgb.shape[:2]
    log = _fold_log(rgb, h, w, size=h * w).reshape(h, w)
    if not bool(cp.isfinite(log).all()):
        return None
    freq = cp.fft.rfft2(log)
    rows, cols = (_filter_axis(rgb.device.id, n, sigmas) for n in (h, w))
    filtered = _filter_spectrum(
        freq, rows, cols, cp.asarray(weights, "f4"), h, freq.shape[1], len(weights), size=freq.size
    )
    detail = cp.fft.irfft2(filtered.reshape(freq.shape), (h, w))
    out = cp.empty(rgb.shape, "f4")
    _apply_contrast(
        rgb[..., 0],
        rgb[..., 1],
        rgb[..., 2],
        detail,
        h,
        w,
        amount,
        out[..., 0],
        out[..., 1],
        out[..., 2],
    )
    return out


def filmic(rgb, exposure, gamma, saturation, floor):
    return _rgb(
        rgb,
        "filmic",
        "float32 gain, float32 inv, float32 sat, float32 fr, float32 fg, float32 fb",
        """
        float x[3] = {fmaxf(r*gain,0.f), fmaxf(g*gain,0.f), fmaxf(b*gain,0.f)};
        float grey = .25f*x[0] + .6f*x[1] + .15f*x[2];
        for (int c=0; c<3; c++) x[c] = fmaxf(grey+(x[c]-grey)*sat, 0.f);
        float peak = fmaxf(x[0], fmaxf(x[1],x[2])) + 1.e-6f;
        for (int c=0; c<3; c++)
            x[c] = .5f*x[c]*(1.f-expf(-1.25f*peak))/peak + .5f*(1.f-expf(-1.25f*x[c]));
        float warm = powf(unit((peak-1.4f)/2.8f), 1.3f);
        float ivory = fmaxf(x[0], fmaxf(x[1],x[2]));
        float tint[3] = {1.f, .955f, .86f}, base[3] = {fr, fg, fb};
        for (int c=0; c<3; c++) {
            float y = x[c] + (ivory*tint[c]-x[c])*warm*.65f;
            x[c] = base[c] + (1.f-base[c])*powf(unit(y), inv)*CEILING;
        }
        red = x[0]; green = x[1]; blue = x[2];
        """,
        2.0**exposure,
        1 / gamma,
        saturation,
        *(np.float32(floor) / 255),
    )


_RESTRAIN_BODY = """
        float3 v = to_cones(make_float3(linear(r), linear(g), linear(b)));
        v = to_lab(make_float3(cbrtf(v.x), cbrtf(v.y), cbrtf(v.z)));
        float chroma = hypotf(v.y,v.z) + 1.e-7f;
        float hue = atan2f(v.z,v.y) * 57.29577951308232f;
        if (hue < 0.f) hue += 360.f;
        float warm = ramp((hue-12.f)/20.f)*(1.f-ramp((hue-98.f)/24.f));
        float cap = limit + (warm_limit-limit)*warm;
        float k = cap*tanhf(chroma/cap)/chroma;
        v = from_lab(make_float3(v.x,v.y*k,v.z*k));
        v = from_cones(make_float3(v.x*v.x*v.x, v.y*v.y*v.y, v.z*v.z*v.z));
        red = fminf(display(fmaxf(v.x,0.f)), CEILING);
        green = fminf(display(fmaxf(v.y,0.f)), CEILING);
        blue = fminf(display(fmaxf(v.z,0.f)), CEILING);
        """


def restrain(rgb, limit, warm_limit):
    return _rgb(
        rgb,
        "restrain",
        "float32 limit, float32 warm_limit",
        _RESTRAIN_BODY,
        limit,
        warm_limit,
    )


@cache
def _pq_table(device, inverse=False):
    """Four Chebyshev samples per interval for the forward or inverse transfer."""
    from .hdr import _C1, _C2, _C3, _M1, _M2

    # For encoding the high 8 mantissa bits select an interval, the low 15
    # give the exact abscissa. Store the coefficients in increasing degree.
    if inverse:
        knots = np.linspace(0, 1, 8193)
    else:
        left = np.arange((127 - 32) * 256, (127 + 14) * 256 + 1, dtype="u4")
        knots = (left << 15).view("f4").astype("f8")
    t = np.polynomial.chebyshev.chebpts1(4) * 0.5
    x = knots[:-1, None] + np.diff(knots)[:, None] * (t + 0.5)
    if inverse:
        p = x ** (1 / _M2)
        y = 10000 * (np.maximum(p - _C1, 0) / (_C2 - _C3 * p)) ** (1 / _M1)
    else:
        p = (x / 10000) ** _M1
        y = ((_C1 + _C2 * p) / (1 + _C3 * p)) ** _M2
    coefficients = y @ np.linalg.inv(np.vander(t, increasing=True)).T
    return cp.asarray(coefficients.ravel(), blocking=True)


_PQ = r"""
__device__ double interpolate(const double *table, int i, double t) {
    double4 c = ((const double4 *)table)[i];
    return fma(t, fma(t, fma(t, c.w, c.z), c.y), c.x);
}
// Use the analytic expression close to a float rounding boundary.
__device__ bool resolved(double s) {
    // All table results are normal positive float values. Conversion drops
    // 29 mantissa bits. Resolve values within 1/4096 ulp of the halfway mark.
    int tail = __double2loint(s) & ((1<<29)-1);
    return abs(tail - (1<<28)) > (1<<17);
}
__device__ double pq(float nits, const double *table) {
    unsigned bits = __float_as_uint(nits);
    if (!bits || bits > 0x7f800000U) return 0.f;
    if (nits >= 10000.f) return 1.f;
    if (nits >= 0x1p-32f) {
        double t = (int(bits & 32767)-16384)*0x1p-15;
        double s = interpolate(table, (bits >> 15) - (127-32)*256, t);
        if (resolved(s)) return s;
    }
    // CuPy flushes subnormal float inputs to zero in arithmetic instructions.
    double x = bits < 0x800000U ? bits * 0x1p-149 : (double)nits;
    double p = pow(x / 10000., 2610./16384.);
    return pow((3424./4096. + (2413./128.)*p) / (1. + (2392./128.)*p), 2523./32.);
}
__device__ float inverse_pq(float signal, const double *table) {
    if (signal <= 0.f) return 0.f;
    if (signal >= 1.f) return 10000.f;
    if (signal >= .015625f) {
        float x = signal * 8192.f;
        double nits = interpolate(table, (int)x, (x - (int)x) - .5f);
        if (resolved(nits)) return (float)nits;
    }
    if (isnan(signal)) return signal;
    double p = pow((double)signal, 32./2523.);
    return (float)(10000.*pow(fmax(p-3424./4096.,0.)/(2413./128.-2392./128.*p), 16384./2610.));
}
__device__ double3 encode(float r, float g, float b, float white, float start, float span,
                         const double *table) {
    float3 n = to_2020(make_float3(finite_light(r), finite_light(g), finite_light(b)));
    n.x = fmaxf(n.x,0.f)*white; n.y = fmaxf(n.y,0.f)*white; n.z = fmaxf(n.z,0.f)*white;
    float top = fmaxf(n.x, fmaxf(n.y, n.z));
    float over = fmaxf(top-start,0.f)/span;
    float k = over > 0.f ? (start + span*over/(1.f+over))/fmaxf(top,1.e-9f) : 1.f;
    return make_double3(pq(n.x*k,table), pq(n.y*k,table), pq(n.z*k,table));
}
"""


@cache
def _pq_kernel(mode, bits=None):
    dtype = "uint16" if bits else "float32"

    def quantize(value):
        return f"__double2uint_rn(({value}) * {2**bits - 1}.)" if bits else value

    if mode == "rgb":
        inputs = "float32 r, float32 g, float32 b, float32 white, float32 start, float32 span"
        outputs = f"{dtype} red, {dtype} green, {dtype} blue"
        body = "double3 p = encode(r,g,b,white,start,span,&table[0]);"
        body += f"red = {quantize('p.x')}; green = {quantize('p.y')}; blue = {quantize('p.z')};"
    elif mode == "inverse":
        inputs, outputs = "float32 signal", "float32 out"
        body = "out = inverse_pq(signal,&table[0]);"
    else:
        inputs, outputs = "float32 nits", f"{dtype} out"
        body = f"out = {quantize('pq(nits,&table[0])')};"
    return cp.ElementwiseKernel(
        inputs + ", raw float64 table",
        outputs,
        body,
        "render_pq_" + mode,
        preamble=_preamble() + _PQ,
        options=_OPTIONS,
    )


def pq_encode(nits, bits=None):
    return _pq_kernel("encode", bits)(nits, _pq_table(nits.device.id))


def pq_decode(signal):
    return _pq_kernel("inverse")(signal, _pq_table(signal.device.id, inverse=True))


def linear_to_pq(light, white, peak, knee, bits=None):
    out = cp.empty(light.shape, "u2" if bits else "f4")
    _pq_kernel("rgb", bits)(
        light[..., 0],
        light[..., 1],
        light[..., 2],
        white,
        knee * peak,
        peak - knee * peak,
        _pq_table(light.device.id),
        out[..., 0],
        out[..., 1],
        out[..., 2],
    )
    return out


stretch = cp.ElementwiseKernel(
    "float32 x, float32 lo, float32 width, float32 k, float64 denom, float64 gamma",
    "float64 out",
    """
    float a = (x-lo)/width;
    double y = asinhf((a < 0.f ? 0.f : a)*k)/denom;
    if (y > 1.) y = 1. + tanh((y-1.)*.8)*.9;
    out = gamma == 1. ? y : pow(y, gamma);
    """,
    "render_stretch",
    options=_OPTIONS,
)


_colorize = cp.ElementwiseKernel(
    "float32 x, raw float32 table",
    "float32 red, float32 green, float32 blue",
    """
    float v = fminf(1.f, fmaxf(x,0.f))*1023.f;
    int j = min((int)v,1022);
    float f = v-j;
    red = table[3*j]*(1.f-f) + table[3*j+3]*f;
    green = table[3*j+1]*(1.f-f) + table[3*j+4]*f;
    blue = table[3*j+2]*(1.f-f) + table[3*j+5]*f;
    """,
    "render_ramp",
    options=_OPTIONS,
)


def colorize(x, table):
    out = cp.empty((*x.shape, 3), "f4")
    _colorize(x, table, out[..., 0], out[..., 1], out[..., 2])
    return out


_mix = cp.ElementwiseKernel(
    "T plane, float32 a, float32 b, float32 c",
    "float32 red, float32 green, float32 blue",
    """
    float x = (float)(plane > 0 ? plane : 0);
    if (isinf(x)) x = 3.402823466e38f;
    red += x*a; green += x*b; blue += x*c;
    """,
    "render_ink",
    options=_OPTIONS,
)


def mix(layers):
    out = cp.zeros((*layers[0][0].shape, 3), "f4")
    for plane, ink in layers:
        _mix(plane, *ink, out[..., 0], out[..., 1], out[..., 2])
    return out


_MULTIPLIER = 47026247687942121848144207491837523525
_PCG = r"""
    typedef unsigned long long U;
    struct Word { U lo, hi; };
    __device__ Word mul(Word a, Word b) {
        return {a.lo*b.lo, __umul64hi(a.lo,b.lo) + a.hi*b.lo + a.lo*b.hi};
    }
    __device__ Word advance(Word s, Word m, Word f, Word inc) {
        Word x = mul(m,s), y = mul(f,inc);
        U lo = x.lo + y.lo;
        return {lo, x.hi + y.hi + (lo < x.lo)};
    }
    __device__ float2 uniforms(Word s) {
        U x = s.lo ^ s.hi, r = s.hi >> 58;
        U bits = (x >> r) | (x << ((-r)&63));
        return make_float2(((unsigned)bits >> 8) * 0x1p-24f, (bits >> 40) * 0x1p-24f);
    }
"""


def _halves(v):
    return np.uint64(v & ((1 << 64) - 1)), np.uint64(v >> 64)


def _seed(seed):
    rng = np.random.PCG64(seed)
    rng.advance(1)
    state = rng.state["state"]
    return *_halves(state["state"]), *_halves(state["inc"])


@cache
def _pcg_kernel():
    """Jump each lane into NumPy's PCG64 stream, then advance by the grid stride.

    For the recurrence s' = a*s + b, two steps have multiplier a*a and increment
    (a+1)*b. Precompute the powers of two modulo 2**128. Only the starting state
    and increment depend on the seed. Each word supplies two 24-bit uniforms.
    """
    a, factor = _MULTIPLIER, 1
    mask = (1 << 128) - 1

    def pair(n):
        return f"Word{{{n & ((1 << 64) - 1)}ULL, {n >> 64}ULL}}"

    jumps = []
    for bit in range(17):
        jumps.append(f"if (lane & {1 << bit}) s = advance(s, {pair(a)}, {pair(factor)}, inc);")
        a, factor = (a * a) & mask, ((a + 1) * factor) & mask
    code = (
        _PCG
        + r"""
    extern "C" __global__ void dither(float *out, U n, U lo, U hi, U ilo, U ihi) {
        unsigned lane = blockIdx.x*blockDim.x + threadIdx.x;
        Word s{lo,hi}, inc{ilo,ihi};
        JUMPS
        for (U i = 2ULL*lane; i < n; i += 2ULL*blockDim.x*gridDim.x) {
            float2 noise = uniforms(s);
            out[i] = noise.x;
            if (i+1 < n) out[i+1] = noise.y;
            s = advance(s, STRIDE_MULT, STRIDE_FACTOR, inc);
        }
    }
    """
    )
    code = code.replace("JUMPS", "\n".join(jumps))
    return cp.RawKernel(code.replace("STRIDE_MULT", pair(a)).replace("STRIDE_FACTOR", pair(factor)), "dither")


def noise(shape, seed):
    """Generate the same float32 dither as default_rng on the CPU without copying a noise frame."""
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        return cp.random.default_rng(seed).random(shape, dtype="f4")
    out = cp.empty(shape, "f4")
    _pcg_kernel()((512,), (256,), (out, np.uint64(out.size), *_seed(seed)))
    return out


to8 = cp.ElementwiseKernel(
    "T x, float32 random_value",
    "uint8 code",
    "code = x > 0 ? (unsigned char)min((T)255, (T)(x*255 + random_value*.98f)) : 0;",
    "render_to8",
    options=_OPTIONS,
)


@cache
def _blue_noise(device):
    from ._stbn import volume

    return cp.asarray(volume(), blocking=True)


_PACK = r"""
__device__ float noise_at(const float *volume, int t, int y, int x) {
    return volume[((t & 63)*64 + (y & 63))*64 + (x & 63)];
}
__device__ unsigned short code(float v) {
    return isnan(v) ? 0 : ((unsigned short)fminf(fmaxf(v+.5f,4.f),1019.f) << (P010 ? 6 : 0));
}
extern "C" __global__ void pack(const float *rgb, unsigned short *out, int h, int w,
                               int frame, const float *noise, const double *table,
                               float white, float start, float span, double *levels, const double *inverse) {
    // Each lane processes a pair of pixels. Only the upper and left edges
    // need a halo, since chroma samples are centered on even coordinates.
    __shared__ float2 chroma[9][65];
    __shared__ float luma[8][64];
    double total = 0.; float brightest = 0.f;
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = 2*(32*blockIdx.x+tx), y = 8*blockIdx.y+ty;
    int n = h*w, i = y*w+x;
    bool valid = x < w && y < h;
    for (int k=32*ty+tx; k<9*65; k+=256) {
        int row = k/65, col = k%65;
        int u = 64*blockIdx.x + col - 1, v = 8*blockIdx.y + row - 1;
        if (u >= w || v >= h) continue;
        int j = max(0,v)*w + max(0,u);
        const float *p = rgb + 3*j;
        #if LINEAR
        double3 s = encode(p[0],p[1],p[2],white,start,span,table);
        float3 q = make_float3(s.x,s.y,s.z);
        #else
        float3 q = make_float3(p[0],p[1],p[2]);
        #endif
        float l = q.x*.2627f + q.y*.6780f + q.z*.0593f;
        chroma[row][col] = make_float2((q.z-l)/1.8814f,(q.x-l)/1.4746f);
        if (row && col) {
            luma[row-1][col-1] = l;
            if (levels) {
                float nits = inverse_pq(fmaxf(q.x,fmaxf(q.y,q.z)),inverse);
                total += nits;
                brightest = fmaxf(brightest,nits);
            }
        }
    }
    if (levels) {
        for (int step=16; step; step/=2) {
            total += __shfl_down_sync(0xffffffff, total, step);
            brightest = fmaxf(brightest, __shfl_down_sync(0xffffffff, brightest, step));
        }
        if (!tx) {
            int warp = (blockIdx.y * gridDim.x + blockIdx.x)*8 + ty;
            levels[2*warp] = brightest;
            levels[2*warp+1] = total;
        }
    }
    __syncthreads();
    if (!valid) return;
    float a = luma[ty][2*tx], b = luma[ty][2*tx+1];
    out[i] = code(a > 0.f ? 64.f + 876.f*a + noise_at(noise,frame,y,x) : 64.f);
    out[i+1] = code(b > 0.f ? 64.f + 876.f*b + noise_at(noise,frame,y,x+1) : 64.f);
    if (ty & 1) return;
    float cb = 0, cr = 0;
    for (int dy=0; dy<3; ++dy) {
        float u = 0, v = 0;
        for (int dx=0; dx<3; ++dx) {
            float2 q = chroma[ty+dy][2*tx+dx];
            float weight = dx == 1 ? .5f : .25f;
            u += q.x*weight;
            v += q.y*weight;
        }
        cb += u*(dy == 1 ? .5f : .25f);
        cr += v*(dy == 1 ? .5f : .25f);
    }
    int j = n + ((y/2)*(w/2) + x/2)*(P010 ? 2 : 1);
    out[j] = code(cb != 0 ? 512.f + 896.f*cb + noise_at(noise,frame+21,y/2,x/2)*.9f : 512.f);
    out[j+(P010 ? 1 : n/4)] = code(cr != 0 ? 512.f + 896.f*cr + noise_at(noise,frame+42,y/2,x/2)*.9f : 512.f);
}
"""


@cache
def _pack_kernel(linear, p010):
    code = _preamble() + _PQ + _PACK
    return cp.RawKernel(code, "pack", options=(*_OPTIONS, f"-DLINEAR={int(linear)}", f"-DP010={int(p010)}"))


_staging_lock = Lock()


def pinned_frame(nbytes):
    """A single buffer for file writers. Cap automatic page locking at 64 MiB."""
    if not 0 < nbytes <= 64 << 20:
        return None
    try:
        memory = cp.cuda.PinnedMemoryPointer(cp.cuda.PinnedMemory(nbytes), 0)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status == 2:  # cudaErrorMemoryAllocation
            return None
        raise
    return np.frombuffer(memory, dtype="u2", count=nbytes // 2)


_staging = lru_cache(maxsize=1)(pinned_frame)


def _packed_bytes(out):
    # One reusable page-locked buffer up to 64 MiB. Never share a writable
    # frame between callers. The returned bytes own their storage.
    if _staging_lock.acquire(blocking=False):
        try:
            return out.get(out=_staging(out.nbytes)).tobytes()
        finally:
            _staging_lock.release()
    return out.get().tobytes()


def pack(signal, seed, *, white=None, peak=1000.0, knee=0.35, levels=False, host=None, p010=False):
    """Pack encoded RGB, or fuse linear light to PQ when white is specified."""
    h, w = signal.shape[:2]
    out = cp.empty(h * w * 3 // 2, "u2")
    linear = white is not None
    table = _pq_table(signal.device.id) if linear else np.uint64(0)
    grid = ((w + 63) // 64, (h + 7) // 8)
    partial = cp.empty((grid[0] * grid[1] * 8, 2), "f8") if levels else np.uint64(0)
    args = (
        cp.ascontiguousarray(signal),
        out,
        np.int32(h),
        np.int32(w),
        np.int32(int(seed) % 64),
        _blue_noise(signal.device.id),
        table,
        np.float32(white or 0),
        np.float32(knee * peak),
        np.float32(peak - knee * peak),
        partial,
        _pq_table(signal.device.id, inverse=True) if levels else np.uint64(0),
    )
    _pack_kernel(linear, p010)(grid, (32, 8), args)
    if levels:
        maximum = partial[:, 0].max()
        average = partial[:, 1].sum() / (h * w)
    data = _packed_bytes(out) if host is None else out.get(out=host)
    return (data, (float(maximum), float(average))) if levels else data


# Two reads of the image. The first 13 bits of each ordered float form
# logarithmic bins (sign, exponent, four mantissa bits). In the second pass
# keep the last nine bits as well as a shared histogram of the next ten.
# This makes the estimate exact even for ties or extremely sparse tails.
_histogram = cp.RawKernel(
    r"""
__device__ void vote(unsigned *counts, unsigned bin) {
#if __CUDA_ARCH__ >= 700
    unsigned peers = __match_any_sync(__activemask(),bin);
    if ((threadIdx.x & 31) == __ffs(peers)-1) atomicAdd(counts+bin,__popc(peers));
#else
    atomicAdd(counts+bin,1U);
#endif
}
extern "C" __global__ void histogram(const float *x, unsigned n, const unsigned *state,
                                      unsigned *counts, unsigned *fine, int pass) {
    __shared__ unsigned bins[8192];
    int t = threadIdx.x, size = pass ? 4096 : 8192;
    for (int i=t; i<size; i+=256) bins[i]=0;
    __syncthreads();
    for (unsigned i=blockIdx.x*256+t; i<n; i+=gridDim.x*256) {
        float v=x[i];
        if (!isfinite(v)) continue;
        unsigned bits=__float_as_uint(v);
        unsigned key=bits ^ (bits >> 31 ? 0xffffffffU : 0x80000000U);
        if (!pass) vote(bins,key>>19);
        else {
            for (int j=0;j<4;++j) {
                if ((key>>19)==state[j]) {
                    unsigned slot=(j<<19) | (key & 0x7ffffU);
                    vote(bins,slot>>9);
                    vote(fine,slot);
                }
            }
        }
    }
    __syncthreads();
    for (int i=t; i<size; i+=256)
        if (bins[i]) atomicAdd(counts+i,bins[i]);
}
""",
    "histogram",
)


_select = cp.RawKernel(
    r"""
extern "C" __global__ void select_rank(unsigned *state, const unsigned *counts,
                                       const unsigned *fine, int pass, double lo, double hi) {
    int j=blockIdx.x, t=threadIdx.x;
    __shared__ unsigned sums[256];
    __shared__ unsigned rank, prefix;
    // Scan contiguous groups, then resolve one group per rank. The last
    // stage visits just the selected 512 counters, without reading x again.
    for (int stage=pass;stage<=(pass?2:0);++stage) {
        int width=stage==0?32:stage==1?4:2;
        const unsigned *p=stage==0?counts:stage==1?counts+j*1024:
                           fine+j*524288+(prefix&1023)*512;
        unsigned sum=0;
        for (int i=0;i<width;i++) sum+=p[t*width+i];
        sums[t]=sum;
        __syncthreads();
        if (!t) {
            if (!stage) {
                unsigned n=0;
                for (int i=0;i<256;i++) n+=sums[i];
                if (!j) state[8]=n;
                double at=(j<2?lo:hi)*(n?n-1:0);
                rank=(unsigned)(j%2?ceil(at):floor(at));
                prefix=0;
            } else if (stage==1) {
                rank=state[4+j];
                prefix=state[j];
            }
            int group=0;
            while (group<256 && rank>=sums[group]) rank-=sums[group++];
            if (group<256) {
                int i=group*width;
                while (rank>=p[i]) rank-=p[i++];
                prefix=(prefix<<(stage==0?13:stage==1?10:9)) | (unsigned)i;
            }
        }
        __syncthreads();
    }
    if (!t) {
        state[j]=prefix;
        state[4+j]=rank;
    }
}
""",
    "select_rank",
    options=_OPTIONS,
)


def levels(image, lo, hi):
    if not (0 <= lo <= 100 and 0 <= hi <= 100):
        raise ValueError("Percentiles must be in the range [0, 100]")
    data = cp.ascontiguousarray(image)
    state = cp.zeros(9, "u4")
    counts = cp.empty(8192, "u4")
    fine = cp.zeros((4, 1 << 19), "u4")
    grid = (max(1, min(512, (data.size + 255) // 256)),)
    q = np.asarray([lo, hi], "f8") / 100
    for step in (0, 1):
        counts.fill(0)
        _histogram(grid, (256,), (data, np.uint32(data.size), state, counts, fine, np.int32(step)))
        _select((4,), (256,), (state, counts, fine, np.int32(step), *q))
    result = state.get()
    n = int(result[8])
    if not n:
        raise ValueError("the image holds no measured pixels")
    keys = result[:4]
    bits = keys ^ np.where(keys >> 31, np.uint32(0x80000000), np.uint32(0xFFFFFFFF))
    a, b = bits.view("f4").reshape(2, 2).T
    t = (q * (n - 1)) % 1
    return np.where(t < 0.5, a + (b - a) * t, b - (b - a) * (1 - t))


_GRADE = r"""
extern "C" __global__ void grade(INPUTS OUTPUT *out, const float *params, int h, int w,
    float weight, float gain, float soft, double bend_denom, double bend_gamma, float shadow,
    float sat, float scale, double slope, float limit, const double *table,
    const float *noise, int frame) {
    // One 32 x 8 tile. Share the calibration across warps while each lane
    // retains its three accumulators in registers through the entire grade.
    __shared__ float cfg[5*BANDS];
    int t=threadIdx.y*32+threadIdx.x;
    if (t<5*BANDS) cfg[t]=params[t];
    __syncthreads();
    int col=blockIdx.x*32+threadIdx.x, row=blockIdx.y*8+threadIdx.y;
    if (col>=w || row>=h) return;
    int i=row*w+col;
    float r=0,g=0,b=0;
    LOADS
    const double ceiling=.985;
    const float top=.93f, denom=(float)bend_denom, gamma=(float)bend_gamma;
    VALUE red,green,blue;
    {
        TONE
    }
    if (limit>0) {
        float warm_limit=.15f;
        r=red; g=green; b=blue;
        RESTRAIN
    }
#if TRANSFER
    float3 n=to_2020(make_float3(linear(red),linear(green),linear(blue)));
#if TRANSFER == 1
    red=pq(n.x*180.f,table); green=pq(n.y*180.f,table); blue=pq(n.z*180.f,table);
#else
    double a=n.x*203.f/1000.f, d=n.y*203.f/1000.f, e=n.z*203.f/1000.f;
    double k=pow(fmax(.2627*a+.6780*d+.0593*e,1.e-12),-1./6.);
    double v[3]={a*k,d*k,e*k};
    for(int c=0;c<3;c++)
        v[c]=v[c]<=1./12.?sqrt(3.*v[c]):.17883277*log(12.*v[c]-.28466892)+.55991073;
    red=v[0]; green=v[1]; blue=v[2];
#endif
#endif
#if BITS
    float delta=noise[((frame*64+(row&63))*64)+(col&63)];
    float rgb[3]={(float)red,(float)green,(float)blue};
    for(int c=0;c<3;c++)
        out[3*i+c]=rgb[c]>0.f ? floorf(unit(rgb[c])*((1<<BITS)-1)+delta+.5f) : 0;
#else
    out[3*i]=red; out[3*i+1]=green; out[3*i+2]=blue;
#endif
}
"""


@cache
def _grade_kernel(n, tone, bits, transfer, double):
    inputs, loads = [], []
    for i in range(n):
        inputs.append(f"const float *p{i}, long long sy{i}, long long sx{i}, ")
        loads.append(f"""
        {{
            const float *q=cfg+{5 * i};
            float a=fmaxf((p{i}[row*sy{i}+col*sx{i}]-q[0])/q[1],0.f);
            #if BEND
            double z=asinhf(a*soft)/bend_denom;
            if(z>1.) z=1.+tanh((z-1.)*.8)*.9;
            a=(float)(pow(z,bend_gamma)*weight);
            #else
            a=fminf(a*weight,3.402823466e38f);
            #endif
            r+=a*q[2]; g+=a*q[3]; b+=a*q[4];
        }}""")
    body = {"ratio": _RATIO_BODY, "agx": _AGX_BODY, "lupton": _LUPTON_BODY}[tone]
    value = "double" if double else "float"
    code = (
        _GRADE.replace("INPUTS", "".join(inputs))
        .replace("LOADS", "".join(loads))
        .replace("TONE", body)
        .replace("RESTRAIN", _RESTRAIN_BODY)
        .replace("VALUE", value)
        .replace("OUTPUT", "unsigned short" if bits else value)
    )
    options = (
        *_OPTIONS,
        f"-DBANDS={n}",
        f"-DBEND={int(tone == 'agx')}",
        f"-DBITS={bits}",
        f"-DTRANSFER={ {None: 0, 'pq': 1, 'hlg': 2}[transfer] }",
    )
    return cp.RawKernel(_preamble() + _PQ + code, "grade", options=options)


def grade_fused_cuda(pairs, levels, palette, tone, settings, *, bits=0, transfer=None, frame=0):
    """Fuse normalized band reads, ink mixing, tone, chroma and optional RGB packing."""
    from .palettes import PALETTES

    inks = PALETTES[palette].inks
    h, w = pairs[0][0].shape
    config, inputs = [], []
    for (a, ink), (lo, hi) in zip(pairs, levels, strict=True):
        tint = inks[ink] if isinstance(ink, str) else ink
        config.append([lo, hi - lo, *tint])
        inputs.extend([a, np.int64(a.strides[0] // 4), np.int64(a.strides[1] // 4)])
    limit = settings.get("limit") or 0.0
    double = tone == "lupton" and not limit
    out = cp.empty((h, w, 3), dtype="u2" if bits else "f8" if double else "f4")
    soft = settings.get("softening", 1.0)
    q = settings.get("Q", 8.0)
    args = (
        *inputs,
        out,
        cp.asarray(config, dtype="f4"),
        np.int32(h),
        np.int32(w),
        np.float32(settings["gain"]),
        np.float32(2.0 ** settings.get("exposure", 0.0)),
        np.float32(soft),
        np.float64(np.arcsinh(soft)),
        np.float64(settings.get("gamma", 1.0)),
        np.float32(settings.get("shadow", 4.0)),
        np.float32(settings.get("saturation", 1.0)),
        np.float32(q / settings.get("stretch", 0.5)),
        np.float64(0.1 / np.arcsinh(0.1 * q)),
        np.float32(limit),
        _pq_table(out.device.id) if transfer == "pq" else np.uint64(0),
        _blue_noise(out.device.id) if bits else np.uint64(0),
        np.int32(int(frame) % 64),
    )
    _grade_kernel(len(pairs), tone, bits, transfer, double)(((w + 31) // 32, (h + 7) // 8), (32, 8), args)
    return out
