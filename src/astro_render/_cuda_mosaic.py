"""Device resampling and block noise estimates for registration."""

from functools import cache

import cupy as cp
import numpy as np
from cupyx.scipy import ndimage as ndi

_RADIUS = 18


@cache
def _spline_pass(vertical):
    """Inverse of the cubic B-spline stencil [1, 4, 1]/6 on a mirrored line.

    Its Green's function is sqrt(3) * (sqrt(3)-2)**abs(k). After 18 neighbours
    on each side the omitted absolute weight is below 7e-11. A tile with that
    halo can be filtered independently, with no serial scan along the line.
    """
    width, height = (32, 8) if vertical else (128, 4)
    dx, dy = (0, _RADIUS) if vertical else (_RADIUS, 0)
    taps = np.sqrt(3.0) * (np.sqrt(3.0) - 2) ** np.arange(_RADIUS + 1)
    code = r"""
    __device__ int reflect(int x, int n) {
        return x < 0 ? -x : (x < n ? x : 2*n-2-x);
    }
    extern "C" __global__ void prefilter(const INPUT *image, double *out, int h, int w) {
        const int width = WIDTH, height = HEIGHT, dx = DX, dy = DY;
        const int pitch = width+2*dx, stride = dy ? pitch : 1;
        __shared__ INPUT tile[(height+2*dy)*pitch];
        // Convert each second-pass input to float once for the outer taps.
        __shared__ float tail_tile[(height+2*dy)*pitch];
        int x = blockIdx.x*width, y = blockIdx.y*height;
        for (int j=threadIdx.y; j<height+2*dy && y+j<h+2*dy; j+=height) {
            int row = reflect(y+j-dy,h)*w;
            for (int k=threadIdx.x; k<pitch && x+k<w+2*dx; k+=width) {
                INPUT value = image[row + reflect(x+k-dx,w)];
                tile[j*pitch+k] = value;
                tail_tile[j*pitch+k] = (float)value;
            }
        }
        __syncthreads();
        x += threadIdx.x; y += threadIdx.y;
        if (x >= w || y >= h) return;
        const INPUT *p = tile + (threadIdx.y+dy)*pitch + threadIdx.x+dx;
        const float *q = tail_tile + (threadIdx.y+dy)*pitch + threadIdx.x+dx;
        const double weights[] = {TAPS};
        // Keep the centre and largest three pairs in double precision.
        // The remaining absolute weights sum to less than 0.025.
        float tail = 0.f;
        #pragma unroll
        for (int j=dx+dy; j>3; --j)
            tail = fmaf((float)weights[j], q[-j*stride] + q[j*stride], tail);
        double s = fma(weights[0], (double)p[0], (double)tail);
        #pragma unroll
        for (int j=1; j<=3; ++j)
            s = fma(weights[j], (double)p[-j*stride] + p[j*stride], s);
        out[y*w+x] = s;
    }
    """
    code = code.replace("TAPS", ",".join(f"{v:.17g}" for v in taps))
    code = code.replace("INPUT", "float" if vertical else "double")
    for name, value in zip(("WIDTH", "HEIGHT", "DX", "DY"), (width, height, dx, dy)):
        code = code.replace(name, str(value))
    return cp.RawKernel(code, "prefilter"), width, height


def _spline_filter(image):
    h, w = image.shape
    if min(h, w) <= _RADIUS:
        return ndi.spline_filter(image, order=3, output=cp.float64, mode="mirror")
    data = cp.ascontiguousarray(image)
    for vertical in (True, False):
        kernel, bw, bh = _spline_pass(vertical)
        out = cp.empty((h, w), "f8")
        kernel(((w + bw - 1) // bw, (h + bh - 1) // bh), (bw, bh), (data, out, np.int32(h), np.int32(w)))
        data = out
    return data


# The WCS is evaluated on the host at cell corners. Expand both coordinate
# planes in registers and sample the image and footprint in the same pass.
_sample = cp.ElementwiseKernel(
    "raw float64 sx, raw float64 sy, raw T data, raw bool ok, int32 h, int32 w, "
    "int32 pitch, int32 width, int32 step, int32 order, bool complete",
    "float32 value, bool keep",
    r"""
    double x = (float)(i % width) / step, y = (float)(i / width) / step;
    int ix = (int)x, iy = (int)y;
    double fx = x-ix, fy = y-iy;
    double u = 0., v = 0.;
    for (int j=0; j<2; ++j) {
        for (int k=0; k<2; ++k) {
            int p = (iy+j)*pitch + ix+k;
            u += sx[p]*(j ? fy : 1.-fy)*(k ? fx : 1.-fx);
            v += sy[p]*(j ? fy : 1.-fy)*(k ? fx : 1.-fx);
        }
    }
    keep = u >= 0 && u <= w-1 && v >= 0 && v <= h-1;
    value = __int_as_float(0x7fc00000);
    if (keep) {
        ix = (int)u; iy = (int)v;
        fx = u-ix; fy = v-iy;
        if (!complete || order == 1) {
            double cover = 0., bilinear = 0.;
            for (int j=0; j<2; ++j) {
                for (int k=0; k<2; ++k) {
                    int p = min(iy+j,h-1)*w + min(ix+k,w-1);
                    double a = (j ? fy : 1.-fy)*(k ? fx : 1.-fx);
                    cover += ok[p] ? a : 0.;
                    if (order == 1) bilinear += data[p]*a;
                }
            }
            keep = (float)cover > .98f;
            if (keep && order == 1) value = bilinear;
        }
        if (keep && order == 3) {
            double wx[4], wy[4];
            cubic(fx, wx); cubic(fy, wy);
            int col[4];
            #pragma unroll
            for (int k=0; k<4; ++k) col[k] = mirror(ix+k-1,w);
            double sum = 0.;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                int row = mirror(iy+j-1,h)*w;
                double line = 0.;
                #pragma unroll
                for (int k=0; k<4; ++k)
                    line = fma((double)data[row+col[k]], wx[k], line);
                sum = fma(line, wy[j], sum);
            }
            value = sum;
        }
    }
    """,
    "render_reproject",
    preamble=r"""
    __device__ int mirror(int i, int n) {
        if (n == 1) return 0;
        i = abs(i);
        return i < n ? i : abs(2*n-2-i);
    }
    __device__ void cubic(double f, double *w) {
        double g = 1.-f;
        w[0] = g*g*g*(1./6.);
        w[1] = fma(f*f, .5*f-1., 2./3.);
        w[2] = fma(g*g, .5*g-1., 2./3.);
        w[3] = 1.-w[0]-w[1]-w[2];
    }
    """,
    options=("--fmad=false",),
)


def reproject(image, sx, sy, shape, order, step):
    h, w = image.shape
    height, width = shape
    sx, sy = cp.asarray(sx, "f8"), cp.asarray(sy, "f8")
    ok = cp.isfinite(image)
    full = image.astype("f4", copy=False)
    complete = bool(ok.all())
    if not complete:
        cover = ndi.gaussian_filter(ok.astype("f4"), 2.0)
        total = ndi.gaussian_filter(cp.where(ok, full, 0), 2.0)
        full = cp.where(ok, full, total / cp.maximum(cover, 1e-6))
    if order in (1, 3) and step > 0:
        if order == 3:
            full = _spline_filter(full)
        out, keep = _sample(
            sx, sy, full, ok, h, w, sx.shape[1], width, step, order, complete, size=height * width
        )
        return out.reshape(shape), keep.reshape(shape)
    coords = cp.indices(shape, dtype="f4") / step
    at = cp.stack([ndi.map_coordinates(v, coords, order=1) for v in (sy, sx)])
    out = ndi.map_coordinates(full, at, order=order)
    keep = ndi.map_coordinates(ok.astype("f4"), at, order=1) > 0.98
    return cp.where(keep, out, cp.nan), keep


# Median of the absolute high-pass residual within each complete block. Pad
# the sorting network with infinities so odd sizes and partial warps are exact.
_median = cp.RawKernel(
    r"""
extern "C" __global__ void block_median(const float *d, int width, int b, float *noise) {
    extern __shared__ float keys[];
    int t = threadIdx.x, n = b*b;
    int i = (blockIdx.y*b + t/b)*width + blockIdx.x*b + t%b;
    keys[t] = t < n ? fabsf(d[i]) : __int_as_float(0x7f800000);
    __syncthreads();
    for (int span=2; span<=blockDim.x; span*=2) {
        for (int stride=span/2; stride; stride/=2) {
            int other = t ^ stride;
            if (other > t) {
                float a = keys[t], bval = keys[other];
                bool desc = (t & span) != 0;
                keys[t] = desc ? fmaxf(a,bval) : fminf(a,bval);
                keys[other] = desc ? fminf(a,bval) : fmaxf(a,bval);
            }
            __syncthreads();
        }
    }
    if (t == 0) noise[blockIdx.y*gridDim.x+blockIdx.x] = (keys[(n-1)/2] + keys[n/2])*.5f;
}
""",
    "block_median",
)


def local_noise(d, b):
    h, w = (s // b for s in d.shape)
    count = 1 << (b * b - 1).bit_length()
    if count <= 1024 and h and w:
        noise = cp.empty((h, w), "f4")
        _median(
            (w, h),
            (count,),
            (cp.ascontiguousarray(d), np.int32(d.shape[1]), np.int32(b), noise),
            shared_mem=count * 4,
        )
    else:
        blocks = abs(d[: h * b, : w * b]).reshape(h, b, w, b).swapaxes(1, 2).reshape(h, w, -1)
        noise = cp.median(blocks, -1)
    noise = ndi.median_filter(noise * 1.48, 5)
    noise = ndi.zoom(noise, b, order=1, mode="nearest", grid_mode=True)
    return cp.pad(noise, ((0, d.shape[0] - h * b), (0, d.shape[1] - w * b)), mode="edge") + 1e-12
