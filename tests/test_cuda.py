"""Numerical checks on the optional CUDA path. Run with pytest on a CUDA host."""

import numpy as np
import pytest

from astro_render import grade as G
from astro_render import hdr as H
from astro_render import mosaic as M


@pytest.fixture(scope="module")
def cp():
    cupy = pytest.importorskip("cupy")
    try:
        available = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not available:
        pytest.skip("no CUDA device")
    return cupy


@pytest.mark.parametrize("lo,hi", [(0, 100), (5, 99.5), (20, 99.7), (49.99, 50.01)])
def test_exact_percentiles(cp, lo, hi):
    a = np.random.default_rng(42).normal(size=(321, 125)).astype("f4")
    a[::7, ::13], a[0, :3] = np.nan, [np.inf, -np.inf, -1e8]
    x = cp.asarray(a)[:, ::-1]
    np.testing.assert_array_equal(G.percentile_levels(x, lo, hi), G.percentile_levels(a, lo, hi))
    np.testing.assert_array_equal(x.get(), a[:, ::-1])


def test_levels_with_repeated_and_missing_values(cp):
    a = cp.asarray([0, 0, 1, 1, -1, cp.nan], "f4")
    assert G.percentile_levels(a, 0, 100) == (-1.0, 1.0)
    with pytest.raises(ValueError, match="flat"):
        G.percentile_levels(a, 30, 40)
    with pytest.raises(ValueError, match="no measured"):
        G.percentile_levels(a[5:], 1, 99)
    with pytest.raises(ValueError, match="range"):
        G.percentile_levels(a, -1, 99)


@pytest.mark.parametrize("tone", ["ratio", "filmic", "agx", "lupton"])
def test_grade_device_residency_and_missing_pixels(cp, tone):
    x = np.random.default_rng(4).random((71, 53, 3), dtype="f4")
    x[3:5, 4, 1] = np.nan
    x[7:11] = 0
    x[13:17] *= 90
    device = cp.asarray(x)
    curve = getattr(G, tone)
    atol = 4e-5 if tone == "filmic" else 8e-6
    for fn in (curve, G.restrain):
        np.testing.assert_allclose(fn(device).get(), fn(x), atol=atol, rtol=0)
    cpu, levels = G.grade_bands([x[..., i] for i in range(3)], tone=tone)
    gpu, measured = G.grade_bands([device[..., i] for i in range(3)], tone=tone)
    assert measured == levels and isinstance(gpu, cp.ndarray)
    np.testing.assert_allclose(gpu.get(), cpu, atol=atol, rtol=0)
    np.testing.assert_array_equal(device.get(), x)


def test_stretch_ramp_and_pq(cp):
    a = np.random.default_rng(1).uniform(-0.2, 3, (79, 43, 3)).astype("f4")
    a[0, 0] = [np.nan, np.inf, -np.inf]
    x = cp.asarray(a)
    np.testing.assert_allclose(
        G.stretch(x, 0.02, 0.9, 8, 1.3).get(), G.stretch(a, 0.02, 0.9, 8, 1.3), atol=4e-7
    )
    name = "solar_prominence"
    np.testing.assert_array_equal(G.colorize(x[..., 0], name).get(), G.colorize(a[..., 0], name))
    pq = H.linear_to_pq_bt2020(x, 200, 1200)
    assert isinstance(pq, cp.ndarray)
    np.testing.assert_allclose(pq.get(), H.linear_to_pq_bt2020(a, 200, 1200), atol=1e-7, rtol=0)


@pytest.mark.parametrize("seed", [0, 5, 2**80 + 321])
def test_seeded_dither_and_chroma_packing(cp, seed):
    # More than one grid stride, and an odd number of samples for the 8-bit dither.
    a = np.random.default_rng(5).random((503, 401, 3), dtype="f4")
    a[0:2] = 0
    a[5:9] = 1
    x = cp.asarray(a)
    np.testing.assert_array_equal(G.to8(x, seed).get(), G.to8(a, seed))
    assert H._yuv420p10(x[:-1, :-1], seed) == H._yuv420p10(a[:-1, :-1], seed)


def test_encoded_frame_with_missing_values(cp):
    a = np.full((8, 12, 3), 0.3, "f4")
    a[3, 7] = np.nan
    with np.errstate(invalid="ignore"):
        expected = H._yuv420p10(a, 0)
    assert H._yuv420p10(cp.asarray(a), 0) == expected


@pytest.mark.parametrize("shape", [(129, 165), (256, 132), (32, 531)])
def test_contrast_edges_and_strides(cp, shape):
    from scipy.ndimage import gaussian_filter

    a = np.random.default_rng(61).random((*shape, 3), dtype="f4")
    a[0, 0] = 10
    a[4:10] = 0
    log = np.log(G.dot3(a, (0.25, 0.6, 0.15)) + 0.03)
    scales = ((0.1, 0.25), (1.5, 0.35), (6.0, 0.2), (32.5, 0.1))
    detail = sum(w * (log - gaussian_filter(log, max(0.5, 4 * s), truncate=3)) for s, w in scales)
    expected = a * np.exp(np.clip(detail * 0.35, -0.9, 0.75))[..., None]
    device = cp.asarray(a)[:, ::-1]
    result = G.local_contrast(device, 0.35, scales)
    np.testing.assert_allclose(result.get(), expected[:, ::-1], rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(device.get(), a[:, ::-1])


def test_contrast_missing_data_is_local(cp):
    a = np.ones((144, 161, 3), "f4")
    a[15, 23, 1] = np.nan
    scales = ((4, 0.4),)
    want = G.local_contrast(a, scales=scales)
    got = G.local_contrast(cp.asarray(a), scales=scales)
    np.testing.assert_allclose(got.get(), want, atol=5e-7)


def test_pq_rounding_boundaries_and_dark_tail(cp):
    # Probe either side of every half-code transition, plus linear and log sweeps.
    thresholds = np.concatenate([H.pq_decode((np.arange(m) + 0.5) / m) for m in (1023, 65535)])
    x = np.concatenate(
        (
            np.linspace(0, 10000, 250001, dtype="f4"),
            np.geomspace(1e-44, 10000, 250001, dtype="f4"),
            thresholds,
            np.nextafter(thresholds, np.float32(0)),
            np.nextafter(thresholds, np.float32(np.inf)),
            np.float32([np.nan, np.inf, -np.inf, -1, 10001]),
        )
    )
    expected = H.pq_encode(x)
    got = H.pq_encode(cp.asarray(x)[::-1]).get()[::-1]
    np.testing.assert_allclose(got, expected, atol=0, rtol=1.2e-7)
    np.testing.assert_array_equal(np.rint(got * 1023), np.rint(expected * 1023))
    assert np.max(np.abs(np.rint(got * 65535) - np.rint(expected * 65535))) <= 1
    for bits in (10, 16):
        codes = H.pq_encode(cp.asarray(x), bits=bits).get()
        reference = H.pq_encode(x, bits=bits)
        assert codes.dtype == np.uint16
        assert np.max(np.abs(codes.astype(int) - reference)) <= (bits == 16)


def test_pq_decode_float32(cp):
    x = np.r_[np.linspace(0, 1, 250001), -1, np.nan, -np.inf, np.inf].astype("f4")
    np.testing.assert_allclose(H.pq_decode(cp.asarray(x)).get(), H.pq_decode(x), rtol=1.2e-7, atol=0)


@pytest.mark.parametrize("shape,seed", [((2, 2), 0), ((18, 130), 5), ((362, 510), 2**80 + 3)])
def test_fused_pq_packing_and_levels(cp, shape, seed):
    from astro_render import _cuda

    a = np.random.default_rng(45).uniform(-0.4, 9, (*shape, 3)).astype("f4")
    a[0] = 0
    a[-1, -1] = (np.nan, np.inf, -np.inf)
    expected = H.linear_to_pq_bt2020(a[:, ::-1], 203.0, 1200.0)
    got, levels = H._frame420(cp.asarray(a)[:, ::-1], "pq", "linear", 203.0, 1200.0, seed)
    assert got == H._yuv420p10(expected, seed)
    np.testing.assert_allclose(levels, H.light_levels(expected), rtol=2e-6)
    host = _cuda.pinned_frame(a.size)
    saved, _ = H._frame420(cp.asarray(a)[:, ::-1], "pq", "linear", 203.0, 1200.0, seed, host)
    assert np.shares_memory(saved, host) and saved.tobytes() == got
    for bits in (10, 16):
        cpu = H.linear_to_pq_bt2020(a, 203.0, 1200.0, bits=bits)
        gpu = H.linear_to_pq_bt2020(cp.asarray(a), 203.0, 1200.0, bits=bits)
        np.testing.assert_array_equal(gpu.get(), cpu)


def test_pinned_grade_reuse_and_streams(cp):
    bands = np.random.default_rng(4).random((3, 175, 221), dtype="f4")
    buf = G.PinnedGrade(bands.shape[1:])
    with cp.cuda.Stream(non_blocking=True):
        for seed, tone in enumerate(("ratio", "agx")):
            rgb, levels = G.grade_bands(cp.asarray(bands), tone=tone)
            want = G.to8(rgb, seed).get()
            if seed:
                buf.bands[:] = bands
                got = buf.grade(seed=seed, tone=tone)
            else:
                got = buf.grade(bands, seed=seed, tone=tone)
            assert buf.levels == levels
            assert np.shares_memory(got, buf.picture)
            np.testing.assert_array_equal(got, want)
            bands[:] = bands[::-1]
    with pytest.raises(ValueError, match="band shape"):
        buf.grade(bands[:, :-1])
    with pytest.raises(ValueError, match="flat"):
        buf.grade(np.zeros_like(bands))


@pytest.mark.parametrize("order,step", [(1, 1), (1, 7), (3, 16), (3, 7)])
def test_masked_reprojection(cp, order, step):
    a = np.random.default_rng(8).normal(size=(96, 101)).astype("f4")
    a[9:14, 18:23] = np.nan
    grid = M.tan_grid(10, 20, 97, 0.1)
    moved = np.array([[1.0, -0.001, 0.3], [0.001, 1.0, -0.7]])
    cpu, mask = M.reproject(a, grid, grid, moved, order, step)
    gpu, coverage = M.reproject(cp.asarray(a), grid, grid, moved, order, step)
    np.testing.assert_array_equal(coverage.get(), mask)
    np.testing.assert_allclose(gpu.get(), cpu, atol=2e-6, rtol=0)


@pytest.mark.parametrize("shape", [(9, 11), (19, 19), (89, 131), (233, 177)])
def test_cubic_borders_and_incomplete_tiles(cp, shape):
    a = np.random.default_rng(13).normal(size=shape).astype("f4")
    a[0, -1] = 30
    grid = M.tan_grid(10, 20, max(shape), 0.1)
    source = M.tan_grid(10.00001, 20.00002, max(shape), 0.1)
    shift = np.array([[1.0, 0.0, -0.23], [0.0, 1.0, 0.41]])
    cpu, mask = M.reproject(a[:, ::-1], source, grid, shift)
    gpu, keep = M.reproject(cp.asarray(a)[:, ::-1], source, grid, shift)
    np.testing.assert_array_equal(keep.get(), mask)
    np.testing.assert_allclose(gpu.get(), cpu, atol=2e-6, rtol=1e-7)


def test_block_median_and_star_positions(cp):
    from test_mosaic import shoot, sky

    stars = sky(24, size=321)
    a = shoot(stars, 0, 0, 321, gaps=1)[0]
    d = np.nan_to_num(a)
    for sigma in (1.5, 1.7):
        np.testing.assert_allclose(
            M._local_noise(cp.asarray(d), sigma).get(), M._local_noise(d, sigma), atol=2e-5, rtol=2e-5
        )
    got, want = M.find_stars(cp.asarray(a)), M.find_stars(a)
    assert len(got) >= 10
    np.testing.assert_allclose(got[:, :2], want[:, :2], atol=2e-5, rtol=0)
    np.testing.assert_allclose(got[:, 2], want[:, 2], rtol=2e-5)
