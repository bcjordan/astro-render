"""Periodic spatiotemporal blue noise shared by both packers."""

from functools import cache

import numpy as np


@cache
def volume():
    """Return 64 frames with one sample in each of 4096 equal probability bins.

    Alternate projections onto a high-pass spectrum and a uniform distribution.
    Use a product of a spatial and a temporal filter so even a single frame or
    the time series of a fixed pixel has little low-frequency energy.
    """
    f = np.fft.fftfreq(64) ** 2
    spatial = 1 - np.exp(-32 * (f[:, None] + f[None, :]))
    temporal = 1 - np.exp(-32 * f)
    response = temporal[:, None, None] * spatial
    z = np.random.Generator(np.random.PCG64(202050)).standard_normal((64, 64, 64))
    values = (np.arange(4096, dtype="f4") + 0.5) / 4096 - 0.5
    for _ in range(5):
        z = np.fft.ifftn(np.fft.fftn(z) * response).real
        order = z.reshape(64, -1).argsort(axis=1)
        z = np.empty((64, 64, 64), dtype="f4")
        np.put_along_axis(z.reshape(64, -1), order, values[None, :], axis=1)
    z.flags.writeable = False
    return z


def plane(frame, height, width):
    """Tile one slice, wrapping the temporal coordinate every 64 frames."""
    return volume()[int(frame) % 64, np.arange(height)[:, None] % 64, np.arange(width) % 64]
