import subprocess

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from astro_render import grade as G


def smooth_field(n=700, seed=2):
    a = gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 18)
    return np.clip((a - a.min()) / np.ptp(a), 0, 1).astype("f4") ** 2


@pytest.fixture
def field():
    return smooth_field


@pytest.fixture
def picture():
    """A clean graded picture that every check accepts."""
    return G.to8(G.colorize(smooth_field(), "solar_prominence"))


@pytest.fixture(scope="session")
def ffmpeg():
    def run(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)

    return run
