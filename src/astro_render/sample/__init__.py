"""Small data sets for trying things out: three Webb images of Cassiopeia A."""

from pathlib import Path


def sample_files():
    """{ink: path} for three small FITS images on one grid, installed with the package.

    They are cut and binned from program 1947 (F770W, F1280W and F2100W) in the public
    archive, stored as 16-bit integers, and meant for display only."""
    here = Path(__file__).parent
    return {
        ink: here / f"casa_{band}.fits.gz"
        for band, ink in (("f770w", "accent"), ("f1280w", "core"), ("f2100w", "gas"))
    }
