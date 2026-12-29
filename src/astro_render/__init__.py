"""astro-render: grade, check and join astronomical images, write HDR stills and films, and publish them with their sources."""

from ._metadata import read_provenance
from .auto import LOOKS, auto_grade
from .grade import PALETTES, colorize, develop, grade_bands, normalize, restrain, stretch, to8, write_png
from .hdr import linear_to_hlg_bt2020, linear_to_pq_bt2020, write_hdr_mp4, write_hdr_png
from .mosaic import Tile, build_mosaic, reproject, tan_grid
from .qa import CheckResult, Failure, RenderCheckError, RenderLimits, check_render, measure_render
from .sample import sample_files

__version__ = "0.4.2"
__all__ = [
    "LOOKS",
    "PALETTES",
    "auto_grade",
    "CheckResult",
    "Failure",
    "RenderCheckError",
    "RenderLimits",
    "Tile",
    "build_mosaic",
    "check_render",
    "colorize",
    "develop",
    "grade_bands",
    "linear_to_hlg_bt2020",
    "linear_to_pq_bt2020",
    "measure_render",
    "normalize",
    "read_provenance",
    "reproject",
    "restrain",
    "sample_files",
    "stretch",
    "tan_grid",
    "to8",
    "write_hdr_mp4",
    "write_hdr_png",
    "write_png",
]
