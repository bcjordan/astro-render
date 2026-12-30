"""astro-render: grade, check and join astronomical images, write HDR stills and films, and publish them with their sources."""

from ._metadata import read_provenance
from .auto import LOOKS, auto_grade
from .grade import (
    PALETTES,
    colorize,
    develop,
    grade_bands,
    grade_fused_cuda,
    normalize,
    restrain,
    stretch,
    to8,
    write_png,
)
from .hdr import linear_to_hlg_bt2020, linear_to_pq_bt2020, verify_hdr_stream, write_hdr_mp4, write_hdr_png
from .mosaic import Tile, build_mosaic, reproject, tan_grid
from .qa import CheckResult, Failure, RenderCheckError, RenderLimits, check_render, measure_render
from .roman import ROMAN_DQ_MASK, ROMAN_FILTERS, RomanMosaicResult, roman_mosaic, select_roman_bands
from .sample import sample_files

__version__ = "0.6.0"
__all__ = [
    "LOOKS",
    "PALETTES",
    "ROMAN_DQ_MASK",
    "ROMAN_FILTERS",
    "RomanMosaicResult",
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
    "grade_fused_cuda",
    "linear_to_hlg_bt2020",
    "linear_to_pq_bt2020",
    "measure_render",
    "normalize",
    "read_provenance",
    "reproject",
    "restrain",
    "roman_mosaic",
    "sample_files",
    "select_roman_bands",
    "stretch",
    "tan_grid",
    "to8",
    "verify_hdr_stream",
    "write_hdr_mp4",
    "write_hdr_png",
    "write_png",
]
