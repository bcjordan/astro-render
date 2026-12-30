"""Stitch and grade NASA Roman Space Telescope WFI .asdf files with embedded AVM provenance.

Needs the roman extra: pip install 'astro-render[roman]'."""

from pathlib import Path

import astro_render as ar

# Point to downloaded Roman WFI L2 *_cal.asdf or L3 *_coadd.asdf exposures.
ASDF_FILES = sorted(Path(".").glob("r*_coadd.asdf"))

result = ar.roman_mosaic(
    ASDF_FILES,
    look="obsidian_prism",
    bits=8,
    hdr_png="roman_hdr10.png",
)
ar.write_png(
    "roman_sdr.png",
    result.image,
    origin="lower",
    provenance=result.provenance,
    wcs=result.grid,
)
print(result.filters, ar.check_render("roman_sdr.png"))
