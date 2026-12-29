"""Join three public Webb pointings of Pa 30 on their shared stars. Needs the remote extra."""

from astropy.io import fits

import astro_render as ar
from astro_render.mosaic import mosaic_header

ARCHIVE = "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/jw09111/L3/t/"
RA, DEC = 13.296644, 67.500655

tiles = []
for obs in ("o002_t002", "o004_t004", "o005_t005"):
    url = f"{ARCHIVE}{obs[:4]}/jw09111-{obs}_miri_f770w_i2d.fits"
    tiles.append(ar.Tile.from_fits(url, cutout=(RA, DEC, 300)))
grid = ar.tan_grid(RA, DEC, 2240, 0.11)
image, weight, log = ar.build_mosaic(tiles, grid, star_sigma=1.3, min_stars=6)
fits.writeto("pa30_f770w.fits", image, mosaic_header(tiles, grid), overwrite=True)
print(
    f"stars agree to {log['alignment_rms_px']:.2f} px; step at borders {log['seam']['at_edges']:.3f} MJy/sr"
)
