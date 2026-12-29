"""The same picture as quickstart.py at full resolution. Reads about 150 MB from the public archive.

Needs the remote extra. Only the pixels inside the cutout are downloaded, not the whole files."""

import astro_render as ar

ARCHIVE = "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/jw01947/L3/t/o001/jw01947-o001_t010_miri_{}_i2d.fits"
BANDS = [("f770w", "accent"), ("f1280w", "core"), ("f2100w", "gas")]  # file, ink
RA, DEC = 350.8662, 58.8130

grid = ar.tan_grid(RA, DEC, 3000, 0.112)
layers, sources = [], []
for band, ink in BANDS:
    tile = ar.Tile.from_fits(ARCHIVE.format(band), cutout=(RA, DEC, 340))
    layers.append((ar.reproject(tile.data, tile.wcs, grid)[0], ink))
    sources.append(dict(ink=ink, **tile.meta))
rgb, _ = ar.grade_bands(layers)
picture = ar.to8(rgb)
record = dict(kind="measured", layers=sources)
ar.write_png("cassiopeia_a_full.png", picture, origin="lower", provenance=record, wcs=grid)
print(ar.check_render(picture))
