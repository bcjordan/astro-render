"""Three small Webb images of Cassiopeia A, installed with the package, to one picture."""

import astro_render as ar

bands = [(ar.Tile.from_fits(path), ink) for ink, path in ar.sample_files().items()]
picture = ar.auto_grade([(tile.data, ink) for tile, ink in bands], bits=8)

sources = dict(kind="measured", layers=[dict(ink=ink, **tile.meta) for tile, ink in bands])
ar.write_png("cassiopeia_a.png", picture, origin="lower", provenance=sources, wcs=bands[0][0].wcs)

result = ar.measure_render(picture)
print(result.passed, result.codes, f"{result.neon_of_lit_pct:.1f}% neon")
