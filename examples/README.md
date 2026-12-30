# Examples

- `quickstart.py` grades three small images that come with the package. No download, a few seconds.
- `three_bands.py` makes the same picture at full resolution from the public archive.
- `join_tiles.py` joins three public Webb pointings of Pa 30 and prints how well their stars agree.
- `roman_wfi.py` stitches NASA Roman Space Telescope WFI `.asdf` exposures into SDR and 16-bit HDR10 plates with AVM provenance.
- `viewer/` is the list and the pictures for a viewer with five objects. Build it with `astro-render viewer-build site examples/viewer/assets examples/viewer/objects.json --inline`.

`three_bands.py` and `join_tiles.py` need `pip install 'astro-render[remote]'`. `roman_wfi.py` needs `pip install 'astro-render[roman]'`.

The model views are simulations. Their captions say what is illustrative. Color strength was lowered with `restrain()` in all ten films and in the Cassiopeia A stills. In the three data views of Eta Carinae the star's overloaded core was drawn in by hand, and the viewer marks them as retouched.
