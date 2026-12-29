# Changelog

## 0.4.2

- Added `--no-provenance` CLI flag to `auto-grade` and `grade` to omit embedded AVM/JSON provenance and sidecar `.json`.
- Expanded `README.md` and `llms.txt` with Provenance & AVM metadata documentation, real-sky FITS fetch recipes, SDR/sequence film examples, and updated `astro-render.bcjordan.com` links.

## 0.4.1

- Updated PyPI/GitHub README with absolute image URLs, live showcase and Free Render API links, and included `llms.txt` in the source distribution.
- Cleaned up documentation, benchmarks, and example scripts for the focused 2D + HDR10 release.

## 0.4.0

One call that needs no settings, fourteen finished styles, and HDR.

Added

- `auto_grade(bands)` for two or three bands. It finds the sky, the white point, the contrast and the color balance from the data. `look=` picks one of ten looks. `linear=True` returns linear light with open highlights.
- Palettes `rgb` (blue, green and red with the Lupton curve), `natural` (the same, then `restrain()`), and `mineral` and `ivory_bronze` as short names. `rgb` is as vivid as the data make it and often fails the neon check.
- Fourteen styles with their own way to print, such as `sapphire_crimson`, `cathedral_dust`, `molten_amber`, `slide_film_1970` and `cobalt_ember`. Some draw grain, glow, spikes or streaks, which are not data. `effects=False` leaves those out. `sapphire_crimson` fails the neon check.
- `linear_to_pq_bt2020`, `linear_to_hlg_bt2020`, `write_hdr_png` with a cICP chunk, and `write_hdr_mp4` for 10-bit HEVC with measured MaxCLL and MaxFALL.
- Command `astro-render auto-grade`.

Changed

- `grade_bands` takes two or three bare arrays, from the shortest wavelength to the longest. Without `tone`, each palette uses the curve that belongs to it. The default picture is the same as in 0.3.0.

There are no new dependencies. HDR films need `ffmpeg` with `libx265`.

## 0.3.0

New default colors that show more of the difference between bands.

Changed

- The default recipe for several bands has new inks (a stronger slate blue, a warmer bone and a deeper copper, all of similar brightness) and a new curve, `tone="ratio"`. On our six nebulae the median share of the band ratio that the color shows rose from 70% to 87%, still with 0.0% neon. Eta Carinae got worse, from 79% to 54%. Pictures made with the default will look different. `tone="agx"` brings back the old curve, but not the old inks.
- The default recipe is slower: 3.4 s instead of 1.9 s on a CPU for a 2160 × 2160 picture.
- `grade_bands` ends with `restrain()` under the ratio curve.

Added

- `grade.finish`, `grade.ratio`, and the options `--shadow` and `--limit`.
- The benchmark compares the shipped default with the default of 0.2.0.

## 0.2.0

Names changed, and the old ones are gone, because 0.1.0 was never published. The check is now `check_render` and `measure_render`, with `RenderLimits`, `CheckResult` and `RenderCheckError`. The command is `astro-render check`. Film functions moved to `astro_render.outreach`.

Changed

- The default recipe for several bands is now the documented one, with equal band gains. The command used to make a paler, overexposed picture.
- Text is checked only on request, and the result says whether it was.
- Zero pixels count as data unless you pass `zero_is_blank=True`. NaN, BLANK and a weight map mark blank pixels.
- The seam check does not run on pictures under 640 pixels, where it raised false alarms.
- The viewer needs the same five source fields in Python and in JavaScript.

Added

- `tone="lupton"`, `grade_bands`, `normalize` and a 1 MB sample.
- PNG files carry their sources, AVM tags and sky position. `read_provenance` reads them back. `write_png` takes `origin="lower"`.
- `mosaic` keeps the main header cards, writes a weight map with `--weight-out`, and has `--step 1` for exact positions.
- `Tile.from_fits` reads a cutout straight from an archive.
- More telescopes are recognized, among them Euclid, Roman, Rubin, ALMA, VLT, Subaru, SDSS, ZTF, Spitzer, WISE, MeerKAT and ASKAP.
- Viewer: larger buttons, stronger borders, messages for missing files, a "Retouched" label.
- Three galaxy fields in the color benchmark, and a test with equal gains and equal lightness.

Fixed

- Sloped backgrounds were matched wrongly when a mosaic's size was not a multiple of 16.
- The text check installs on Python 3.13.

## 0.1.0

First version. Not published.
