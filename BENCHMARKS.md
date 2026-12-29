# Benchmarks

Every table is written by [benchmarks/tables.py](benchmarks/tables.py) from the JSON files in [benchmarks/results](benchmarks/results). The input is public, and the scripts download it.

## Color on nine public fields

![Four ways to color four fields](paper/figures/fig1_inks_and_curves.jpg)

Six fields are nebulae: Pa 30, Cassiopeia A and SN 1987A from Webb, Cassiopeia A from Chandra, the Crab Nebula and Eta Carinae from Hubble. Three are fields where color has a meaning: the spiral galaxy M51 from Hubble, and NGC 1566 and the galaxy cluster SMACS J0723 from Webb. These three were chosen, with their crops and bands, before any of them had been graded.

Everything except the curve and the inks is held equal.

- **Planes.** Black is the 20th percentile of each band and white the 99.7th.
- **Band gains.** All three bands get the same gain, in every row of the first table.
- **Brightness.** The target is the mean OKLab lightness of the default of version 0.2.0. Every other method, the present default included, gets one exposure factor for all bands to reach it. The script stops if any picture misses by 0.01 or more.
- **The default row is the shipped recipe** with that one exposure factor. As shipped, without the factor, it also passes on all nine fields with 0.0% neon, and the median ratio readable is 87% for the nebulae and 87% for the galaxies.

<!-- table colour -->
| Method | Nebulae passed | Neon, median | Galaxies passed | Neon, median | Ratio readable | Highlight range |
|:--|--:|--:|--:|--:|--:|--:|
| linear RGB | 0 of 6 | 29.3% | 1 of 3 | 5.5% | 81% | 0.09 |
| asinh RGB | 0 of 6 | 23.3% | 2 of 3 | 0.5% | 86% | 0.19 |
| Lupton curve, RGB primaries | 0 of 6 | 26.6% | 2 of 3 | 4.0% | 84% | 0.32 |
| Lupton curve, inks of 0.2.0 | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 35% | 0.18 |
| Lupton curve, mineral inks | 3 of 6 | 3.4% | 3 of 3 | 0.2% | 79% | 0.19 |
| AgX curve, RGB primaries | 0 of 6 | 33.1% | 2 of 3 | 2.5% | 92% | 0.13 |
| AgX curve, inks of 0.2.0 (old default) | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 72% | 0.10 |
| AgX curve, mineral inks | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 90% | 0.08 |
| ratio curve, RGB primaries | 0 of 6 | 16.5% | 3 of 3 | 0.1% | 93% | 0.11 |
| ratio curve, mineral inks (default) | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 87% | 0.11 |
| Lupton curve, RGB primaries, then `restrain()` | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 81% | 0.32 |
<!-- end -->

Neon is the share of lit pixels with OKLab lightness above 0.35 and chroma above 0.08 in a pink, violet, blue, teal or green hue. A picture fails above 5%, or if one hue family covers more than 0.5% of the frame (2% for blue). Highlight range is the spread of lightness in the brightest 0.5% of pixels. Ratio readable is the share of the variance in the ratio of the shortest to the longest band that can be read back from the color, for the brightest fifth of the pixels. The last two columns are medians over all nine fields.

What it shows:

- **Muted inks remove the neon.** With RGB primaries, every curve fails on all six nebulae. The inks of 0.2.0 pass with both curves. The mineral inks of 0.3.0 are stronger, and need the chroma limit of `restrain()`, which the default recipe applies at its end.
- **The new default shows more than the old one.** The median over the nebulae is 87%, against 70% for the default of 0.2.0 and 84% for Lupton RGB. It beat the old default on eight of nine fields.
- **Eta Carinae got worse, from 79% to 54%.** Most of the pixels that count there are nearly black, and the new curve gives them little color. Lupton RGB shows 84%.
- **It does not beat Lupton RGB everywhere.** Lupton RGB shows the ratio better on five of nine fields, and has a wider highlight range on all nine.
- **Galaxies do not need this treatment.** Lupton RGB passes on M51 and NGC 1566. The default pales the blue arms of M51 and shows only 59% of the band ratio in NGC 1566.
- **`restrain()` after Lupton RGB remains a good choice.** It passes everywhere, shows the ratio better than the default on four of nine fields, and has a wider highlight range on all nine. It keeps the green and magenta look of an RGB composite, which some people dislike. That is taste, not a measurement.
- A pass by the default or by `restrain()` is expected, because their color limits sit below the limits of the check.

The inks and the curve of 0.3.0 were tuned on the six nebulae in this table, with this measure and by eye. Their score there is therefore a fit, not a test. The three galaxy fields were not used for tuning.

Neon and ratio readable, field by field:

<!-- table fields -->
| Neon / ratio readable | Lupton curve, RGB primaries | AgX curve, inks of 0.2.0 (old default) | ratio curve, mineral inks (default) | Lupton curve, RGB primaries, then `restrain()` |
|:--|--:|--:|--:|--:|
| Pa 30 | 10.3% / 63% | 0.0% / 74% | 0.0% / 83% | 0.0% / 54% |
| Cas A | 32.0% / 84% | 0.0% / 62% | 0.0% / 85% | 0.0% / 77% |
| Cas A, X-ray | 28.9% / 97% | 0.0% / 78% | 0.0% / 94% | 0.0% / 95% |
| Crab Nebula | 58.8% / 96% | 0.0% / 67% | 0.0% / 89% | 0.0% / 87% |
| Eta Carinae | 24.3% / 84% | 0.0% / 79% | 0.0% / 54% | 0.0% / 85% |
| SN 1987A | 9.4% / 80% | 0.0% / 66% | 0.0% / 90% | 0.0% / 79% |
| M51 | 4.0% / 96% | 0.0% / 72% | 0.0% / 87% | 0.0% / 95% |
| NGC 1566 | 0.4% / 81% | 0.0% / 38% | 0.0% / 59% | 0.0% / 80% |
| SMACS J0723 | 10.2% / 82% | 0.0% / 76% | 0.0% / 91% | 0.0% / 81% |
<!-- end -->

### Unequal band gains

Version 0.1.0 compared recipes whose bands had different gains. That changes the answer, so here is the same test with gains of 1.3, 0.45 and 1.0 for six combinations. These gains were chosen by eye for Cassiopeia A in version 0.1.0. A weak middle band turns galaxies violet with RGB primaries: RGB primaries now fail on all three with every curve.

<!-- table uneven -->
| Method | Nebulae passed | Neon, median | Galaxies passed | Neon, median | Ratio readable | Highlight range |
|:--|--:|--:|--:|--:|--:|--:|
| Lupton curve, RGB primaries | 0 of 6 | 38.2% | 0 of 3 | 56.7% | 91% | 0.22 |
| Lupton curve, mineral inks | 1 of 6 | 15.1% | 1 of 3 | 9.1% | 87% | 0.17 |
| AgX curve, RGB primaries | 0 of 6 | 60.7% | 0 of 3 | 68.2% | 93% | 0.11 |
| AgX curve, mineral inks | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 92% | 0.10 |
| ratio curve, RGB primaries | 0 of 6 | 61.4% | 0 of 3 | 65.2% | 96% | 0.10 |
| ratio curve, mineral inks | 6 of 6 | 0.0% | 3 of 3 | 0.0% | 91% | 0.11 |
<!-- end -->

The mineral inks with the Lupton curve have no chroma limit, and fail on seven of nine.

## Tone curves on a gray and an orange ramp

<!-- table curves -->
| Curve | Stops with visible change | Hue drift, degrees |
|:--|--:|--:|
| linear | 8.7 | 61.5 |
| Lupton, stretch 0.5, Q 8 | 15.6 | 7.7 |
| AgX | 13.5 | 24.8 |
| ratio | 11.7 | 26.1 |
| filmic | 11.3 | 15.5 |
<!-- end -->

Input spans 20 stops. A stop counts as visible when it changes OKLab lightness by more than 0.015. Our Lupton curve agrees with Astropy's within one 8-bit level on all nine fields.

## Joining tiles

![Three Webb pointings before and after matching](paper/figures/fig2_joining_tiles.jpg)

Three Webb MIRI F770W pointings of Pa 30, program 9111, on a grid of 0.11 arcseconds per pixel.

<!-- table stars -->
| Measure | Value |
|:--|--:|
| Stars matched | 67 |
| Scatter with header positions only | 0.75 px rms |
| Scatter after matching | 0.12 px rms |
| Scatter on stars left out of the fit | 0.12 px rms |
| Two moved tiles compared with each other, never fitted | 0.02 px offset, 0.08 px rms |
<!-- end -->

<!-- table mosaic -->
| Method | Step at tile borders, MJy/sr | Same measure elsewhere | Seconds |
|:--|--:|--:|--:|
| Header positions, no matching | 0.210 | 0.008 |  |
| reproject | 0.214 | 0.008 | 2.3 |
| reproject, `match_background=True` | 0.012 | 0.008 | 2.4 |
| astro-render, star matching included | 0.011 | 0.008 | 26.3 |
<!-- end -->

One field and one filter. Fields with few stars or bright nebulosity will do worse, and `build_mosaic` raises `AlignmentError` when too few stars match.

Sky positions are exact every 16 pixels and interpolated between. The largest error, measured at the points halfway between, was 0.00000002 pixels on this mosaic. Strong distortion would raise it. The log of each run gives its own value, and `step=1` computes every pixel exactly.

## Speed

![Time per picture on a CPU and a GPU](paper/figures/fig5_time_per_picture.png)

Seconds per square picture, median of five runs after one warm-up. CPU: x86-64 with eight reserved virtual cores. GPU: NVIDIA L4. GPU times exclude the two copies listed in the last rows.

<!-- table speed -->
| Step | CPU 1024 | CPU 2160 | CPU 4096 | L4 1024 | L4 2160 | L4 4096 |
|:--|--:|--:|--:|--:|--:|--:|
| default recipe, three bands | 0.63 | 3.41 | 12.27 | 0.0126 | 0.0890 | 0.34 |
| ratio curve only | 0.34 | 1.84 | 6.39 | 0.0081 | 0.0486 | 0.18 |
| AgX curve only | 0.12 | 0.93 | 3.63 | 0.0039 | 0.0340 | 0.12 |
| Lupton curve only | 0.19 | 0.94 | 3.49 | 0.0034 | 0.0172 | 0.0625 |
| filmic curve only | 0.27 | 1.43 | 5.23 | 0.0034 | 0.0237 | 0.0872 |
| AgX curve with local contrast | 0.79 | 6.74 | 46.03 | 0.0100 | 0.0941 | 0.55 |
| one band through a palette | 0.0563 | 0.46 | 1.25 | 0.0022 | 0.0082 | 0.0290 |
| restrain | 0.20 | 1.23 | 4.80 | 0.0038 | 0.0357 | 0.14 |
| astropy make_lupton_rgb | 0.0329 | 0.24 | 0.73 |  |  |  |
| astropy make_rgb, asinh | 0.0477 | 0.26 | 0.93 |  |  |  |
| picture check, no text | 0.39 | 0.91 | 1.61 |  |  |  |
| reproject (this package, cubic) | 0.26 | 1.10 |  |  |  |  |
| reproject_interp (bicubic) | 0.81 | 3.35 |  |  |  |  |
| copy three bands to the GPU |  |  |  | 0.0018 | 0.0101 | 0.0458 |
| copy the picture back |  |  |  | 0.0004 | 0.0015 | 0.0219 |
<!-- end -->

The largest difference between CPU and GPU was 4.2e-7 on a scale of 0 to 1. Timings vary between machines and runs by tens of percent.

## The check itself

It is deliberately simple and can be wrong in both directions.

- The seam check looks for a step at one row or column that four neighboring blocks agree on. In small pictures one filament can do that. On the nine fields it raised no false alarm at full size. Below 640 pixels it did, in four of them, so it does not run there and the result says `seam_checked=False`.
- Straight edges in the sky can count as a seam in larger pictures too. The lower rim of the Homunculus did, in a film of Eta Carinae.
- Text is looked for only if you ask, with the `ocr` extra. The result says whether it was, in `text_checked`.
- The color limits were set by eye on pictures of nebulae from this project.

## Reproduce

```sh
python -m pip install '.[bench,dev]'
python benchmarks/fetch_fields.py fields            # reads only the pixels inside each crop
python benchmarks/compare_rgb.py fields benchmarks/results/colour.json pictures
python benchmarks/measure_speed.py benchmarks/results/speed.json
python benchmarks/figures.py fields pictures --only 1 2 3 4 5
python benchmarks/tables.py
```

`--cuda` on the second and third script needs the `cuda` extra and a CUDA 12 device. Versions used: Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3, reproject 0.21.0, CuPy 14. The mosaic results were measured with version 0.2.0, whose mosaic code is the same.
