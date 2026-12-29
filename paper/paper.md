---
title: 'astro-render: restrained color, checked pictures and traceable sources for astronomy'
tags:
  - Python
  - astronomy
  - visualization
  - color
  - provenance
authors:
  - name: Brian Jordan
    affiliation: 1
affiliations:
  - name: Independent
    index: 1
date: 28 December 2026
bibliography: paper.bib
---

# Summary

`astro-render` turns telescope images into display pictures. It assigns each band an ink from a small set of muted palettes, adds the layers in linear light, and applies one tone curve. A second step measures the finished picture and reports neon color, clipped highlights, straight brightness steps and, on request, stray text. A mosaic tool aligns overlapping images on their stars before it joins them. Pictures carry their telescope, instrument, filters, dates and sky position in the file. A small web component shows several views of an object with a table of those sources, and keeps pictures from telescope data apart from simulated ones.

We tested the color choices on nine public three-band data sets with equal band gains and equal mean lightness. On six nebulae, red, green and blue primaries failed our neon check with both tone curves, and the default recipe passed on all nine fields. Its colors showed 87% of the ratio between bands on the median nebula, against 84% for a Lupton composite, but less than that composite on five of the nine fields. It weakens real color in galaxies.

# Statement of need

The composite of @lupton2004 is the standard automatic way to make color from three bands, and Astropy provides it [@astropy2022]. It scales all channels by a common factor, so band ratios survive in bright regions. It says nothing about which color each band should have. With red, green and blue primaries, a region dominated by one emission line becomes saturated green or blue. @rector2007 and @rector2017 describe how professionals choose hues and adjust them by eye. Many pictures now come out of scripts that no one adjusts, and a script needs a default that holds and a test that can fail.

Provenance has a similar gap in practice. Standards exist for image metadata, but a web page can still show a rendering beside an observation without saying which is which.

`astro-render` addresses these two points for people who produce outreach pictures, paper figures and project pages in Python.

# State of the field

Color. Astropy offers `make_lupton_rgb` and `make_rgb`. Trilogy [@coe2012] scales many filters into RGB automatically, and STIFF [@bertin2012] converts large FITS images with control of gamma and color saturation. APLpy [@robitaille2012] makes three-color images and publication figures with coordinates. The `multicolorfits` package [@multicolorfits] tints single images with chosen colors and adds them, which is the same basic operation as ours. Work on color maps has long argued for perceptual evenness [@crameri2020].

Mosaics. Montage [@jacob2009], SWarp and `reproject` [@reproject] are made for scientific co-addition. The Webb pipeline [@tweakreg], SCAMP and Astroalign [@beroiz2020] align images on stars.

Interactive tools. Jdaviz [@jdaviz] shows and analyzes images, cubes and spectra in notebooks. DS9 and CARTA serve analysis on the desktop and on servers. yt [@turk2011] renders simulation volumes, and glue, napari and ParaView show general cubes. Siril [@richard2024] is open source and scriptable. PixInsight and FITS Liberator are established for manual work. WorldWide Telescope [@rosenfield2018] and Aladin Lite show the sky, and OpenSpace [@bock2019] renders in three dimensions.

Provenance. Astronomy Visualization Metadata, readable with PyAVM [@pyavm], embeds sources and color assignment in image files. `astro-render` writes it.

These tools are better than `astro-render` at what they do. We did not find one that tests a finished astronomical picture against color limits, or a viewer that refuses a picture from telescope data without its sources. That reflects our search and may be incomplete.

# Methods

**Color.** Palettes are defined in OKLab [@ottosson2020] as lightness, chroma and hue. Single images pass through a ramp whose neighboring nodes are joined by straight lines in OKLab. Several images are each multiplied by an ink in linear light and added. The sum goes through the default curve, AgX [@sobotka], an exponential shoulder curve or the curve of @lupton2004. The default curve multiplies all channels of a pixel by one factor, set by an asinh stretch of its luminance, so the mix of inks survives. It then adds chroma in dark parts and rolls off toward white at the edge of the gamut. `restrain()` lowers chroma in a finished picture while keeping its lightness, with a tighter limit for pink, violet, blue, teal and green than for warm hues.

**Check.** A pixel counts as neon when its lightness is above 0.35 and its chroma above 0.08 in one of four hue ranges. Limits apply to the share of the frame in each range and to neon as a share of lit pixels. The seam test looks for a step at one row or column that agrees across four neighboring blocks and persists 16 pixels away. It does not run on pictures under 640 pixels, where it gave false alarms.

**Mosaics.** Tiles are resampled once with a cubic spline. Sky positions are computed every 16 pixels and interpolated, and each run records the error of doing so. Computing every pixel is an option. Round, compact sources are matched by voting on a common offset, then refined with a robust fit. Tiles with too few matches raise an error. Additive background differences are solved together from block medians in the overlaps. The log keeps file checksums, shifts, scatter and header provenance.

**Viewer.** The viewer is one JavaScript file without dependencies. Each view is labeled as telescope data or as simulated, and as retouched if parts were drawn in by hand. The same rules run in Python and in the browser. It was tested in headless Chromium at 1440, 820 and 390 pixels wide, with no console errors and no outside requests.

# Results

![Four ways to color four of the nine fields. Bands, black and white points, band gains and mean lightness are the same along each row. Neon is the share of lit pixels with a strong pink, violet, cyan, blue or green. Ratio readable is the share of the variance in the short-to-long band ratio that the color still shows.](figures/fig1_inks_and_curves.jpg)

**Color.** Six fields are nebulae: Pa 30, Cassiopeia A and SN 1987A from Webb, Cassiopeia A from Chandra, and the Crab Nebula and Eta Carinae from Hubble. Three are fields in which color has a physical meaning: M51 from Hubble, and NGC 1566 and the cluster SMACS J0723 from Webb. Those three were chosen before any of them had been graded. Two tone curves were crossed with two sets of inks. The bands had equal gains, and one exposure factor per picture gave every method the same mean OKLab lightness.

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

The last two columns are medians over all nine fields. With RGB primaries every curve failed on all six nebulae. The default passed on all nine fields, and its median share of readable band ratio on the nebulae was 87%, against 70% for the default of version 0.2.0 and 84% for Lupton RGB. It was tuned on these six nebulae, so that number is a fit, not a test. Four results speak against it. It showed the ratio less well than Lupton RGB on five of nine fields. On Eta Carinae it fell from 79% to 54%. Its highlights had a narrower range than Lupton's on all nine. In M51 it paled blue star-forming arms, although Lupton RGB passed there. Applying `restrain()` to the Lupton RGB picture passed on all nine fields and showed the band ratio better than the default on four. We recommend Lupton RGB for galaxies, and the default for line emission and X-rays, where the colors are assigned in any case.

An earlier version of this test used unequal band gains. That was misleading: with a weak middle band, Lupton RGB fails on all three galaxy fields as well. Both sets of results are in the repository.

Lupton's curve also drifted less in hue along a brightness ramp, by 7.7 degrees against 24.8 for AgX and 26.1 for the default curve.

![Three Webb pointings of Pa 30 before and after matching. Star scatter, and the brightness step at tile borders for four methods.](figures/fig2_joining_tiles.jpg)

**Mosaics.** On three Webb MIRI pointings, 67 matched stars disagreed by 0.75 pixels rms with header positions and by 0.12 pixels after a shift per tile. Stars held out of the fit gave the same 0.12. The median step at tile borders fell from 0.210 to 0.011 MJy/sr. `reproject` with background matching reached 0.012 in a tenth of the time, so the seam result is not an advantage of this package.

![Five objects in gray scale, in assigned color and as models. The models are simulations. The core of Eta Carinae is drawn in where marked.](figures/fig3_five_objects.jpg)

![The viewer on a wide screen and on a phone.](figures/fig4_viewer.jpg)

![Time per picture of 2160 by 2160 pixels.](figures/fig5_time_per_picture.png)

**Speed.** The default recipe took 3.41 s on a CPU with eight virtual cores for a 2160 by 2160 picture, percentiles included. Lupton's curve alone took 0.94 s here and 0.24 s in Astropy. On an NVIDIA L4 the default recipe took 0.10 s, including both copies. Local contrast is slow on a CPU, at 6.7 s, and took 0.11 s on the L4.

# Limitations

The color limits were chosen by the author on pictures of nebulae. The palettes were designed to the same taste, and the limit in `restrain()` lies below the limit of the check, so a pass by either is expected. The informative result is the comparison between inks and curves. Nine fields are few. No panel of viewers judged the pictures. The measure of how well color shows the band ratio is ours, and it covers only the brightest fifth of the pixels.

The seam test has false alarms on real straight edges. Output is not suitable for photometry. Star matching models a shift, or a shift with a turn and scale, but no distortion. The viewer does not read AVM. The models in the example gallery were rendered elsewhere, and many of their details are illustrative.

# Availability

The source is at <https://github.com/bcjordan/astro-render> under the MIT license. All input images are public. `benchmarks/` contains the scripts and the results behind every number, and an automatic check keeps the tables in step with them.

# Acknowledgments

This work uses public data from the NASA/ESA/CSA James Webb Space Telescope and the NASA/ESA Hubble Space Telescope, obtained from MAST, and from the Chandra X-ray Observatory, obtained from HEASARC.

# References
