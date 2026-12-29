# Prior art

Most of what astro-render does has been done before, often better. This page says where to use something else. It rests on the documentation and papers linked below and on the measurements in [BENCHMARKS.md](../BENCHMARKS.md). It is not an exhaustive survey.

## In short

| Need | Use | Why |
|---|---|---|
| Three bands to RGB in one call, galaxies above all | [Astropy](https://docs.astropy.org/en/stable/visualization/rgb.html) `make_lupton_rgb` or `make_rgb` | Standard, tested, faster on a CPU, and its colors keep the band ratio |
| A figure for a paper, with axes, a scale bar and contours | [APLpy](https://aplpy.github.io) or Astropy's [WCSAxes](https://docs.astropy.org/en/stable/visualization/wcsaxes/) | This package draws no axes |
| Flux-conserving resampling, large mosaics | [reproject](https://reproject.readthedocs.io/en/stable/mosaicking.html), [Montage](http://montage.ipac.caltech.edu/), [SWarp](https://github.com/astromatic/swarp) | Science-grade co-addition. This package makes display mosaics only |
| Aligning Webb or Hubble exposures | [JWST tweakreg](https://jwst-pipeline.readthedocs.io/en/latest/jwst/tweakreg/index.html), DrizzlePac, [SCAMP](https://github.com/astromatic/scamp), Astroalign | They fit distortion, use reference catalogs and handle rotated fields |
| Looking at FITS data | [DS9](https://ds9.si.edu), [CARTA](https://cartavis.org), [Jdaviz](https://jdaviz.readthedocs.io) | Live scaling, regions, cubes, spectra, catalogs. Jdaviz runs in a notebook and knows Webb data |
| Retouching a picture by hand | [PixInsight](https://pixinsight.com), [Siril](https://siril.org), [FITS Liberator](https://noirlab.edu/public/products/fitsliberator/) | Far deeper processing tools, with calibration, stacking and deconvolution |
| Sky browsing | [Aladin Lite](https://aladin.cds.unistra.fr/AladinLite/), [WorldWide Telescope](https://worldwidetelescope.org) | All-sky surveys and coordinates |
| Exploring large cubes in 3D | [yt](https://yt-project.org), [glue](https://glueviz.org), [ParaView](https://www.paraview.org), [napari](https://napari.org) | Simulation grids, linked selections, isosurfaces, clipping, cubes larger than memory |
| Flying through the Universe | [OpenSpace](https://www.openspaceproject.com) | A real rendering engine with spacecraft, planets and surveys |
| Colors that avoid neon in nebulae, a test that says so, and a page that lists the sources | astro-render | The part we did not find elsewhere |

## Color

**Astropy.** `make_lupton_rgb` implements Lupton et al. (2004). It scales the three channels by one factor, so ratios between bands, and therefore colors, survive in bright regions. That is a scientific advantage over a per-channel curve. In our ramp test its hue moved 7.7 degrees over 20 stops, against 24.8 for AgX, and it kept visible change over 15.6 stops, against 13.5. It also kept more lightness range in highlights on all nine test fields, and its colors told the band ratio better than our default on five. Use it when color has to carry a measurement. `tone="lupton"` here is the same curve and agrees with Astropy's within one 8-bit level.

What it does not choose is the color of each band. Red, green and blue primaries give neon wherever one line dominates, which is common in nebulae. With equal band gains and equal lightness, Lupton RGB failed our check on all six nebulae, and so did AgX with RGB primaries. With the inks of version 0.2.0 both curves passed. **The inks do most of the work.** The stronger inks of version 0.3.0 also need a limit on chroma: on their own, with the Lupton curve, they passed on three of six. On galaxies there was less to fix: Lupton RGB passed on two of three fields, and muted inks removed real color. Applying `restrain()` to a Lupton RGB picture also passed everywhere, and showed the band ratio better than our default on four of nine fields.

**[multicolorfits](https://pypi.org/project/multicolorfits/)** already tints single images with any color and adds them. It is the closest relative of `develop`. It leaves the choice of colors and the checking to the user. **[Trilogy](https://www.stsci.edu/~dcoe/trilogy/)** scales many filters into RGB automatically. **[STIFF](https://github.com/astromatic/stiff)** (Bertin 2012) turns very large FITS images into TIFF, with careful treatment of display gamma and of color saturation in faint and bright regions. **[APLpy](https://aplpy.github.io)** (Robitaille and Bressert 2012) makes three-color images from FITS files and places them in finished figures with coordinates.

**AgX** was designed by Troy Sobotka and is widely used in computer graphics. The polynomial used here is Benjamin Wrensch's fit. **OKLab** is by Björn Ottosson. Perceptually even color maps are the subject of Crameri et al. (2020). Rector et al. (2007, 2017) describe how professional image makers assign color by hand, including the choice of hues that work together. Our palettes encode one such taste.

## Mosaics

On three Webb pointings, reproject with `match_background=True` left a step of 0.012 MJy/sr at tile borders. astro-render left 0.011. The difference is not meaningful, and reproject took 2.4 s where the full procedure here took 26 s. What the extra time buys is star matching: the pointings disagreed by 0.75 pixels in their headers and by 0.12 afterwards. If your headers already agree, use reproject.

The star matching votes on one offset and refines it. It can add a turn and a scale. It does not model distortion. SCAMP, tweakreg and Astroalign are the established tools for that.

## Sources

The [Astronomy Visualization Metadata](https://github.com/astrofrog/pyavm) standard stores telescope, instrument, band and color assignment inside JPEG and PNG files, and observatories use it. `write_png` writes these tags and the sky position, and PyAVM reads them. AVM travels with the file, which a web page's table does not. The viewer does not read AVM yet. Its own rule is narrower: a measured picture without a telescope, program, instrument, filter and date is refused, and a simulated picture may not name a telescope as its source.

## Checking

We searched for tools that measure whether an astronomical picture contains neon color, clipped highlights, tile edges or stray text, and that fail a build when it does. We found none. That is a statement about our search. The limits are an editorial choice, and the palettes and the check share an author, so passing it is partly circular.

## Not in this package

Calibration, photometry, deconvolution, noise reduction, star removal, distortion fitting, all-sky projections, 3D volume rendering and spectral fitting.
