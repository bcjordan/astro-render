# astro-render

Align, stitch, and compose multi-band FITS datasets across telescopes into color-graded stills and HDR video, check results automatically, and embed AVM provenance.

[Live Showcase](https://astro-render.bcjordan.com) · [Free Render API](https://render.spacedarkroom.com/v1/render?target=M51&look=obsidian_prism) · [PyPI](https://pypi.org/project/astro-render/) · [LLM Instructions (`llms.txt`)](https://astro-render.bcjordan.com/llms.txt) · [Benchmarks](https://github.com/bcjordan/astro-render/blob/main/BENCHMARKS.md) · [Prior art](https://github.com/bcjordan/astro-render/blob/main/docs/PRIOR_ART.md) · [Paper](https://github.com/bcjordan/astro-render/blob/main/paper/paper.md) · MIT

![Cassiopeia A and M51 with Lupton RGB, with the default recipe, and with Lupton RGB followed by restrain()](https://astro-render.bcjordan.com/img/readme_colour.jpg)

<details>
<summary><b>Copy LLM instructions (paste into your coding assistant)</b></summary>

Full one-page Markdown reference: [llms.txt](https://astro-render.bcjordan.com/llms.txt).

```text
Use astro-render 0.6.0 (`pip install astro-render`, Python 3.11+).
- Input bands: 2-D linear arrays on one grid, ordered shortest to longest wavelength. Save FITS/ASDF outputs with `origin="lower"`.
- Roman Space Telescope WFI ASDF (`pip install astro-render[roman]`): `tile = ar.Tile.from_asdf("..._cal.asdf", cutout=(ra, dec, arcsec))`; `res = ar.roman_mosaic(paths, look="obsidian_prism", bits=8, hdr_png="still.png")`.
- 2D auto-grade: `rgb = ar.auto_grade(bands, bits=8)` or `look="obsidian_prism" | "natural" | "prism" | "cathedral_void" | "molten_void" | "slide_1970_void" | "deep_space_void"`. Use `black=1.5` when nebula fills the frame.
- 2D palettes: `rgb, _ = ar.grade_bands(bands, palette="mineral" | "natural" | "rgb" | "sapphire_crimson" | ...)`
- 10-bit HDR10: `light = ar.auto_grade(bands, linear=True)`; `ar.write_hdr_png("still.png", light, origin="lower")`; `ar.write_hdr_mp4("film.mp4", frames, fps=24, transfer="pq")`
- Quality check: `ar.check_render("out.png")` (fails on >5% neon or clipped highlights).
- Hosted Free Render API (generous free limits, no key): `GET https://render.spacedarkroom.com/v1/render?target=M51&look=obsidian_prism` (or `ra`, `dec`, `fov`, `survey=panstarrs|legacy|2mass`). Full spec at https://astro-render.bcjordan.com/llms.txt.
```

</details>

## Try without installing (Free Render API)

Send a target name or sky coordinates and get back a graded PNG — no account or API key required:

```sh
curl "https://render.spacedarkroom.com/v1/render?target=M51&look=obsidian_prism" -o m51.png
curl "https://render.spacedarkroom.com/v1/render?ra=202.47&dec=47.2&fov=0.2&survey=panstarrs&look=auto" -o m51.png
```

## Quickstart

Python 3.11 or newer.

```sh
pip install astro-render      # or, in a checkout: python -m pip install .
```

This grades three small Webb images of Cassiopeia A. They come with the package (1 MB), so nothing is downloaded.

```python
import astro_render as ar

bands = [(ar.Tile.from_fits(path), ink) for ink, path in ar.sample_files().items()]
picture = ar.auto_grade([(tile.data, ink) for tile, ink in bands], bits=8)

sources = dict(kind="measured", layers=[dict(ink=ink, **tile.meta) for tile, ink in bands])
ar.write_png("cassiopeia_a.png", picture, origin="lower", provenance=sources, wcs=bands[0][0].wcs)

result = ar.measure_render(picture)
print(result.passed, result.codes, f"{result.neon_of_lit_pct:.1f}% neon")
```

It prints `True () 0.0% neon`. The PNG carries its telescope, instrument, filters, dates and sky position as [AVM](https://github.com/astrofrog/pyavm) metadata. [examples/three_bands.py](https://github.com/bcjordan/astro-render/blob/main/examples/three_bands.py) grades the same data at full resolution from the public archive.

## Grade

`auto_grade(bands)` takes two or three bands on one grid, from the shortest wavelength to the longest, and needs no settings.

```python
picture = ar.auto_grade([f770w, f1280w, f2100w], look="obsidian_prism", bits=8)
```

| `look=` | Gives |
|:--|:--|
| `None` | the plain grade |
| `obsidian_prism`, `natural`, `prism`, `cathedral_void`, `molten_void`, `slide_1970_void`, `deep_space_void` | seven sets of colors on true black |
| `projection_print`, `large_format`, `painted_sky` | glow, grain, lens flares or brush strokes, which are not in the data |

If cloud fills the whole field, pass `black=1.5` or so. Without empty sky the grade would take the darkest cloud for sky.

`grade_bands(bands, palette=...)` is the other way in, with levels and curves you can set. It returns the picture and its black and white points.

| `palette=` | Gives |
|:--|:--|
| `mineral` (default) | copper, bone and slate blue |
| `rgb` | blue, green and red with the Lupton curve |
| `natural` | the same, with only the colors that are too strong turned down |
| `sapphire_crimson`, `cathedral_dust`, `molten_amber`, `archival_1980` | film styles with glow, and spikes or streaks on bright stars |
| `slide_film_1970`, `cobalt_ember`, `verdigris_amber`, `cinnabar_ink`, `glass_plate`, `cyanotype_plate`, `nordic_glacial`, `terracotta_sage`, `titanium_mono`, `velvet_brass` | ink styles, some with grain |
| `solar_prominence`, `ivory_bronze`, `silver_gold_darkroom`, `blackbody_natural` | ramps, best for one band |

`rgb` and `sapphire_crimson` are vivid and usually fail the neon check. `effects=False` leaves out glow, grain, spikes and streaks. Preview all 25 looks and palettes on real Webb and Hubble data at [astro-render.bcjordan.com/#styles](https://astro-render.bcjordan.com/#styles).

## HDR

```python
light = ar.auto_grade(bands, linear=True)  # highlights rise above display white
ar.write_hdr_png("still.png", light, origin="lower")  # 16 bits, BT.2020, PQ
ar.write_hdr_mp4("film.mp4", frames, fps=24)  # 10-bit HDR10, with measured light levels
```

Pass `codec="av1"` for AV1 or `transfer="hlg"` for hybrid log-gamma. FFmpeg reads the frames once through a pipe. It probes NVENC first and falls back to `libx265` for HEVC or `libsvtav1` for AV1. Set `encoder="libx265"` to keep the software encoder. The preset and quality controls depend on the encoder. Leave room for two compressed files while the writer adds HDR10 metadata and moves the MP4 index to the front.

`ar.verify_hdr_stream("film.mp4")` checks tags and decodes the video with FFmpeg. Pass a fresh iterable of the original frames as the second argument to check light levels, luma PSNR, SSIM and dark gradients. Use the same transfer and white level as the writer. See [the measured tradeoffs](BENCHMARKS.md#streaming-hdr-video).

For multi-band float32 CuPy inputs, `ar.grade_bands` fuses the ratio, AgX and Lupton recipes when local contrast is off. `codes, levels = ar.grade_fused_cuda(bands, transfer="pq", bits=10, frame=0)` produces dithered full-range RGB codes from a display grade. Increment `frame` for each picture. The movie writer takes floating-point RGB and handles its own limited-range packing.

## Which colors to use

The default recipe of `grade_bands` uses copper, warm bone and slate blue instead of red, green and blue. We measured neon, and how much of the ratio between bands the color still shows, on nine public fields with equal band strengths and equal mean lightness.

| Your picture | Use |
|:--|:--|
| Emission lines or X-rays, where no color is real | the default recipe |
| Galaxies and clusters, where blue and red mean something | `palette="natural"`, or `palette="rgb"` for the bare Lupton curve |
| Any RGB picture that came out too vivid | `ar.restrain(rgb)` |

Lupton RGB failed our neon check on all six nebulae and passed on two of the three galaxy fields. The default recipe passed on all nine with 0.0% neon. Across the nebulae its colors show 87% of the band ratio (median), against 84% for Lupton RGB and 70% for our 0.2.0 default. Field by field it beat Lupton RGB on four of nine, and it did worst on Eta Carinae, 54% against 84%. It makes the blue arms of M51 much paler, so galaxies keep their own recipe. The check and the inks share an author, so a pass is partly circular. [All numbers](https://github.com/bcjordan/astro-render/blob/main/BENCHMARKS.md#color-on-nine-public-fields).

## Provenance & AVM metadata

In Python, provenance is **opt-in**: `ar.write_png("out.png", picture, origin="lower")` writes a plain PNG, while passing `provenance=` and `wcs=` embeds both a JSON record (readable with `ar.read_provenance("out.png")`) and a standard [AVM 1.2](https://github.com/astrofrog/pyavm) XMP packet readable by PyAVM, Aladin, and image editors:

```python
ar.write_png("out.png", picture, origin="lower", provenance=sources, wcs=wcs)
record = ar.read_provenance("out.png")  # None if written without provenance
```

The CLI (`auto-grade` and `grade`) embeds provenance and writes a sidecar `.json` by default; pass `--no-provenance` to omit both.

## Command line

```sh
astro-render auto-grade f770w.fits f1280w.fits f2100w.fits --look obsidian_prism -o casa.png
astro-render grade --palette natural --layer accent=f770w.fits --layer core=f1280w.fits --layer gas=f2100w.fits -o natural.png
astro-render check casa.png
astro-render mosaic tile1.fits tile2.fits tile3.fits --scale 0.11 -o joined.fits --weight-out weight.fits
astro-render viewer-build site assets objects.json --inline
```

`grade` without options makes the default recipe. `--tone agx` brings back the curve of 0.2.0, but not its inks. `check` exits with 1 if anything fails, so it works in a build. It does not look for text unless you add `--text`, and the report says whether it looked.

## Joining images

![Three Webb pointings of Pa 30 before and after matching](https://astro-render.bcjordan.com/img/readme_mosaic.jpg)

`mosaic` matches stars and backgrounds, joins the tiles, and keeps the telescope, instrument, filter, unit and date in the output header. Sky positions are computed exactly every 16 pixels and interpolated between. The error was below 0.000001 pixels in our tests, and each run measures and records its own. `--step 1` computes every pixel exactly.

Use it when headers disagree about star positions. If they agree, [reproject](https://reproject.readthedocs.io) gives nearly the same seams about ten times faster.

## Viewer

![Two views of the Crab Nebula compared in the viewer](https://astro-render.bcjordan.com/img/readme_viewer.jpg)

One custom element with no dependencies: objects, views, a comparison slider and a sources table. A picture from telescope data must name its telescope, program, instrument, filters and dates. A simulated one must say so. A picture with parts drawn in by hand is marked "Retouched".

```sh
astro-render viewer-build site examples/viewer/assets examples/viewer/objects.json --inline
```

Then open `site/index.html`. It works from disk.

## What is inside

| Module | Does |
|:--|:--|
| `auto` | `auto_grade()` and its looks |
| `grade`, `styles`, `palettes` | Palettes and styles, stretch, ratio, Lupton, AgX and filmic curves, local contrast, `restrain()`, PNG with sources |
| `hdr` | PQ and HLG, 16-bit PNG, 10-bit films |
| `qa` | `measure_render` returns a result, `check_render` raises an error: neon, clipping, straight brightness steps, and text if asked |
| `mosaic` | Star matching, background matching, joining and a log of every tile |
| `viewer` | The web component and its checks |
| `outreach` | Optional: films from frames, vertical versions, an invented sound bed |

Extras: `remote` reads files straight from public archives, `ocr` finds text, `cuda` runs the grade on a CUDA 12 GPU, `outreach` adds films and needs `ffmpeg`.

## Limits

- Output is for looking at. Stretching, background matching and hole filling change pixel values, so do not measure flux from it.
- The neon limits are one editorial choice, made on pictures of nebulae. Real blue light can fail them. Pass your own `RenderLimits`.
- Per-channel curves such as AgX change the ratio between bands in bright regions, and flatten highlights more than Lupton does.
- Three equal bands come out close to neutral, but not exactly white.
- The default curve drifts in hue from faint to bright more than Lupton does: 26 degrees against 8 on our test ramp.
- The seam check needs a picture of at least 640 pixels on the longer side, and can call a real straight edge a seam.
- `bits=16` is finer display RGB, not HDR. Use `write_hdr_png` for HDR. The check measures ordinary pictures, not HDR ones.
- On a CPU the default recipe took 3.4 s for a 2160 × 2160 picture (1.9 s in version 0.2.0), against 0.2 s for Astropy's `make_lupton_rgb`. See [the timings](https://github.com/bcjordan/astro-render/blob/main/BENCHMARKS.md#speed).

## Contribute and cite

See [CONTRIBUTING.md](https://github.com/bcjordan/astro-render/blob/main/CONTRIBUTING.md) and [CITATION.cff](https://github.com/bcjordan/astro-render/blob/main/CITATION.cff).

## Credits

Data come from the public archives of the James Webb Space Telescope and Hubble (MAST) and of Chandra (HEASARC). Program numbers are in [benchmarks/fields.py](https://github.com/bcjordan/astro-render/blob/main/benchmarks/fields.py) and in the viewer. The Lupton curve follows Lupton et al. (2004). AgX is by Troy Sobotka, with a polynomial by Benjamin Wrensch. OKLab is by Björn Ottosson. This project is not related to the Astro web framework.
