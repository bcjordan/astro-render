# Contributing

Questions, bug reports and patches are welcome in the [issue tracker](https://github.com/bcjordan/astro-render/issues).

## Reporting a bug

Say which version you have (`astro-render --version`), what you ran and what you expected. For a picture that the check judged wrongly, attach the picture or its `measure_render(...).to_dict()`. For a FITS file that did not load, the header is usually enough.

## Working on the code

```sh
git clone https://github.com/bcjordan/astro-render && cd astro-render
python -m pip install -e '.[dev,ocr]'
python -m playwright install chromium     # for the viewer tests
python -m pytest
ruff check . && ruff format .
```

Film tests need `ffmpeg`. Tests that need something you have not installed are skipped.

## What a change needs

- A test that fails without it.
- For a color default or a check limit: a new run of `benchmarks/compare_rgb.py` on all nine fields, with the results that got worse as well as those that got better.
- For any number in the documents: change the file in `benchmarks/results`, then run `python benchmarks/tables.py`. Do not edit tables by hand.
- For an example picture: the telescope, program, instrument, filters and dates. Simulated pictures must be labeled.

By contributing you agree that your work is released under the MIT license.
