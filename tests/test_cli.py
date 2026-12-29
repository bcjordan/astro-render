import json

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from astro_render import cli, read_provenance, tan_grid
from astro_render import grade as G


@pytest.fixture
def band(tmp_path, field):
    def write(name, seed):
        head = tan_grid(83.6, 22.0, 400, 0.2).to_header()
        head.update(TELESCOP="JWST", PROGRAM="01714", INSTRUME="MIRI", FILTER=name)
        head["DATE-OBS"] = "2023-02-24"
        path = tmp_path / f"{name}.fits"
        fits.writeto(path, 5 + 40 * field(400, seed), head)
        return str(path)

    return write


def test_grade_one_band_records_its_source(band, tmp_path, capsys):
    out = tmp_path / "one.png"
    code = cli.main(["grade", band("F1800W", 1), "-o", str(out)])
    record = json.loads(out.with_suffix(".json").read_text())
    said = capsys.readouterr().out
    assert code == 0 and "pass" in said and "text not checked" in said
    assert record["check"]["text_checked"] is False and record["palette"] == "silver_gold_darkroom"
    inside = read_provenance(out)
    assert inside["sources"] == record["sources"] and inside["layers"][0]["filter"] == "F1800W"
    assert Image.open(out).size == (400, 400)
    assert record["kind"] == "measured" and record["sources"][0]["filters"] == "F1800W"


def test_grade_three_layers_in_16_bits(band, tmp_path):
    out = tmp_path / "three.png"
    layers = [f"--layer={i}={band(n, s)}" for i, n, s in (("gas", "F1800W", 1), ("core", "F2100W", 2))]
    cli.main(["grade", *layers, "-o", str(out), "--bits", "16"])
    assert out.read_bytes()[24] == 16
    record = json.loads(out.with_suffix(".json").read_text())
    assert [q["ink"] for q in record["layers"]] == ["gas", "core"]
    assert record["palette"] == "obsidian_copper_synchrotron" and record["tone"] == "ratio"
    assert record["settings"]["limit"] == 0.076


def test_grade_puts_north_up(band, tmp_path):
    path = band("F1800W", 1)
    with fits.open(path, mode="update") as h:
        h[0].data[350:] += 500
    out = tmp_path / "up.png"
    cli.main(["grade", path, "-o", str(out)])
    a = np.asarray(Image.open(out)).mean((1, 2))
    assert a[:40].mean() > a[-40:].mean() + 20


def test_grade_with_the_lupton_curve(band, tmp_path):
    out = tmp_path / "l.png"
    layers = [f"--layer={i}={band(n, s)}" for i, n, s in (("gas", "F1800W", 1), ("accent", "F770W", 2))]
    cli.main(["grade", *layers, "-o", str(out), "--tone", "lupton"])
    assert json.loads(out.with_suffix(".json").read_text())["tone"] == "lupton"
    with pytest.raises(SystemExit, match="saturation has no effect"):
        cli.main(["grade", *layers, "-o", str(out), "--tone", "lupton", "--saturation", "2"])


def test_grade_passes_on_the_ratio_settings(band, tmp_path):
    out = tmp_path / "r.png"
    layers = [f"--layer={i}={band(n, s)}" for i, n, s in (("gas", "F1800W", 1), ("accent", "F770W", 2))]
    cli.main(["grade", *layers, "-o", str(out), "--shadow", "1", "--limit", "0.05"])
    settings = json.loads(out.with_suffix(".json").read_text())["settings"]
    assert settings["shadow"] == 1 and settings["limit"] == 0.05


def test_mosaic_keeps_cards_and_writes_the_weight(tmp_path):
    from test_mosaic import shoot, sky

    stars, paths = sky(150), []
    for i, (x, y) in enumerate(((0, 0), (300, 30))):
        a, w = shoot(stars, x, y, 560, level=3.0 * i, seed=i)
        head = w.to_header()
        head.update(TELESCOP="HST", INSTRUME="ACS", FILTER2="F435W", OBJECT="M51", BUNIT="ELECTRONS/S")
        head["DATE-OBS"] = f"2005-01-1{i + 2}"
        paths.append(str(tmp_path / f"t{i}.fits"))
        fits.writeto(paths[-1], a, head)
    out, weight = tmp_path / "m.fits", tmp_path / "w.fits"
    sky_centre = ["--center", "83.6", "22.0", "--size", "900", "--scale", "0.1"]
    assert cli.main(["mosaic", *paths, "-o", str(out), "--weight-out", str(weight), *sky_centre]) == 0
    h = fits.getheader(out)
    kept = [h[k] for k in ("TELESCOP", "INSTRUME", "FILTER", "BUNIT", "DATE-OBS", "OBJECT")]
    assert kept == ["HST", "ACS", "F435W", "ELECTRONS/S", "2005-01-12", "M51"]
    w = fits.getdata(weight)
    assert w.shape == (900, 900) and ((w > 0) == np.isfinite(fits.getdata(out))).mean() > 0.999
    assert json.loads(out.with_suffix(".json").read_text())["wcs_sampling_error_px"] < 1e-3


def test_grade_explains_a_wrong_ink(band, tmp_path):
    with pytest.raises(SystemExit, match="unknown ink 'neon'"):
        cli.main(["grade", "--layer", "neon=" + band("F1800W", 1), "-o", str(tmp_path / "x.png")])


def test_check_exit_code_follows_the_result(picture, tmp_path):
    G.write_png(tmp_path / "good.png", picture)
    bad = np.full((300, 300, 3), (0, 255, 0), "u1")
    G.write_png(tmp_path / "bad.png", bad)
    assert cli.main(["check", str(tmp_path / "good.png")]) == 0
    report = tmp_path / "r.json"
    assert cli.main(["check", *map(str, tmp_path.glob("*.png")), "--json", str(report)]) == 1
    verdicts = {k.rsplit("/", 1)[-1]: v["passed"] for k, v in json.loads(report.read_text()).items()}
    assert verdicts == {"good.png": True, "bad.png": False}


def test_viewer_check_reports_bad_json(tmp_path, capsys):
    (tmp_path / "o.json").write_text("{")
    assert cli.main(["viewer-check", str(tmp_path / "o.json")]) == 1
    assert "not valid JSON" in capsys.readouterr().out


def test_auto_grade(band, tmp_path, capsys):
    files = [band(n, s) for n, s in (("F770W", 1), ("F1800W", 2), ("F2100W", 3))]
    out = tmp_path / "auto.png"
    code = cli.main(
        ["auto-grade", *files, "--look", "obsidian_prism", "--bits", "16", "--black", "1", "-o", str(out)]
    )
    record = json.loads(out.with_suffix(".json").read_text())
    assert code == int(not record["check"]["passed"]) and out.read_bytes()[24] == 16
    assert record["recipe"] == "auto_grade" and record["settings"]["look"] == "obsidian_prism"
    assert [q["filter"] for q in record["layers"]] == ["F770W", "F1800W", "F2100W"]
    named = tmp_path / "named.png"
    layers = [f"--layer={i}={f}" for i, f in zip(("gas", "core", "accent"), files[::-1])]
    cli.main(
        ["auto-grade", *layers, "--look", "obsidian_prism", "--bits", "16", "--black", "1", "-o", str(named)]
    )
    assert np.array_equal(G.load_rgb(named), G.load_rgb(out))
    assert "auto.png" in capsys.readouterr().out


def test_auto_grade_in_hdr(band, tmp_path):
    out = tmp_path / "h.png"
    files = [band(n, s) for n, s in (("F770W", 1), ("F2100W", 3))]
    assert cli.main(["auto-grade", *files, "--hdr", "pq", "-o", str(out)]) == 0
    assert (
        b"cICP" in out.read_bytes()[:200]
        and json.loads(out.with_suffix(".json").read_text())["settings"]["hdr"] == "pq"
    )


def test_auto_grade_needs_two_or_three_images(band, tmp_path):
    one = band("F770W", 1)
    with pytest.raises(SystemExit, match="two or three"):
        cli.main(["auto-grade", one, "-o", str(tmp_path / "a.png")])
    with pytest.raises(SystemExit, match="two or three"):
        cli.main(["auto-grade", one, "--layer", f"gas={one}", "-o", str(tmp_path / "a.png")])


def test_grade_with_a_named_palette(band, tmp_path):
    layers = [f"--layer={i}={band(n, s)}" for i, n, s in (("gas", "F1800W", 1), ("accent", "F770W", 2))]
    for palette, tone in (
        ("rgb", "lupton"),
        ("natural", "lupton"),
        ("mineral", "ratio"),
        ("molten_amber", "style"),
    ):
        out = tmp_path / f"{palette}.png"
        cli.main(["grade", *layers, "-o", str(out), "--palette", palette])
        record = json.loads(out.with_suffix(".json").read_text())
        assert record["palette"] == palette and record["tone"] == tone


def test_no_provenance_flag_skips_metadata_and_sidecar(band, tmp_path):
    files = [band(n, s) for n, s in (("F770W", 1), ("F2100W", 3))]
    out_auto = tmp_path / "auto_noprov.png"
    assert cli.main(["auto-grade", *files, "--no-provenance", "-o", str(out_auto)]) == 0
    assert read_provenance(out_auto) is None and not out_auto.with_suffix(".json").exists()

    out_grade = tmp_path / "grade_noprov.png"
    assert cli.main(["grade", files[0], "--no-provenance", "-o", str(out_grade)]) == 0
    assert read_provenance(out_grade) is None and not out_grade.with_suffix(".json").exists()
