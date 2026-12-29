import copy
import json

import numpy as np
import pytest
from PIL import Image

from astro_render.viewer import build, check

ROW = dict(telescope="Webb", programme="1947", instrument="MIRI", filters="F770W", dates="2022")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "assets").mkdir()
    for name, value in (("a.png", 90), ("b.png", 160)):
        Image.fromarray(np.full((60, 60, 3), value, "u1")).save(tmp_path / "assets" / name)
    views = [
        dict(label="Plain", src="a.png", kind="measured", title="One band", text="Dust.", sources=[ROW]),
        dict(label="Model", src="b.png", kind="simulated", title="A model", text="A shell.",
             sources=[dict(name="Model", detail="Prescribed shape.")]),
    ]  # fmt: skip
    Image.new("RGB", (60, 60)).save(tmp_path / "secret.png")
    (tmp_path / "assets" / "link.png").symlink_to(tmp_path / "secret.png")
    objects = [dict(id=i, name=i.upper(), views=copy.deepcopy(views)) for i in ("one", "two")]
    (tmp_path / "objects.json").write_text(json.dumps(dict(objects=objects)))
    return tmp_path


def broken(folder, change):
    data = json.loads((folder / "objects.json").read_text())
    change(data["objects"][0])
    return check(data, folder / "assets")


def test_a_good_list_has_no_problems(folder):
    assert broken(folder, lambda o: None) == []


@pytest.mark.parametrize(
    "change, words",
    [
        (lambda o: o.update(id="One"), "id must be"),
        (lambda o: o.update(id="two"), "used twice"),
        (lambda o: o.pop("name"), "name is missing"),
        (lambda o: o.update(views=[]), "has no views"),
        (lambda o: o["views"][0].pop("sources"), "must name its sources"),
        (lambda o: o["views"][0].update(sources=[ROW | dict(dates="")]), "dates missing"),
        (lambda o: o["views"][0].update(kind="real"), "measured or simulated"),
        (lambda o: o["views"][0].update(text="Measured. Dust."), "must not open with the kind"),
        (lambda o: o["views"][1].update(sources=[ROW]), "must not list a telescope"),
        (lambda o: o["views"][0].update(src="gone.png"), "not found"),
        (lambda o: o["views"][0].update(text="From telescope data. Dust."), "must not open with the kind"),
        (lambda o: o["views"][0].update(sources=[ROW | dict(programme=" ")]), "programme missing"),
        (lambda o: o["views"][1].update(retouched="a star"), "only a measured picture"),
        (lambda o: o["views"][0].update(src="../secret.png"), "leaves the assets folder"),
        (lambda o: o["views"][0].update(src="a/../../secret.png"), "leaves the assets folder"),
        (lambda o: o["views"][0].update(src="%2e%2e/secret.png"), "plain path"),
        (lambda o: o["views"][0].update(src="..\\secret.png"), "plain path"),
        (lambda o: o["views"][0].update(src="/etc/hostname"), "inside the assets folder"),
        (lambda o: o["views"][0].update(src="//example.org/a.png"), "inside the assets folder"),
        (lambda o: o["views"][0].update(src="http://example.org/a.png"), "inside the assets folder"),
        (lambda o: o["views"][0].update(src="javascript:alert(1)"), "inside the assets folder"),
        (lambda o: o["views"][0].update(src="link.png"), "leaves the assets folder"),
        (lambda o: o["views"][0].update(frame=[0, 0, 2, 1]), "stretched"),
        (lambda o: o["views"][0].update(frame=[0, 0, 1]), "frame must be"),
    ],
)
def test_problems_are_named(folder, change, words):
    assert any(words in p for p in broken(folder, change))


def test_empty_list():
    assert check({}) == ["no objects"]


def test_build_writes_a_folder_that_stands_alone(folder):
    out = build(folder / "site", folder / "assets", folder / "objects.json", inline=True)
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert names == {"index.html", "viewer.js", "objects.json", "assets/a.png", "assets/b.png"}
    page = (out / "index.html").read_text()
    assert "application/json" in page and "http" not in page


def test_build_refuses_a_bad_list(folder):
    (folder / "assets" / "a.png").unlink()
    with pytest.raises(ValueError, match="not found"):
        build(folder / "site", folder / "assets", folder / "objects.json")
    assert not (folder / "site").exists()


def test_build_never_copies_from_outside(folder):
    data = json.loads((folder / "objects.json").read_text())
    data["objects"][0]["views"][0]["src"] = "link.png"
    (folder / "objects.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="leaves the assets folder"):
        build(folder / "site", folder / "assets", folder / "objects.json")
    assert not (folder / "site").exists()


def test_inline_list_cannot_end_the_script(folder):
    data = json.loads((folder / "objects.json").read_text())
    data["objects"][0]["name"] = "</script><script>alert(1)</script><!--"
    (folder / "objects.json").write_text(json.dumps(data))
    page = (build(folder / "s", folder / "assets", folder / "objects.json", True) / "index.html").read_text()
    assert page.count("<script") == 2 and "<!--" not in page.split("application/json")[1]


def test_example_viewer_is_good():
    from pathlib import Path

    here = Path(__file__).resolve().parents[1] / "examples" / "viewer"
    if not (here / "objects.json").exists():
        pytest.skip("the example is not part of this copy")
    data = json.loads((here / "objects.json").read_text())
    assert check(data) == []
    for v in next(o for o in data["objects"] if o["id"] == "eta")["views"]:
        assert bool(v.get("retouched")) == (v["kind"] == "measured")
