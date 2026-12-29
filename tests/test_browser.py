"""The viewer in headless Chromium at three window sizes. Skipped when Playwright is not installed."""

import functools
import http.server
import json
import subprocess
import threading

import numpy as np
import pytest
from PIL import Image

from astro_render.viewer import build

sync = pytest.importorskip("playwright.sync_api")
SIZES = {"desktop": (1440, 900), "tablet": (820, 1180), "phone": (390, 844)}
ROW = dict(telescope="Webb", programme="1947", instrument="MIRI", filters="F770W", dates="August 2022")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("viewer")
    (d / "assets").mkdir()
    for name, value in (("plain", (110, 110, 110)), ("model", (150, 110, 70))):
        Image.fromarray(np.full((200, 200, 3), value, "u1")).save(d / "assets" / f"{name}.png")
    subprocess.run(
        # VP9, because Playwright's Chromium cannot decode H.264.
        "ffmpeg -v error -f lavfi -i testsrc=size=200x200:rate=10:duration=2".split()
        + "-c:v libvpx-vp9 -pix_fmt yuv420p -an".split()
        + [str(d / "assets" / "film.mp4")],
        check=True,
    )
    views = [
        dict(label="Single filter", src="plain.png", kind="measured", title="One band", text="Dust.", sources=[ROW]),
        dict(label="Data film", src="film.mp4", kind="measured", title="A film", text="Gas.",
             retouched="the core is drawn in", sources=[ROW, ROW]),
        dict(label="Model", src="model.png", kind="simulated", title="A model", text="A shell.",
             sources=[dict(name="Model", detail="Prescribed shape.")]),
    ]  # fmt: skip
    objects = [dict(id=i, name=n, views=views) for i, n in (("casa", "Cas A"), ("crab", "Crab M1"))]
    (d / "objects.json").write_text(json.dumps(dict(objects=objects)))
    return build(d / "site", d / "assets", d / "objects.json", inline=True)


@pytest.fixture(scope="module")
def served(site):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/"
    s.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture(params=SIZES)
def page(request, browser, served):
    w, h = SIZES[request.param]
    context = browser.new_context(viewport=dict(width=w, height=h), has_touch=w < 1000)
    page = context.new_page()
    problems = []
    page.on("console", lambda m: m.type in ("error", "warning") and problems.append(m.text))
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("requestfailed", lambda r: "ERR_ABORTED" in str(r.failure) or problems.append(r.url))
    page.on("request", lambda r: r.url.startswith((served, "data:")) or problems.append("outside " + r.url))
    page.goto(served)
    page.wait_for_selector("provenance-viewer[ready]")
    yield page
    assert problems == []
    context.close()


def test_fits_the_window(page):
    wide = page.evaluate("[document.documentElement.scrollWidth, innerWidth]")
    assert wide[0] <= wide[1]
    boxes = [
        page.get_by_role("radio", name=n).bounding_box() for n in ("Single filter", "Data film", "Model")
    ]
    assert all(b and b["height"] >= 44 and b["x"] >= 0 and b["x"] + b["width"] <= wide[1] for b in boxes)


def test_every_view_is_drawn_and_named(page):
    for name, lead in (
        ("Single filter", "From telescope data."),
        ("Data film", "Retouched: the core is drawn in."),
        ("Model", "No telescope data."),
    ):
        page.get_by_role("radio", name=name).click()
        assert lead in page.locator("p.caption").first.inner_text()
        page.wait_for_function(
            """() => { const e = document.querySelector('provenance-viewer').shadowRoot
                 .querySelector('.side:not([style]) .field .on') ||
                 document.querySelector('provenance-viewer').shadowRoot.querySelector('.field .on');
                 return e && (e.naturalWidth || e.videoWidth) > 0; }"""
        )
        assert page.get_by_role("radio", name=name).get_attribute("aria-checked") == "true"


def test_wipe_follows_the_pointer_and_the_keyboard(page):
    page.get_by_role("radio", name="Model").click()
    page.get_by_role("button", name="Compare").click()
    box = page.get_by_role("img").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 4, box["y"] + box["height"] / 2, steps=4)
    page.mouse.up()
    slider = page.get_by_role("slider", name="Wipe position")
    assert abs(float(slider.input_value()) - 25) <= 1
    slider.press("ArrowRight")
    assert abs(float(slider.input_value()) - 26) <= 1
    page.get_by_role("button", name="End comparison").click()
    assert not slider.is_visible()


def test_provenance_table_opens(page):
    assert not page.get_by_text("1947").first.is_visible()
    page.get_by_text("Provenance").click()
    assert page.get_by_text("1947").first.is_visible()
    assert page.get_by_text("August 2022").first.is_visible()


def test_arrow_keys_and_address(page):
    page.get_by_role("radio", name="Single filter").focus()
    page.keyboard.press("ArrowLeft")
    assert page.get_by_role("radio", name="Model").get_attribute("aria-checked") == "true"
    page.get_by_role("radio", name="Crab M1").click()
    assert page.url.endswith("#crab/3")
    page.reload()
    page.wait_for_selector("provenance-viewer[ready]")
    assert page.get_by_role("radio", name="Crab M1").get_attribute("aria-checked") == "true"


def test_opens_from_disk(browser, site):
    page = browser.new_page()
    seen = []
    page.on("console", lambda m: m.type == "error" and seen.append(m.text))
    page.on("request", lambda r: r.url.startswith(("file:", "data:")) or seen.append(r.url))
    page.goto((site / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    assert seen == []


def test_a_bad_list_is_explained(browser, site, tmp_path):
    text = (site / "index.html").read_text().replace('"kind": "simulated"', '"kind": "real"')
    (tmp_path / "index.html").write_text(text)
    (tmp_path / "viewer.js").write_bytes((site / "viewer.js").read_bytes())
    page = browser.new_page()
    page.goto((tmp_path / "index.html").as_uri())
    assert "kind must be" in page.get_by_role("alert").inner_text()


def test_can_start_as_a_comparison(browser, site, tmp_path):
    text = (site / "index.html").read_text().replace("deep-link", 'view="3" compare="1"')
    for f in site.rglob("*.*"):
        (tmp_path / f.relative_to(site)).parent.mkdir(exist_ok=True)
        (tmp_path / f.relative_to(site)).write_bytes(f.read_bytes())
    (tmp_path / "index.html").write_text(text)
    page = browser.new_page()
    page.goto((tmp_path / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    assert page.get_by_role("slider", name="Wipe position").is_visible()
    assert (
        page.get_by_text("Single filter, from telescope data").is_visible()
        and page.get_by_text("Model, simulated").is_visible()
    )


HOST = "document.querySelector('provenance-viewer')"


def contrast(a, b):
    def light(colour):
        v = np.array(colour) / 255
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]

    x, y = sorted((light(a), light(b)))
    return (y + 0.05) / (x + 0.05)


def test_controls_are_visible_and_large_enough(browser, site):
    """Also when the page names its own colours --line and --dim, which once made a loop."""
    page = browser.new_page(viewport=dict(width=390, height=844))
    page.goto((site / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    page.add_style_tag(
        content=":root{--line:rgb(60 60 60);--dim:rgb(150 145 135)}"
        "provenance-viewer{--viewer-line:var(--line);--viewer-dim:var(--dim)}"
    )
    page.get_by_role("button", name="Compare").click()
    seen = page.evaluate(
        f"""() => {{ const root = {HOST}.shadowRoot, css = q => getComputedStyle(root.querySelector(q));
        const rgb = c => c.match(/[\\d.]+/g).slice(0, 3).map(Number);
        const small = [...root.querySelectorAll('button,summary,input')].filter(e => e.offsetParent)
          .map(e => [e.textContent, e.getBoundingClientRect()]).filter(([, b]) => b.height < 44 || b.width < 44);
        return {{small, border: rgb(css('.strip').borderTopColor), width: css('.strip').borderTopWidth,
          line: rgb(css('details').borderTopColor), dim: rgb(css('.strip button[aria-checked=false]').color),
          track: rgb(css(':host') && getComputedStyle({HOST}).getPropertyValue('--pv-control'))}}; }}""".replace(
            "css(':host') && ", ""
        )
    )
    black = (5, 6, 8)
    assert seen["small"] == [] and seen["width"] == "1px"
    assert seen["line"] == [60, 60, 60] and seen["dim"] == [150, 145, 135]
    assert contrast(seen["border"], black) >= 3 and contrast(seen["track"], black) >= 3
    assert contrast(seen["dim"], black) >= 4.5


def test_a_missing_picture_is_named_and_the_others_still_work(browser, site, tmp_path):
    import shutil

    shutil.copytree(site, tmp_path / "s")
    (tmp_path / "s" / "assets" / "model.png").write_bytes(b"not a picture")
    page = browser.new_page()
    page.goto((tmp_path / "s" / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    page.evaluate(f"{HOST}.addEventListener('viewererror', e => window.fault = e.detail)")
    page.get_by_role("radio", name="Model").click()
    alert = page.get_by_role("alert")
    alert.wait_for()
    assert "Model" in alert.inner_text() and "model.png" in page.evaluate("window.fault")
    assert page.evaluate(f"{HOST}.shadowRoot.querySelectorAll('.field .on').length") == 0
    page.get_by_role("radio", name="Single filter").click()
    page.wait_for_function(f"{HOST}.shadowRoot.querySelector('.field .on')?.naturalWidth > 0")
    assert not alert.is_visible()
    good = (site / "assets" / "model.png").read_bytes()
    (tmp_path / "s" / "assets" / "model.png").write_bytes(good)
    page.get_by_role("radio", name="Model").click()  # tried again, not remembered as broken
    page.wait_for_function(f"{HOST}.shadowRoot.querySelector('.field .on')?.src.endsWith('model.png')")


def test_held_pictures_are_bounded(browser, site, tmp_path):
    data = json.loads((site / "objects.json").read_text())
    data["objects"] = [dict(data["objects"][0], id=f"o{i}", name=f"Object {i}") for i in range(6)]
    (tmp_path / "objects.json").write_text(json.dumps(data))
    out = build(tmp_path / "s", site / "assets", tmp_path / "objects.json", inline=True)
    page = browser.new_page()
    page.goto((out / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    held = f"{HOST}.shadowRoot.querySelectorAll('.field > *').length"
    for i in range(6):
        page.get_by_role("radio", name=f"Object {i}").click()
        for name in ("Single filter", "Data film", "Model"):
            page.get_by_role("radio", name=name).click()
            page.wait_for_function(
                f"{HOST}.shadowRoot.querySelector('.field .on')?.src === {HOST}.rightField.wanted.src"
            )
    page.wait_for_function(f"{held} <= 8")
    page.get_by_role("radio", name="Object 0").click()
    page.wait_for_function(f"{HOST}.shadowRoot.querySelector('.field .on')")


def test_the_page_and_the_command_give_the_same_verdicts(browser, site):
    """Every kind of mistake, word for word."""
    import copy

    from astro_render.viewer import check

    good = json.loads((site / "objects.json").read_text())
    changes = [
        lambda o: None,
        lambda o: o.update(id="One two"),
        lambda o: o.update(id="crab"),
        lambda o: o.pop("name"),
        lambda o: o.update(views=[]),
        *(lambda o, k=k: o["views"][0].pop(k) for k in ("label", "src", "title", "text", "kind", "sources")),
        *(lambda o, k=k: o["views"][0]["sources"][0].pop(k) for k in ROW),
        lambda o: o["views"][0]["sources"][0].update(dates="  "),
        lambda o: o["views"][0].update(kind="toString"),
        lambda o: o["views"][0].update(text="Measured dust."),
        lambda o: o["views"][2].update(sources=[ROW]),
        lambda o: o["views"][2].update(retouched="x"),
        lambda o: o["views"][0].update(frame=[0, 0, 0, 1]),
        *(
            lambda o, u=u: o["views"][0].update(src=u)
            for u in (
                "../a.png",
                "/a.png",
                "//h/a.png",
                "a%2e.png",
                "x\\y",
                "file:a",
                "https://h/a.png",
                "a/../b",
            )
        ),
    ]
    page = browser.new_page()
    page.goto((site / "index.html").as_uri())
    page.wait_for_selector("provenance-viewer[ready]")
    verdicts = []
    for change in changes:
        data = copy.deepcopy(good)
        change(data["objects"][0])
        there = page.evaluate("d => customElements.get('provenance-viewer').check(d)", data)
        assert there == check(data)
        verdicts.append(bool(there))
    assert verdicts.count(False) == 2  # the untouched list and the https address
