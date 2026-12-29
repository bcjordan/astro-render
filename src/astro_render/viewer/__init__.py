"""Check and assemble a provenance viewer: a list of objects, a folder of pictures, one page.

    from astro_render.viewer import check, build
    problems = check(json.loads(text), "assets")
    build("site", "assets", "objects.json")

The page is a single custom element, <provenance-viewer>, in viewer.js. It has no
dependencies and asks for nothing except the list and the pictures the list names. It applies
the same rules to the list as check(), in the same words."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = ("index.html", "viewer.js")
KINDS = ("measured", "simulated")
COLUMNS = ("telescope", "programme", "instrument", "filters", "dates")
FILMS = (".mp4", ".webm", ".mov")


def _shape(path):
    """Width and height of a picture or film, or None when it cannot be read."""
    if path.suffix.lower() in FILMS:
        from .._ffmpeg import probe

        try:
            s = next(s for s in probe(path)["streams"] if s["codec_type"] == "video")
        except (RuntimeError, StopIteration):
            return None
        return s["width"], s["height"]
    from PIL import Image

    try:
        with Image.open(path) as im:
            return im.size
    except OSError:
        return None


def _unsafe(src):
    """Why an address in the list may not be used, or an empty string.

    A picture is either a plain path below the assets folder or a complete https address."""
    if re.match(r"https://[^/\\\s]", src):
        return ""
    if re.search(r"[\\%?#\x00-\x1f]", src):
        return "contains a character that a plain path cannot hold"
    if re.match(r"/|[a-z][a-z0-9+.-]*:", src, re.I):
        return "must be a path inside the assets folder or an https address"
    if ".." in src.split("/"):
        return "leaves the assets folder"
    return ""


def _check_sources(at, v):
    sources = v.get("sources") or []
    if v.get("kind") == "measured":
        if not sources:
            return [f"{at}: a measured picture must name its sources"]
        bad = []
        for i, s in enumerate(sources, 1):
            missing = [c for c in COLUMNS if not str(s.get(c) or "").strip()]
            if missing:
                bad.append(f"{at}, source {i}: {', '.join(missing)} missing")
        return bad
    if any(s.get("telescope") for s in sources):
        return [f"{at}: a simulated picture must not list a telescope"]
    return []


def _check_view(at, v):
    bad = [f"{at}: {k} is missing" for k in ("label", "src", "title", "text") if not v.get(k)]
    if v.get("kind") not in KINDS:
        bad.append(f"{at}: kind must be measured or simulated")
    bad += _check_sources(at, v)
    if re.match(r"\s*(measured|simulated|from telescope data)\b", v.get("text") or "", re.I):
        bad.append(f"{at}: the text must not open with the kind; the page adds it")
    if v.get("retouched") and v.get("kind") != "measured":
        bad.append(f"{at}: only a measured picture can be marked as retouched")
    frame = v.get("frame", [0, 0, 1, 1])
    if len(frame) != 4 or min(frame[2:]) <= 0:
        bad.append(f"{at}: frame must be [x, y, width, height]")
    why = _unsafe(v.get("src") or "")
    return bad + ([f"{at}: src {why}"] if why else [])


def _inside(assets, src):
    """The file that src names, or None when it is not below assets once links are followed."""
    root = Path(assets).resolve()
    path = (root / src).resolve()
    return path if path.is_relative_to(root) else None


def _check_file(at, v, assets):
    src, frame = v["src"], v.get("frame", [0, 0, 1, 1])
    if src.startswith("https://"):
        return []
    path = _inside(assets, src)
    if path is None:
        return [f"{at}: src leaves the assets folder"]
    if not path.is_file():
        return [f"{at}: {src} not found"]
    shape = _shape(path)
    if not shape:
        return [f"{at}: {src} cannot be read"]
    if abs(shape[0] / shape[1] / (frame[2] / frame[3]) - 1) > 0.02:
        return [
            f"{at}: the picture is {shape[0]}x{shape[1]} but its frame is "
            f"{frame[2] / frame[3]:.3f} wide to 1 high, so it would look stretched"
        ]
    return []


def check(data, assets=None):
    """Problems in plain words; an empty list means good.

    viewer.js applies the same rules and refuses the list too. With an assets folder, the files
    are checked as well: each must exist below that folder and have the shape of its frame."""
    objects = data.get("objects") or []
    if not objects:
        return ["no objects"]
    bad, ids = [], set()
    for i, o in enumerate(objects, 1):
        key = o.get("id") or ""
        who = key or f"object {i}"
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key):
            bad.append(f"{who}: id must be lower-case letters, digits and hyphens, starting with a letter")
        if key in ids:
            bad.append(f"{who}: id used twice")
        ids.add(key)
        if not o.get("name"):
            bad.append(f"{who}: name is missing")
        views = o.get("views") or []
        if not views:
            bad.append(f"{who}: has no views")
        for j, v in enumerate(views, 1):
            at = f"{who}, view {j}"
            found = _check_view(at, v)
            bad += found or ([] if assets is None else _check_file(at, v, assets))
    return bad


def build(out, assets, objects, inline=False):
    """Write a folder that any static server can host; returns its path.

    Pictures are copied. inline=True puts the list inside the page, which then also opens
    straight from disk."""
    data = json.loads(Path(objects).read_text(encoding="utf-8"))
    bad = check(data, assets)
    if bad:
        raise ValueError("the list has problems:\n  " + "\n  ".join(bad))
    out, assets = Path(out), Path(assets)
    data["assets"] = "assets/"
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    (out / "assets").mkdir(parents=True, exist_ok=True)
    for name in APP:
        shutil.copyfile(HERE / name, out / name)
    (out / "objects.json").write_text(text, encoding="utf-8")
    if inline:
        page = (out / "index.html").read_text(encoding="utf-8")
        safe = text.replace("<", "\\u003c")  # so that no text in the list can end the script element
        page = page.replace(
            ' src="objects.json" deep-link>',
            f' deep-link><script type="application/json">{safe}</script>',
        )
        (out / "index.html").write_text(page, encoding="utf-8")
    for name in sorted({v["src"] for o in data["objects"] for v in o["views"]}):
        if not name.startswith("https://"):
            source, target = _inside(assets, name), _inside(out / "assets", name)
            if source is None or target is None:
                raise ValueError(f"{name} leaves the assets folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return out
