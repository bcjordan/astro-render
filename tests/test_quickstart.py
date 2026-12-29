"""The first example in the README, on a plain install: no text reader, no network."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from astro_render import sample_files

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = """import sys, socket
sys.modules['rapidocr'] = None
def refuse(*a): raise OSError('the quickstart must not use the network')
socket.socket.connect = refuse
"""


def test_quickstart_runs_as_printed(tmp_path):
    if not README.exists():
        pytest.skip("the README is not part of this copy")
    code = re.search(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)[1]
    r = subprocess.run([sys.executable, "-c", BLOCK + code], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "True" in r.stdout
    picture = Image.open(tmp_path / "cassiopeia_a.png")
    assert min(picture.size) >= 400 and "astro-render" in picture.text


def test_the_core_does_not_import_the_outreach_part():
    code = "import sys, astro_render, astro_render.cli, astro_render.viewer; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "astro_render.outreach" not in loaded and "rapidocr" not in loaded


def test_sample_is_small():
    files = sample_files()
    assert set(files) == {"accent", "core", "gas"}
    assert sum(p.stat().st_size for p in files.values()) < 5e6
