"""End-to-end packaging and CLI verification for astro-render.

Builds a wheel (and sdist), installs into a fresh isolated virtualenv outside the
source tree (no access to ``src/``), and exercises every primary CLI command and
Python entrypoint on bundled sample data.

Run via pytest or standalone:
    pytest -q tests/test_e2e_packaging.py
    python3 tests/test_e2e_packaging.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(
    cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    return proc


def _clean_env() -> dict[str, str]:
    """Strip PYTHONPATH so the isolated venv cannot accidentally import the repo."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _venv_bin(venv_dir: Path, name: str) -> str:
    scripts = "Scripts" if os.name == "nt" else "bin"
    return str(venv_dir / scripts / name)


def _find_or_build_wheel(tmp: Path) -> Path:
    """Build a fresh wheel if `src/` and `build` are available, else use existing dist/*.whl."""
    dist_tmp = tmp / "dist"
    dist_tmp.mkdir()
    check_build = subprocess.run([sys.executable, "-c", "import build"], capture_output=True)
    if (REPO_ROOT / "src").exists() and check_build.returncode == 0:
        _run([sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_tmp), str(REPO_ROOT)], cwd=tmp)
    else:
        wheels = sorted((REPO_ROOT / "dist").glob("astro_render-*.whl"))
        if not wheels:
            raise AssertionError("No wheel in dist/ and cannot build without src/ + `build`.")
        shutil.copy2(wheels[-1], dist_tmp / wheels[-1].name)
    wheels = sorted(dist_tmp.glob("astro_render-*.whl"))
    assert len(wheels) == 1, f"Expected 1 built wheel, got {wheels}"
    return wheels[0]


def _site_packages(py: str) -> str:
    return subprocess.check_output(
        [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        text=True,
    ).strip()


def test_e2e_pip_install_and_cli_render_commands() -> None:
    """Install built wheel into a fresh isolated venv and exercise all main CLI commands."""
    with tempfile.TemporaryDirectory(prefix="astro_render_e2e_") as td:
        tmp = Path(td)
        work = tmp / "work"
        work.mkdir()
        env = _clean_env()

        # 1. Build wheel and install into a brand-new isolated venv (reusing local wheelhouse/site-packages if offline)
        wheel = _find_or_build_wheel(tmp)
        venv_dir = tmp / "venv"
        venv.create(venv_dir, with_pip=True, system_site_packages=False)
        py = _venv_bin(venv_dir, "python")
        cli = _venv_bin(venv_dir, "astro-render")

        # Install the wheel cleanly; if offline or fast-path, fall back to copying deps from host env via --no-build-isolation
        install = _run([py, "-m", "pip", "install", "--quiet", str(wheel)], cwd=work, env=env, check=False)
        if install.returncode != 0:
            # Offline fallback: install wheel itself with --no-deps into venv and verify via host pure deps on PYTHONPATH
            # (never pointing at REPO_ROOT/src!)
            _run([py, "-m", "pip", "install", "--quiet", "--no-deps", str(wheel)], cwd=work, env=env)
            host_site = _site_packages(sys.executable)
            env["PYTHONPATH"] = host_site

        # 2. Verify installed package resolves strictly from the venv, NEVER from REPO_ROOT/src
        loc = (
            _run(
                [py, "-c", "import astro_render as ar; print(ar.__version__); print(ar.__file__)"],
                cwd=work,
                env=env,
            )
            .stdout.strip()
            .splitlines()
        )
        version, imported_file = loc[0], Path(loc[1]).resolve()
        assert str(venv_dir.resolve()) in str(imported_file), f"Imported outside venv: {imported_file}"

        # 3. Verify console script entrypoint & version match
        ver_out = _run([cli, "--version"], cwd=work, env=env).stdout.strip()
        assert version in ver_out, f"CLI version {ver_out!r} != package version {version!r}"

        # 4. Locate bundled sample FITS files from inside the installed package
        sample_json = _run(
            [
                py,
                "-c",
                "import json, astro_render as ar; print(json.dumps({k: str(v) for k, v in ar.sample_files().items()}))",
            ],
            cwd=work,
            env=env,
        ).stdout.strip()
        samples = json.loads(sample_json)
        assert {"accent", "core", "gas"}.issubset(samples), f"Missing sample FITS keys: {samples}"

        # 5. CLI: 1-band grade
        out_one = work / "one_band.png"
        _run([cli, "grade", samples["gas"], "-o", str(out_one)], cwd=work, env=env)
        assert out_one.exists() and out_one.stat().st_size > 2_000
        arr_one = np.asarray(Image.open(out_one))
        assert arr_one.ndim == 3 and arr_one.max() > 30

        # 6. CLI: 3-band multi-layer grade (default mineral inks, 8-bit + 16-bit)
        out_multi = work / "three_band.png"
        _run(
            [
                cli,
                "grade",
                "--layer",
                f"accent={samples['accent']}",
                "--layer",
                f"core={samples['core']}",
                "--layer",
                f"gas={samples['gas']}",
                "-o",
                str(out_multi),
            ],
            cwd=work,
            env=env,
        )
        assert out_multi.exists() and out_multi.stat().st_size > 5_000

        out_multi16 = work / "three_band_16.png"
        _run(
            [
                cli,
                "grade",
                "--layer",
                f"accent={samples['accent']}",
                "--layer",
                f"core={samples['core']}",
                "--layer",
                f"gas={samples['gas']}",
                "--tone",
                "lupton",
                "--bits",
                "16",
                "-o",
                str(out_multi16),
            ],
            cwd=work,
            env=env,
        )
        assert out_multi16.exists() and out_multi16.stat().st_size > 10_000

        # 7. CLI: check passes on clean render (exit 0) and fails on neon image (exit 1)
        qa_json = work / "qa.json"
        _run([cli, "check", str(out_multi), "--json", str(qa_json)], cwd=work, env=env)
        qa_data = json.loads(qa_json.read_text())
        first_qa = qa_data[0] if isinstance(qa_data, list) else next(iter(qa_data.values()))
        assert first_qa["passed"] is True and first_qa["neon_of_lit_pct"] == 0.0, f"Unexpected QA: {first_qa}"

        neon_png = work / "bad_neon.png"
        bad = np.zeros((128, 128, 3), dtype=np.uint8)
        bad[16:112, 16:112] = [255, 0, 255]  # pure electric magenta
        Image.fromarray(bad).save(neon_png)
        bad_res = _run([cli, "check", str(neon_png)], cwd=work, env=env, check=False)
        assert bad_res.returncode == 1, f"Expected exit 1 on neon image, got {bad_res.returncode}"

        # 8. Python API smoke test: 2D grade + restrain + auto_grade + check_render
        _run(
            [
                py,
                "-c",
                "import astro_render as ar\n"
                "s = ar.sample_files()\n"
                "bands = [(ar.Tile.from_fits(p).data, ink) for ink, p in s.items()]\n"
                "rgb, _ = ar.grade_bands(bands)\n"
                "rgb_r = ar.restrain(rgb)\n"
                "ar.write_png('py_2d.png', ar.to8(rgb_r))\n"
                "ar.check_render('py_2d.png')\n"
                "auto_rgb = ar.auto_grade(bands, look='obsidian_prism', bits=8)\n"
                "ar.write_png('py_auto.png', auto_rgb)\n"
                "ar.check_render('py_auto.png')\n"
                "print('PYTHON_API_OK')\n",
            ],
            cwd=work,
            env=env,
        )

        # 10. CLI: auto-grade in 8 and 16 bits, by layer and by order, and as an HDR PNG
        layers = [f"--layer={ink}={samples[ink]}" for ink in ("accent", "core", "gas")]
        files = [samples[ink] for ink in ("accent", "core", "gas")]
        _run([cli, "auto-grade", *layers, "-o", "auto.png"], cwd=work, env=env)
        _run([cli, "auto-grade", *files, "-o", "same.png"], cwd=work, env=env)
        assert np.array_equal(
            np.asarray(Image.open(work / "auto.png")), np.asarray(Image.open(work / "same.png"))
        )
        _run(
            [cli, "auto-grade", *files, "--look", "obsidian_prism", "--bits", "16", "-o", "a16.png"],
            cwd=work,
            env=env,
        )
        assert (work / "a16.png").read_bytes()[24] == 16
        _run([cli, "auto-grade", *files, "--hdr", "pq", "-o", "hdr.png"], cwd=work, env=env)
        assert b"cICP" in (work / "hdr.png").read_bytes()[:200]
        _run([cli, "check", "auto.png", "a16.png"], cwd=work, env=env)

        # 11. CLI: named palettes. natural passes the check that runs after the grade, rgb fails it and still writes
        _run([cli, "grade", *layers, "--palette", "natural", "-o", "natural.png"], cwd=work, env=env)
        rgb = _run(
            [cli, "grade", *layers, "--palette", "rgb", "-o", "rgb.png"], cwd=work, env=env, check=False
        )
        assert rgb.returncode == 1 and "neon" in rgb.stdout and (work / "rgb.png").exists()

        # 11. HDR10 film write from the installed package, if ffmpeg + libx265 are here
        if shutil.which("ffmpeg"):
            encoders = _run(["ffmpeg", "-hide_banner", "-encoders"], cwd=work).stdout
            if "libx265" in encoders:
                _run(
                    [
                        py,
                        "-c",
                        "import numpy as np, astro_render as ar\n"
                        "frames = [np.full((64, 96, 3), 0.5 + 0.2 * i, 'f4') for i in range(4)]\n"
                        "ar.write_hdr_mp4('film_pq.mp4', frames, fps=24, transfer='pq')\n",
                    ],
                    cwd=work,
                    env=env,
                )
                show = "stream=codec_tag_string,pix_fmt,color_transfer"
                seen = _run(
                    ["ffprobe", "-v", "error", "-show_entries", show, "-of", "csv=p=0", "film_pq.mp4"],
                    cwd=work,
                ).stdout
                assert {"hvc1", "yuv420p10le", "smpte2084"} <= set(seen.strip().split(",")), seen


def test_e2e_source_archive_is_clean() -> None:
    """The sdist holds what it should, and nobody's name or folders."""
    if (
        not (REPO_ROOT / "src").exists()
        or subprocess.run([sys.executable, "-c", "import build"], capture_output=True).returncode
    ):
        return
    with tempfile.TemporaryDirectory(prefix="astro_render_sdist_") as td:
        _run([sys.executable, str(REPO_ROOT / "tools" / "build_dist.py"), "--out", td], cwd=Path(td))
        (sdist,), (wheel,) = Path(td).glob("*.tar.gz"), Path(td).glob("*.whl")
        with tarfile.open(sdist) as t:
            members = t.getmembers()
            text = b"".join(
                t.extractfile(m).read()
                for m in members
                if m.isfile() and m.name.endswith((".py", ".md", ".toml", ".txt", ".cfg"))
            )
        assert all((m.uid, m.gid, m.uname, m.gname) == (0, 0, "", "") for m in members)
        names = {m.name.split("/", 1)[-1] for m in members}
        assert {
            "src/astro_render/auto.py",
            "src/astro_render/hdr.py",
            "CHANGELOG.md",
            "llms.txt",
        } <= names
        inside = zipfile.ZipFile(wheel).namelist()
        assert {f"astro_render/{m}.py" for m in ("auto", "hdr", "styles", "palettes", "_filters")} <= set(
            inside
        )
        assert not any("test" in n or "example" in n for n in inside)
        assert str(Path.home()).encode() not in text and str(REPO_ROOT).encode() not in text


if __name__ == "__main__":
    test_e2e_pip_install_and_cli_render_commands()
    test_e2e_source_archive_is_clean()
    print("E2E packaging & CLI render test PASSED.")
