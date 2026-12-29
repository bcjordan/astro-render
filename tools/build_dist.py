"""Build the wheel and the source archive, and take the owner and the group out of the archive.

python tools/build_dist.py            # writes dist/"""

import argparse
import gzip
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]


def anonymous(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.pax_headers = {}
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "dist")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            [sys.executable, "-m", "build", "--outdir", folder, str(ROOT)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for wheel in Path(folder).glob("*.whl"):
            (out / wheel.name).write_bytes(wheel.read_bytes())
            print(out / wheel.name)
        for sdist in Path(folder).glob("*.tar.gz"):
            clean = io.BytesIO()
            with (
                tarfile.open(sdist) as old,
                tarfile.open(fileobj=clean, mode="w", format=tarfile.PAX_FORMAT) as new,
            ):
                for info in old.getmembers():
                    new.addfile(anonymous(info), old.extractfile(info) if info.isfile() else None)
            with open(out / sdist.name, "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as z:
                z.write(clean.getvalue())
            print(out / sdist.name)


if __name__ == "__main__":
    main()
