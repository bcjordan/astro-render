"""Call ffmpeg and ffprobe, which must be on the path."""

from __future__ import annotations

import json
import subprocess


def run(*args):
    try:
        r = subprocess.run([str(a) for a in args], capture_output=True)
    except FileNotFoundError:
        raise RuntimeError(f"{args[0]} was not found; install ffmpeg") from None
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stderr.decode(errors='replace')[-600:]}")
    return r


def probe(path):
    """Streams and format as reported by ffprobe."""
    cmd = "ffprobe -v error -show_streams -show_format -of json".split()
    return json.loads(run(*cmd, path).stdout)
