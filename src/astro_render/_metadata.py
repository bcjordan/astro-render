"""PNG text chunks: provenance as JSON, and the same facts as Astronomy Visualization Metadata.

AVM is the standard that observatories use (https://www.virtualastronomy.org/avm_metadata.php).
It is written as an XMP packet, which PyAVM, Aladin and image editors can read."""

from __future__ import annotations

import json
import struct
import zlib
from xml.sax.saxutils import escape

_AVM = "http://www.communicatingastronomy.org/avm/1.0/"


def chunk(kind, data):
    crc = zlib.crc32(data, zlib.crc32(kind))
    return b"".join((struct.pack(">I", len(data)), kind, data, struct.pack(">I", crc)))


def compress_rows(rows):
    """One zlib stream of filtered PNG rows, with independent DEFLATE blocks for large frames."""
    from concurrent.futures import ThreadPoolExecutor

    from ._filters import _WORKERS

    raw = memoryview(rows).cast("B")
    block = 512 * 1024
    if len(raw) <= block:
        return zlib.compress(raw, 6)

    def encode(start):
        # A sync flush leaves a byte-aligned, non-final block. Each worker starts
        # with an empty history so it never references a previous worker's data.
        encoder = zlib.compressobj(6, wbits=-15)
        end = start + block
        mode = zlib.Z_FINISH if end >= len(raw) else zlib.Z_SYNC_FLUSH
        return encoder.compress(raw[start:end]) + encoder.flush(mode)

    with ThreadPoolExecutor(_WORKERS) as pool:
        parts = list(pool.map(encode, range(0, len(raw), block)))
    # RFC 1950 header for the default compression level and a 32 KiB window.
    return b"".join([b"\x78\x9c", *parts, struct.pack(">I", zlib.adler32(raw))])


def text_chunk(key, value):
    """tEXt for plain Latin-1 text, otherwise iTXt in UTF-8."""
    try:
        return chunk(b"tEXt", key.encode("latin-1") + b"\0" + value.encode("latin-1"))
    except UnicodeEncodeError:
        return itxt_chunk(key, value)


def itxt_chunk(key, value):
    return chunk(b"iTXt", key.encode("latin-1") + b"\0\0\0\0\0" + value.encode("utf-8"))


def _spatial(wcs):
    """Where the picture is on the sky, for a plain north-or-any-angle projection without distortion."""
    import numpy as np

    if wcs is None or not wcs.has_celestial or wcs.sip is not None or not wcs.array_shape:
        return {}
    w = wcs.celestial
    m = w.pixel_scale_matrix
    sign = 1 if np.linalg.det(m) < 0 else -1  # usual sky: east to the left
    frame = (w.wcs.radesys or "ICRS").strip().upper()
    height, width = w.array_shape
    return {
        "Spatial.CoordinateFrame": frame if frame in ("ICRS", "FK5", "FK4") else "ICRS",
        "Spatial.Equinox": "2000.0",
        "Spatial.ReferenceValue": [f"{v:.10g}" for v in w.wcs.crval],
        "Spatial.ReferenceDimension": [str(width), str(height)],
        "Spatial.ReferencePixel": [f"{v:.10g}" for v in w.wcs.crpix],
        "Spatial.Scale": [f"{-sign * np.hypot(*m[:, 0]):.10g}", f"{np.hypot(*m[:, 1]):.10g}"],
        "Spatial.Rotation": f"{np.degrees(np.arctan2(-sign * m[0, 1], m[1, 1])) + 0.0:.10g}",
        "Spatial.CoordsystemProjection": w.wcs.ctype[0][-3:],
        "Spatial.Quality": "Full",
    }


def avm_fields(record, wcs=None):
    """AVM tags for a provenance record as written by ``astro-render grade``."""
    layers = record.get("layers") or []

    def column(key):
        return [str(q.get(key) or "-") for q in layers]

    out = {
        "MetadataVersion": "1.2",
        "Type": {"measured": "Observation", "simulated": "Simulation"}.get(record.get("kind")),
        "Subject.Name": sorted({str(q["target"]) for q in layers if q.get("target")}),
    }
    if layers:
        out |= {
            "Facility": column("telescope"),
            "Instrument": column("instrument"),
            "Spectral.Bandpass": column("filter"),
            "Temporal.StartTime": column("date"),
            "Temporal.IntegrationTime": column("exposure_s"),
            "DatasetID": column("file"),
        }
    return {k: v for k, v in (out | _spatial(wcs)).items() if v and set(v) != {"-"}}


def xmp(fields, description=None):
    """An XMP packet with AVM tags; lists become ordered sequences."""
    body = []
    for key, value in fields.items():
        if isinstance(value, list):
            kind = "Bag" if key == "Subject.Name" else "Seq"
            items = "".join(f"<rdf:li>{escape(v)}</rdf:li>" for v in value)
            value = f"<rdf:{kind}>{items}</rdf:{kind}>"
        else:
            value = escape(value)
        body.append(f"<avm:{key}>{value}</avm:{key}>")
    if description:
        text = escape(description)
        body.append(
            f'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{text}</rdf:li></rdf:Alt></dc:description>'
        )
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" xmlns:avm="{_AVM}" xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        + "\n".join(body)
        + '\n</rdf:Description></rdf:RDF></x:xmpmeta>\n<?xpacket end="w"?>'
    )


def png_chunks(record, wcs=None):
    """Every text chunk for one picture."""
    from . import __version__

    out = text_chunk("Software", f"astro-render {__version__}")
    if not record and wcs is None:
        return out
    record = record or {}
    if record.get("note"):
        out += text_chunk("Description", record["note"])
    names = [", ".join(str(v) for v in row.values()) for row in record.get("sources") or []]
    if names:
        out += text_chunk("Source", "; ".join(names))
    out += itxt_chunk("astro-render", json.dumps(record, ensure_ascii=False))
    return out + itxt_chunk("XML:com.adobe.xmp", xmp(avm_fields(record, wcs), record.get("note")))


def read_provenance(path):
    """The record that write_png stored in a PNG, or None."""
    from PIL import Image

    with Image.open(path) as im:
        text = getattr(im, "text", {}).get("astro-render")
    return json.loads(text) if text else None
