"""Finish a single video track from the FFmpeg MP4 muxer, one sample at a time."""

import struct


def _box(name, body):
    return struct.pack(">I4s", 8 + len(body), name) + body


def _children(data):
    at = 0
    while at < len(data):
        size, name = struct.unpack_from(">I4s", data, at)
        if size < 8 or at + size > len(data):
            raise ValueError("invalid MP4 index")
        yield name, data[at + 8 : at + size]
        at += size


def _sei(messages):
    # Escape the complete RBSP, including start codes spanning field boundaries.
    nal = bytearray(b"\x4e\x01")
    for value in messages + b"\x80":
        if value <= 3 and nal[-2:] == b"\0\0":
            nal.append(3)
        nal.append(value)
    return struct.pack(">I", len(nal)) + nal


def _metadata(codec, display, light):
    if codec == "hevc":
        # Prefix SEI, payload types 137 (MDCV) and 144 (CLL).
        return _sei(b"\x89\x18" + display + b"\x90\x04" + light)
    # AV1 metadata OBUs use fixed-point chromaticities and luminance.
    g1, g2, b1, b2, r1, r2, x, y, high, low = struct.unpack(">8HII", display)
    chroma = [round(c * 65536 / 50000) for c in (r1, r2, g1, g2, b1, b2, x, y)]
    mdcv = struct.pack(">8HII", *chroma, round(high * 256 / 10000), round(low * 16384 / 10000))
    return b"\x2a\x1a\x02" + mdcv + b"\x80\x2a\x06\x01" + light + b"\x80"


def _frame_start(sample, codec):
    """Skip access unit delimiters and parameter sets on a sync sample."""
    at = 0
    while at < len(sample):
        if codec == "hevc":
            if (sample[at + 4] >> 1) & 63 < 32:
                return at
            at += 4 + struct.unpack_from(">I", sample, at)[0]
        else:
            header = sample[at]
            if (header >> 3) & 15 in (3, 6):
                return at
            if not header & 2:
                raise ValueError("missing AV1 OBU length")
            at += 1 + bool(header & 4)
            size = 0
            for shift in range(0, 56, 7):
                b = sample[at]
                at += 1
                size |= (b & 127) << shift
                if b < 128:
                    break
            at += size
    raise ValueError("no frame in sync sample")


def _index(source):
    """Read only ftyp and moov, skipping even extended-size mdat boxes."""
    boxes = {}
    while header := source.read(8):
        size, name = struct.unpack(">I4s", header)
        if size == 1:
            size = struct.unpack(">Q", source.read(8))[0] - 8
        if size < 8:
            raise ValueError("invalid top-level MP4 box")
        if name == b"mdat":
            boxes[name] = (source.tell(), size - 8)
        if name in (b"ftyp", b"moov"):
            boxes[name] = source.read(size - 8)
        else:
            source.seek(size - 8, 1)
    return _box(b"ftyp", boxes[b"ftyp"]), boxes[b"moov"], boxes[b"mdat"]


def finish(source, destination, codec, display, light):
    """Add metadata at every sync sample and move the updated index ahead of mdat.

    The input is the private, nonfragmented, video-only file made by the
    writer. Its contiguous samples can be described by a single 64-bit chunk.
    Preserve composition offsets, decode order and edit lists, including B frames.
    """
    ftyp, movie, (start, length) = _index(source)
    route = (b"trak", b"mdia", b"minf", b"stbl")
    original = movie
    for key in route:
        original = dict(_children(original))[key]
    table = dict(_children(original))
    fixed, n = struct.unpack_from(">II", table[b"stsz"], 4)
    sizes = [fixed] * n if fixed else list(struct.unpack_from(f">{n}I", table[b"stsz"], 12))
    if sum(sizes) != length:
        raise ValueError("expected contiguous video samples")
    sync = set(range(n))
    if b"stss" in table:
        sync = {i - 1 for (i,) in struct.iter_unpack(">I", table[b"stss"][8:])}
    extra = _metadata(codec, display, light)
    tag = b"hvc1" if codec == "hevc" else b"av01"
    desc = table[b"stsd"]
    entry = dict(_children(desc[8:]))[tag]
    fields = dict(_children(entry[78:]))
    fields.update({b"mdcv": display, b"clli": light})
    table[b"stsd"] = desc[:8] + _box(tag, entry[:78] + b"".join(_box(k, v) for k, v in fields.items()))
    updated = [s + (len(extra) if i in sync else 0) for i, s in enumerate(sizes)]
    table[b"stsz"] = struct.pack(f">III{n}I", 0, 0, n, *updated)
    table[b"stsc"] = struct.pack(">5I", 0, 1, 1, n, 1)
    table.pop(b"stco", None)

    def rewrite(data, path):
        if not path:
            return b"".join(_box(k, v) for k, v in table.items())
        return b"".join(_box(k, rewrite(v, path[1:]) if k == path[0] else v) for k, v in _children(data))

    table[b"co64"] = struct.pack(">IIQ", 0, 1, 0)
    offset = len(ftyp) + 8 + len(rewrite(movie, route)) + 16
    table[b"co64"] = struct.pack(">IIQ", 0, 1, offset)
    destination.write(ftyp + _box(b"moov", rewrite(movie, route)))
    destination.write(struct.pack(">I4sQ", 1, b"mdat", 16 + sum(updated)))
    source.seek(start)
    for i, size in enumerate(sizes):
        sample = source.read(size)
        if len(sample) != size:
            raise ValueError("truncated video sample")
        if i in sync:
            at = _frame_start(sample, codec)
            destination.write(sample[:at])
            destination.write(extra)
            sample = memoryview(sample)[at:]
        destination.write(sample)


def inspect_metadata(path, codec, display, pq):
    """Check the video sample entry and first access unit independently of ffprobe."""
    with open(path, "rb") as source:
        _, data, (start, _) = _index(source)
        for key in (b"trak", b"mdia", b"minf", b"stbl"):
            data = dict(_children(data))[key]
        table = dict(_children(data))
        entry = dict(_children(table[b"stsd"][8:]))[b"hvc1" if codec == "hevc" else b"av01"]
        fields = dict(_children(entry[78:]))
        if not pq:
            if b"clli" in fields or b"mdcv" in fields:
                raise ValueError("unexpected HDR10 metadata in HLG")
            return None
        light = fields.get(b"clli", b"")
        if fields.get(b"mdcv") != display or len(light) != 4:
            raise ValueError("missing or incorrect MP4 mastering or light data")
        size = (
            struct.unpack_from(">I", table[b"stsz"], 4)[0] or struct.unpack_from(">I", table[b"stsz"], 12)[0]
        )
        source.seek(start)
        sample = source.read(size)
        at = _frame_start(sample, codec)
        prefix = sample[:at]
        # Earlier x265 releases wrote each message in its own prefix NAL.
        separate = (
            codec == "hevc" and _sei(b"\x89\x18" + display) in prefix and _sei(b"\x90\x04" + light) in prefix
        )
        if not separate and _metadata(codec, display, light) not in prefix:
            raise ValueError("missing or inconsistent keyframe HDR metadata")
        return struct.unpack(">HH", light)
