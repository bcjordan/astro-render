"""Read who observed what, when and through which filter from a FITS header."""

from __future__ import annotations

#: Names as they appear in TELESCOP or OBSERVAT cards, in capitals, and what to print instead.
_FULL_NAMES = {
    "JWST": "James Webb Space Telescope",
    "HST": "Hubble Space Telescope",
    "CHANDRA": "Chandra X-ray Observatory",
    "SPITZER": "Spitzer Space Telescope",
    "WISE": "Wide-field Infrared Survey Explorer",
    "NEOWISE": "Wide-field Infrared Survey Explorer",
    "EUCLID": "Euclid",
    "ROMAN": "Nancy Grace Roman Space Telescope",
    "WFIRST": "Nancy Grace Roman Space Telescope",
    "RUBIN": "Vera C. Rubin Observatory",
    "LSST": "Vera C. Rubin Observatory",
    "SIMONYI": "Vera C. Rubin Observatory",
    "SIMONYI SURVEY TELESCOPE": "Vera C. Rubin Observatory",
    "VLT": "Very Large Telescope",
    "ESO-VLT": "Very Large Telescope",
    "SUBARU": "Subaru Telescope",
    "ZTF": "Zwicky Transient Facility",
    "SDSS": "Sloan Digital Sky Survey",
    "ALMA": "Atacama Large Millimeter/submillimeter Array",
    "MEERKAT": "MeerKAT",
    "ASKAP": "Australian SKA Pathfinder",
}
_EMPTY = {"", "N/A", "NONE", "CLEAR", "CLEARP", "UNKNOWN"}


def _first(headers, *keys):
    for key in keys:
        for h in headers:
            value = h.get(key)
            if value is not None and str(value).strip().upper() not in _EMPTY:
                return value
    return None


def _telescope(headers):
    """Full name where the card is a known short form, otherwise the card as written.

    ZTF images name the telescope P48 and SDSS images name it 2.5m, so another card has to
    confirm the survey before either is renamed."""
    raw = _first(headers, "TELESCOP", "OBSERVAT")
    if raw is None:
        return None
    raw = str(raw).strip()
    key = raw.upper()
    if key.startswith("ESO-VLT"):  # ESO-VLT-U1 to U4 and ESO-VLTI
        return _FULL_NAMES["ESO-VLT"]
    if key == "P48" and "ZTF" in str(_first(headers, "INSTRUME") or "").upper():
        return _FULL_NAMES["ZTF"]
    if key == "2.5M" and "SDSS" in str(_first(headers, "ORIGIN", "SURVEY") or "").upper():
        return _FULL_NAMES["SDSS"]
    return _FULL_NAMES.get(key, raw)


def _filters(headers):
    """Filter names in the order the light meets them, without the empty wheel positions.

    JWST keeps the second wheel in PUPIL. Hubble's older cameras use FILTER1 and FILTER2,
    WFPC2 uses FILTNAM1 and FILTNAM2, and Hubble writes CLEAR1S and similar for an empty slot."""
    found = []
    for key in ("FILTER", "PUPIL", "FILTER1", "FILTER2", "FILTNAM1", "FILTNAM2"):
        value = str(_first(headers, key) or "").strip()
        skip = not value or value.upper().startswith("CLEAR") or key == "PUPIL" and value[0] != "F"
        if not skip and value not in found:
            found.append(value)
    if found:
        return "+".join(found)
    telescope = str(_first(headers, "TELESCOP") or "").upper()
    if telescope in ("WISE", "NEOWISE") and _first(headers, "BAND") is not None:
        return f"W{_first(headers, 'BAND')}"
    if telescope == "SPITZER" and _first(headers, "CHNLNUM") is not None:
        return f"channel {_first(headers, 'CHNLNUM')}"
    value = _first(headers, "HIERARCH ESO INS FILT1 NAME")
    return str(value).strip() if value is not None else None


def provenance(*headers):
    """A plain dictionary from one or more FITS headers (primary first, then science).

    Keys whose cards are missing are left out rather than guessed."""
    programme = _first(headers, "PROGRAM", "PROPOSID", "PROP_ID", "PROP-ID", "HIERARCH ESO OBS PROG ID")
    if programme is not None:
        programme = str(programme).strip().lstrip("0")
    elif _first(headers, "SEQ_NUM") is not None:  # Chandra event files name a sequence, not a proposal
        programme = f"sequence {_first(headers, 'SEQ_NUM')}"
    exposure = _first(headers, "EFFEXPTM", "TEXPTIME", "EXPTIME", "EXPOSURE")
    out = dict(
        telescope=_telescope(headers),
        instrument=_first(headers, "INSTRUME"),
        detector=_first(headers, "DETECTOR"),
        filter=_filters(headers),
        programme=programme,
        target=_first(headers, "OBJECT", "TARGNAME", "TARGPROP"),
        observation=_first(headers, "OBS_ID", "ASN_ID", "ROOTNAME", "OBSERVTN"),
        date=str(_first(headers, "DATE-OBS", "DATE-BEG", "TDATEOBS") or "")[:10] or None,
        exposure_s=float(exposure) if isinstance(exposure, (int, float)) else None,
        unit=_first(headers, "BUNIT"),
        file=_first(headers, "FILENAME"),
        calibration=_first(headers, "CAL_VER", "OPUS_VER", "ASCDSVER"),
        reference_context=_first(headers, "CRDS_CTX"),
    )
    return {k: v for k, v in out.items() if v is not None}


#: Cards that a joined image keeps from its tiles.
KEEP = ("TELESCOP", "INSTRUME", "FILTER", "BUNIT", "DATE-OBS", "OBJECT")


def core_cards(*headers):
    """The cards of KEEP exactly as the file wrote them. Missing cards are left out.

    FILTER falls back to the joined names of the filter wheels, and OBJECT to TARGNAME."""
    out = {k: _first(headers, k) for k in KEEP}
    out["FILTER"] = _filters(headers)
    out["OBJECT"] = _first(headers, "OBJECT", "TARGNAME", "TARGPROP")
    return {k: v for k, v in out.items() if v is not None}


def merge_cards(records):
    """One set of core cards for several tiles.

    Equal values are kept. DATE-OBS becomes the earliest. Different units raise ValueError,
    because their sum means nothing. Any other disagreement becomes MULTIPLE, the value
    that Hubble products use, and the tiles' own values go to HISTORY cards."""
    out = {}
    for key in KEEP:
        values = [str(r[key]).strip() for r in records if key in r]
        if not values:
            continue
        if key == "DATE-OBS":
            out[key] = min(values)
        elif len(set(values)) == 1:
            out[key] = values[0]
        elif key == "BUNIT":
            raise ValueError("the tiles have different units: " + ", ".join(sorted(set(values))))
        else:
            out[key] = "MULTIPLE"
    return out


def source_rows(records):
    """Group provenance records into the rows a viewer shows: one per telescope, programme and camera."""
    rows = {}
    for r in records:
        key = tuple(str(r.get(k) or "") for k in ("telescope", "programme", "instrument"))
        row = rows.setdefault(key, dict(filters=[], dates=[]))
        for name, field in (("filters", "filter"), ("dates", "date")):
            if r.get(field) and r[field] not in row[name]:
                row[name].append(r[field])
    out = []
    for (telescope, programme, instrument), row in rows.items():
        dates = sorted(row["dates"])
        span = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}" if dates else ""
        entry = dict(
            telescope=telescope,
            programme=programme,
            instrument=instrument,
            filters=", ".join(sorted(row["filters"])),
            dates=span,
        )
        out.append({k: v for k, v in entry.items() if v})
    return out
