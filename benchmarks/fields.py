"""The public observations behind every measured number: nine fields from three telescopes.

Six are nebulae, where narrow bands or X-ray ranges get colours that no eye would see. Three were
added in version 0.2.0 because their colours mean something: blue is young stars or a lensed arc,
red is dust or an old galaxy. They were chosen, with their centres, sizes and bands, before any
of them had been graded.

Bands run from the shortest wavelength to the longest. All files are in open archives and need
no account: MAST for Webb and Hubble, HEASARC for Chandra."""

MAST = "https://stpubdata.s3.us-east-1.amazonaws.com/"
CHANDRA = "https://nasa-heasarc.s3.amazonaws.com/chandra/data/byobsid/"


def _pa30(band):
    return [
        f"{MAST}jwst/public/jw09111/L3/t/{o[:4]}/jw09111-{o}_miri_{band}_i2d.fits"
        for o in ("o002_t002", "o004_t004", "o005_t005")
    ]


def _crab(band):
    return [
        f"{MAST}hst/public/if85/hst_17500_0{v}/hst_17500_0{v}_wfc3_uvis_{band}_if850{v}_drc.fits"
        for v in range(1, 7)
    ]


def _eta(band, *roots):
    base = f"{MAST}hst/public/ie2w/hst_15823_04/hst_15823_04_wfc3_uvis_{band}_"
    return [f"{base}{r}_drc.fits" for r in roots]


def _sn(band):
    return [f"{MAST}jwst/public/jw07575/L3/t/o001/jw07575-o001_t001_nircam_clear-{band}_i2d.fits"]


def _casa(band):
    return [f"{MAST}jwst/public/jw01947/L3/t/o001/jw01947-o001_t010_miri_{band}_i2d.fits"]


def _m51(band):
    """Two of the six pointings of the 2005 mosaic, four dithers each."""
    base = f"{MAST}hst/public/j97c/hst_10452_"
    return [
        f"{base}{v}/hst_10452_{v}_acs_wfc_{band}_j97c{v}_drc.fits" for v in (31, 32, 33, 34, 41, 42, 43, 44)
    ]


def _ngc1566(band):
    return [f"{MAST}jwst/public/jw02107/L3/t/o025/jw02107-o025_t007_nircam_clear-{band}_i2d.fits"]


def _smacs(band):
    return [f"{MAST}jwst/public/jw02736/L3/t/o001/jw02736-o001_t001_nircam_clear-{band}_i2d.fits"]


# center: RA and Dec in degrees. scale: arcseconds per pixel.
FIELDS = dict(
    pa30=dict(
        name="Pa 30",
        telescope="Webb MIRI",
        center=(13.296644, 67.500655),
        scale=0.154,
        size=1600,
        bands={b.upper(): _pa30(b) for b in ("f770w", "f1280w", "f2550w")},
    ),
    casa=dict(
        name="Cas A",
        telescope="Webb MIRI",
        center=(350.8662, 58.8130),
        scale=0.224,
        size=1600,
        bands={b.upper(): _casa(b) for b in ("f770w", "f1280w", "f2100w")},
    ),
    casa_xray=dict(
        name="Cas A, X-ray",
        telescope="Chandra ACIS-S",
        center=(350.8662, 58.8130),
        scale=0.492,
        size=800,
        bands={"4-6 keV": (4.0, 6.0), "1.5-3 keV": (1.5, 3.0), "0.5-1.5 keV": (0.5, 1.5)},
        events=[
            CHANDRA + "5/19605/primary/acisf19605N002_evt2.fits.gz",
            CHANDRA + "6/19606/primary/acisf19606N002_evt2.fits.gz",
        ],
    ),
    crab=dict(
        name="Crab Nebula",
        telescope="Hubble WFC3",
        center=(83.6330, 22.0145),
        scale=0.25,
        size=1600,
        bands={b.upper(): _crab(b) for b in ("f502n", "f631n", "f673n")},
    ),
    eta=dict(
        name="Eta Carinae",
        telescope="Hubble WFC3",
        center=(161.26477, -59.68446),
        scale=0.04,
        size=1200,
        combine="lower of two",  # two exposures per band; the lower value drops cosmic rays
        bands=dict(
            F280N=_eta("f280n", "ie2w04o8", "ie2w04oi"),
            F336W=_eta("f336w", "ie2w04oc", "ie2w04ol"),
            F658N=_eta("f658n", "ie2w04og", "ie2w04op"),
        ),
    ),
    sn1987a=dict(
        name="SN 1987A",
        telescope="Webb NIRCam",
        center=(83.86662, -69.26977),
        scale=0.0125,
        size=1000,
        bands={b.upper(): _sn(b) for b in ("f150w", "f200w", "f444w")},
    ),
    m51=dict(
        name="M51",
        telescope="Hubble ACS",
        center=(202.4672, 47.2100),
        scale=0.12,
        size=1400,
        bands={b.upper(): _m51(b) for b in ("f435w", "f555w", "f814w")},
    ),
    ngc1566=dict(
        name="NGC 1566",
        telescope="Webb NIRCam",
        center=(65.0017, -54.9380),
        scale=0.064,
        size=1500,
        bands={b.upper(): _ngc1566(b) for b in ("f200w", "f300m", "f335m")},
    ),
    smacs=dict(
        name="SMACS J0723",
        telescope="Webb NIRCam",
        center=(110.8270, -73.4546),
        scale=0.06,
        size=1500,
        bands={b.upper(): _smacs(b) for b in ("f090w", "f200w", "f444w")},
    ),
)

#: Fields where the colour of light carries physical meaning, treated separately in the report.
NATURAL = ("m51", "ngc1566", "smacs")
