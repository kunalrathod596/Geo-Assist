"""Curve families, unit vocabulary and physical limits.

Everything in this file is a plain table so that a geoscientist can read it,
argue with it and override it.  Nothing here changes data: the loader uses it
to *label* curves, and the QC functions use it to *suggest* limits.

Canonical (industry standard, metric depth) units used across geoassist:

=========  ==========  ======================================
family     unit        notes
=========  ==========  ======================================
DEPTH      m           measured depth, positive down
GR         gAPI        gamma ray
RHOB       g/cc        bulk density
NPHI       v/v         neutron porosity, limestone units
DT         us/ft       compressional slowness
DTS        us/ft       shear slowness
VP, VS     m/s         velocities
RT, RS     ohm.m       deep / shallow resistivity
CALI, BS   in          caliper, bit size
PEF        b/e         photo-electric factor
DRHO       g/cc        density correction
SP         mV          spontaneous potential
IP, IS     m/s*g/cc    acoustic / shear impedance
VPVS       ratio
=========  ==========  ======================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Family:
    """One curve family: how to recognise it and what is physically plausible."""

    name: str
    unit: str                                   # canonical unit
    mnemonics: tuple[str, ...]                  # exact mnemonic aliases (upper case)
    keywords: tuple[str, ...] = ()              # substrings of the description / label
    exclude: tuple[str, ...] = ()               # substrings that veto a keyword match
    limits: tuple[float, float] | None = None   # physically plausible range, canonical unit
    spike_floor: float = 0.0                    # smallest jump worth calling a spike
    log_scale: bool = False                     # QC in log10 space (resistivity)
    categorical: bool = False                   # lithology, facies, zone codes
    description: str = ""


# Order matters: the first family that matches wins.  Keyword matching is a
# fallback used only when the mnemonic is not recognised, which is what the
# vendor "Name = P-wave Pred_corr - Type = ..." exports need.
FAMILIES: tuple[Family, ...] = (
    Family("DEPTH", "m", ("DEPT", "DEPTH", "MD", "TDEP", "DEPTH_F", "BOREHOLE-DEPTH"),
           ("domain curve", "measured depth"), description="Measured depth"),
    Family("IP", "m/s*g/cc", ("IP", "AI", "ZP", "PIMP", "P-IMPEDANCE"),
           ("p-impedance", "p impedance", "acoustic impedance"),
           ("residual", "trend"), limits=(2000.0, 22000.0), spike_floor=300.0,
           description="Acoustic impedance"),
    Family("IS", "m/s*g/cc", ("IS", "SI", "ZS", "SIMP", "S-IMPEDANCE"),
           ("s-impedance", "s impedance", "shear impedance"),
           ("residual", "trend"), limits=(500.0, 14000.0), spike_floor=200.0,
           description="Shear impedance"),
    Family("VPVS", "ratio", ("VPVS", "VP/VS", "VPVS_RATIO"), ("vpvs", "vp/vs"),
           ("residual", "trend"), limits=(1.42, 4.0), spike_floor=0.05,
           description="Vp/Vs ratio"),
    Family("GR", "gAPI", ("GR", "GRC", "SGR", "CGR", "GRD", "GRS", "GR_EDTC", "HSGR",
                          "ECGR", "GAMMA", "GR_F"),
           ("gamma",), limits=(0.0, 300.0), spike_floor=8.0, description="Gamma ray"),
    Family("RHOB", "g/cc", ("RHOB", "RHOZ", "ZDEN", "DEN", "DENS", "RHO", "DENSITY",
                            "DENSITY_F", "HRHO"),
           ("density", "bulk dens"), ("porosity", "correction", "corr.", "phi"),
           limits=(1.5, 3.2), spike_floor=0.05, description="Bulk density"),
    Family("DRHO", "g/cc", ("DRHO", "HDRA", "ZCOR", "DCOR"), ("density correction",),
           limits=(-0.5, 0.5), spike_floor=0.05, description="Density correction"),
    Family("NPHI", "v/v", ("NPHI", "TNPH", "NPOR", "CNC", "NPHI_LS", "NEU", "NEUT",
                           "NEUTRON", "NEUTRON_F", "CNCF", "HNPO", "APLC"),
           ("neutron",), limits=(-0.15, 1.0), spike_floor=0.03,
           description="Neutron porosity"),
    Family("DTS", "us/ft", ("DTS", "DTSM", "DTSH", "DTS1", "SHEAR_SONIC", "SHEAR_SONIC_F",
                            "DT_S", "DTSHEAR"),
           ("s-wave", "shear sonic", "shear slowness", "shear"), ("impedance", "velocity"),
           limits=(60.0, 650.0), spike_floor=8.0, description="Shear slowness"),
    Family("DT", "us/ft", ("DT", "DTC", "DTCO", "DTP", "AC", "SONIC", "SONIC_F", "DT24",
                           "DTLN", "DTL", "DT4P"),
           ("p-wave", "sonic", "compressional", "slowness"), ("impedance", "velocity", "shear"),
           limits=(40.0, 240.0), spike_floor=5.0, description="Compressional slowness"),
    Family("VP", "m/s", ("VP", "VEL", "VELP", "PVEL"), ("p-velocity", "p velocity"),
           limits=(1200.0, 7500.0), spike_floor=150.0, description="P velocity"),
    Family("VS", "m/s", ("VS", "VELS", "SVEL"), ("s-velocity", "s velocity"),
           limits=(300.0, 4500.0), spike_floor=100.0, description="S velocity"),
    Family("RT", "ohm.m", ("RT", "RD", "ILD", "LLD", "RDEP", "AT90", "AHT90", "RLA5",
                           "HDRS", "RESD", "RESISTIVITY", "RESISTIVITY_F", "M2R9", "RILD"),
           ("deep resist", "resistivity"), ("shallow", "medium", "micro", "flush"),
           limits=(0.05, 20000.0), spike_floor=0.15, log_scale=True,
           description="Deep resistivity"),
    Family("RS", "ohm.m", ("RS", "ILM", "LLS", "RMED", "AT30", "AHT30", "RLA3", "HMRS",
                           "MSFL", "RXO", "RXOZ", "SFLU", "RILM"),
           ("shallow resist", "medium resist", "micro"), (), limits=(0.05, 20000.0),
           spike_floor=0.15, log_scale=True, description="Shallow / medium resistivity"),
    Family("CALI", "in", ("CALI", "CAL", "HCAL", "C1", "C2", "CALS", "DCAL", "CALX",
                          "CALY", "LCAL"),
           ("caliper",), limits=(3.0, 30.0), spike_floor=0.5, description="Caliper"),
    Family("BS", "in", ("BS", "BIT", "BITSIZE"), ("bit size",), limits=(3.0, 30.0),
           description="Bit size"),
    Family("PEF", "b/e", ("PEF", "PE", "PEFZ", "PEF8", "HPRA"), ("photoelectric",),
           limits=(0.0, 10.0), spike_floor=0.5, description="Photo-electric factor"),
    Family("SP", "mV", ("SP", "SPBR"), ("spontaneous",), spike_floor=10.0,
           description="Spontaneous potential"),
    Family("LITHO", "code", ("LITH", "LITHO", "LITHOLOGY", "LITHOLOGY_FINAL", "FACIES",
                             "LITHFILL"),
           ("lithology", "facies", "lithfill"), categorical=True,
           description="Lithology / facies code"),
    Family("ZONE", "code", ("ZONE", "ZONES", "FLAG"), ("zone",), categorical=True,
           description="Zone / flag code"),
)

FAMILY_BY_NAME: dict[str, Family] = {f.name: f for f in FAMILIES}

# Suffixes that vendors and earlier scripts glue onto standard mnemonics.
_SUFFIX_RE = re.compile(r"(:\d+|#\d+|_F|_SMOOTH|_SM|_ED|_EDIT|_CORR|_PRED|_FINAL|_NORM|_\d+)$",
                        re.I)


def _keyword_family(text: str) -> str | None:
    text = text.lower()
    if not text.strip():
        return None
    for fam in FAMILIES:
        if any(k in text for k in fam.keywords) and not any(e in text for e in fam.exclude):
            return fam.name
    return None


def identify_family(mnemonic: str, description: str = "", label: str = "",
                    prefer_description: bool = False) -> str | None:
    """Return the family name of a curve, or ``None`` when it is not recognised.

    The mnemonic is tried first (exactly, then without common suffixes such as
    ``_F`` or ``:1``).  Only when that fails are keywords looked for in the
    description and the column label.  ``prefer_description=True`` reverses
    the order; the LAS reader uses it for vendor exports whose mnemonics repeat
    (``DT`` for both P and S slowness) and only the description is reliable.
    """
    if prefer_description:
        fam = _keyword_family(f"{description} {label}")
        if fam:
            return fam
    m = (mnemonic or "").strip().upper()
    candidates = [m]
    stripped = m
    while True:
        new = _SUFFIX_RE.sub("", stripped)
        if new == stripped or not new:
            break
        stripped = new
        candidates.append(stripped)
    for cand in candidates:
        for fam in FAMILIES:
            if cand in fam.mnemonics:
                return fam.name

    return _keyword_family(f"{description} {label}")


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

# Spelling variants -> one canonical spelling.  Keys are upper case with spaces removed.
UNIT_ALIASES: dict[str, str] = {
    "M": "m", "METER": "m", "METERS": "m", "METRE": "m", "METRES": "m",
    "F": "ft", "FT": "ft", "FEET": "ft", "FOOT": "ft",
    "GAPI": "gAPI", "API": "gAPI", "GAPIU": "gAPI", "APIU": "gAPI",
    "G/CC": "g/cc", "G/CM3": "g/cc", "G/C3": "g/cc", "GM/CC": "g/cc", "GR/CC": "g/cc",
    "G/CM^3": "g/cc", "GCC": "g/cc", "G/CMC": "g/cc",
    "KG/M3": "kg/m3", "K/M3": "kg/m3", "KG/M^3": "kg/m3",
    "V/V": "v/v", "FRAC": "v/v", "DEC": "v/v", "FRACTION": "v/v", "M3/M3": "v/v",
    "CFCF": "v/v", "CF/CF": "v/v", "PU": "%", "%": "%", "PERCENT": "%", "P.U.": "%",
    "LSPU": "%", "SSPU": "%",
    "US/FT": "us/ft", "US/F": "us/ft", "USEC/FT": "us/ft", "USFT": "us/ft",
    "MICROSEC/FT": "us/ft", "US/FOOT": "us/ft",
    "US/M": "us/m", "USEC/M": "us/m", "USM": "us/m",
    "M/S": "m/s", "M/SEC": "m/s", "MPS": "m/s",
    "KM/S": "km/s", "KM/SEC": "km/s",
    "FT/S": "ft/s", "FT/SEC": "ft/s", "FPS": "ft/s",
    "OHMM": "ohm.m", "OHM.M": "ohm.m", "OHM-M": "ohm.m", "OHMS": "ohm.m", "OHM": "ohm.m",
    "IN": "in", "INCH": "in", "INCHES": "in", "MM": "mm", "CM": "cm",
    "B/E": "b/e", "B/ELEC": "b/e", "BARN/E": "b/e", "BARNS/E": "b/e",
    "MV": "mV",
}

# (from, to) -> multiply factor.  Simple linear conversions only.
_FACTORS: dict[tuple[str, str], float] = {
    ("ft", "m"): 0.3048,
    ("kg/m3", "g/cc"): 1.0e-3,
    ("%", "v/v"): 0.01,
    ("us/m", "us/ft"): 0.3048,
    ("km/s", "m/s"): 1000.0,
    ("ft/s", "m/s"): 0.3048,
    ("mm", "in"): 1.0 / 25.4,
    ("cm", "in"): 1.0 / 2.54,
}


def normalise_unit(unit: str | None) -> str:
    """Map a unit spelling found in a file to geoassist's canonical spelling.

    Unknown units are returned unchanged (stripped) so nothing is lost.
    """
    if unit is None:
        return ""
    u = str(unit).strip()
    key = u.upper().replace(" ", "")
    return UNIT_ALIASES.get(key, u)


def conversion_factor(from_unit: str, to_unit: str) -> float | None:
    """Multiplicative factor from one unit to another, or ``None`` if unknown."""
    a, b = normalise_unit(from_unit), normalise_unit(to_unit)
    if a == b:
        return 1.0
    if (a, b) in _FACTORS:
        return _FACTORS[(a, b)]
    if (b, a) in _FACTORS:
        return 1.0 / _FACTORS[(b, a)]
    return None


def guess_unit_from_values(family: str, median: float) -> str | None:
    """Suggest a unit from the magnitude of the data when the header unit is
    blank or suspicious.  Returns ``None`` when the values look canonical.

    These are *suggestions* for the QC report; they are never applied silently.
    """
    if median != median:  # NaN
        return None
    if family == "NPHI" and median > 1.5:
        return "%"
    if family == "RHOB" and median > 100:
        return "kg/m3"
    if family == "DT" and median > 300:
        return "us/m"
    if family == "DTS" and median > 700:
        return "us/m"
    if family in ("VP", "VS") and median < 10:
        return "km/s"
    if family == "CALI" and median > 40:
        return "mm"
    return None
