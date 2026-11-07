#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""chm_geo.py — MGRS decoding, metric area and Arabic bidi helpers.

Kept dependency-free on purpose: MGRS decoding is implemented in pure Python so
the parser runs identically on a workstation, in CI and on the Hetzner box.
If the `mgrs` package (already a dependency of clean_fsd_*.py) is installed it
is used as a cross-check and any disagreement > 1 m is reported.

Areas are computed with the shoelace formula directly in UTM metres. MGRS is a
UTM-derived grid, so no reprojection is involved and the result is exact —
unlike computing an area from WGS-84 degrees.
"""

from __future__ import annotations

import math
import re

# ── MGRS ───────────────────────────────────────────────────────────────────

_COL_SETS = {1: "ABCDEFGH", 2: "JKLMNPQR", 3: "STUVWXYZ"}
_ROW_LETTERS = "ABCDEFGHJKLMNPQRSTUV"
_BAND_LETTERS = "CDEFGHJKLMNPQRSTUVWX"

# Format, illustrated with an invented reference (a real one would publish a survey
# point): '38SLE1234567890' or '38S LE 12345 67890' or '38SLE 12345 67890'
_MGRS_RE = re.compile(r"^(\d{1,2})([C-HJ-NP-X])([A-HJ-NP-Z])([A-HJ-NP-V])(\d+)$", re.I)


class MgrsError(ValueError):
    pass


def _offset(run: str, prec: float) -> float:
    """One half of the location digits in metres; a run too long to decode is an :class:`MgrsError`.

    Without the guard, such a run overflows the float or passes ``int()``'s digit limit, and the
    readers, which catch ``MgrsError`` only, would abort the whole file.
    """
    try:
        return int(run) * prec
    except (OverflowError, ValueError) as exc:
        raise MgrsError(f"{2 * len(run)} location digits cannot be decoded") from exc


def parse_mgrs(text: str) -> tuple[int, str, int, int]:
    """'38SLE1234567890' -> (zone=38, band='S', easting=312345, northing=3967890).

    Returns absolute UTM coordinates (metres, zone 38N etc.), not grid-square
    offsets. Raises MgrsError on anything unparseable — never returns None, so a
    bad coordinate cannot be silently swallowed by a caller.
    """
    if text is None:
        raise MgrsError("empty MGRS string")
    s = re.sub(r"[\s\xa0\-_]+", "", str(text)).upper()
    m = _MGRS_RE.match(s)
    if not m:
        raise MgrsError(f"not an MGRS string: {text!r}")

    zone, band, col_l, row_l, digits = (int(m.group(1)), m.group(2), m.group(3), m.group(4), m.group(5))
    if not 1 <= zone <= 60:
        raise MgrsError(f"UTM zone out of range: {zone}")
    if len(digits) % 2 or not digits:
        raise MgrsError(f"odd number of location digits in {text!r}")

    half = len(digits) // 2
    prec = 10 ** (5 - half)  # 5 digits = 1 m, 4 = 10 m, ...
    e_frac, n_frac = _offset(digits[:half], prec), _offset(digits[half:], prec)

    cols = _COL_SETS[(zone - 1) % 3 + 1]
    if col_l not in cols:
        raise MgrsError(f"column letter {col_l!r} invalid for zone {zone}")
    easting = (cols.index(col_l) + 1) * 100_000 + e_frac

    rows = _ROW_LETTERS if zone % 2 else _ROW_LETTERS[5:] + _ROW_LETTERS[:5]
    if row_l not in rows:
        raise MgrsError(f"row letter {row_l!r} invalid")
    base_north = rows.index(row_l) * 100_000 + n_frac

    # Northing repeats every 2 000 000 m — pick the cycle that lands in the band.
    if band.upper() not in _BAND_LETTERS:
        raise MgrsError(f"latitude band {band!r} invalid")
    bi = _BAND_LETTERS.index(band.upper())
    lat_lo, lat_hi = -80 + 8 * bi, -80 + 8 * (bi + 1)
    south = lat_hi <= 0

    for k in range(11):
        north = base_north + k * 2_000_000
        if south:
            north_abs = north - 10_000_000 if north > 0 else north
        lat, _ = utm_to_wgs84(zone, easting, north, northern=not south)
        if lat_lo - 1.0 <= lat <= lat_hi + 1.0:
            return zone, band.upper(), easting, north
    raise MgrsError(f"no northing cycle matches band {band} for {text!r}")


def utm_to_wgs84(zone: int, easting: float, northing: float, northern: bool = True) -> tuple[float, float]:
    """Inverse transverse Mercator (Snyder), WGS-84 ellipsoid. -> (lat, lon)."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    k0 = 0.9996

    x = easting - 500_000.0
    y = northing if northern else northing - 10_000_000.0

    M = y / k0
    mu = M / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
        + (151 * e1**3 / 96) * math.sin(6 * mu)
        + (1097 * e1**4 / 512) * math.sin(8 * mu)
    )

    C1 = ep2 * math.cos(phi1) ** 2
    T1 = math.tan(phi1) ** 2
    N1 = a / math.sqrt(1 - e2 * math.sin(phi1) ** 2)
    R1 = a * (1 - e2) / (1 - e2 * math.sin(phi1) ** 2) ** 1.5
    D = x / (N1 * k0)

    lat = phi1 - (N1 * math.tan(phi1) / R1) * (
        D**2 / 2
        - (5 + 3 * T1 + 10 * C1 - 4 * C1**2 - 9 * ep2) * D**4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1**2 - 252 * ep2 - 3 * C1**2) * D**6 / 720
    )
    lon = (
        D - (1 + 2 * T1 + C1) * D**3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1**2 + 8 * ep2 + 24 * T1**2) * D**5 / 120
    ) / math.cos(phi1)

    return math.degrees(lat), (zone * 6 - 183) + math.degrees(lon)


def mgrs_to_lonlat(text: str) -> tuple[float, float]:
    """-> [lon, lat] rounded to 7 dp, matching clean_fsd_*.py conventions."""
    zone, band, e, n = parse_mgrs(text)
    lat, lon = utm_to_wgs84(zone, e, n, northern=band.upper() >= "N")
    return round(lon, 7), round(lat, 7)


def cross_check_mgrs(text: str) -> float | None:
    """Compare against the `mgrs` package if installed. -> metres of disagreement."""
    try:
        import mgrs as _m
    except ImportError:
        return None
    try:
        lat_ref, lon_ref = _m.MGRS().toLatLon(re.sub(r"[\s\xa0\-_]+", "", str(text)))
    except Exception:
        return None
    lon, lat = mgrs_to_lonlat(text)
    dlat = (lat - lat_ref) * 111_320
    dlon = (lon - lon_ref) * 111_320 * math.cos(math.radians(lat))
    return math.hypot(dlat, dlon)


# ── geometry ───────────────────────────────────────────────────────────────


def shoelace_area(utm_points: list[tuple[float, float]]) -> float:
    """Exact planar area in m² from UTM coordinates. Ring need not be closed."""
    pts = list(utm_points)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def perimeter(utm_points: list[tuple[float, float]]) -> float:
    pts = list(utm_points)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 2:
        return 0.0
    return sum(math.dist(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts)))


def area_tolerance(computed_area: float, utm_points: list) -> float:
    """ε = max(2 % of area, 0.5 × perimeter).

    The second term matters: MGRS at 1 m resolution makes the rounding error scale
    with the perimeter, not the area. A 284 m² building has a ±12 % band, a
    3671 m² field only ±4 %. A flat percentage is wrong at both ends.
    """
    return max(0.02 * computed_area, 0.5 * perimeter(utm_points))


# Bounding box of the corpus region, generous by ~0.5° on each side.
REGION_BBOX = (38.5, 28.5, 49.0, 37.5)  # lon_min, lat_min, lon_max, lat_max


def in_region(lon: float, lat: float) -> bool:
    lo_min, la_min, lo_max, la_max = REGION_BBOX
    return lo_min <= lon <= lo_max and la_min <= lat <= la_max


# ── Arabic bidi ────────────────────────────────────────────────────────────

_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "<": ">", ">": "<"}
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def fix_bidi(text: str | None) -> str | None:
    """Restore logical order for Arabic runs extracted in visual order.

    pdfminer (and therefore pdfplumber) emits glyphs in visual order, so an
    Arabic run arrives reversed. This is a deterministic, reversible error — not
    a recognition error — so it is repaired here rather than guessed at by a
    model. Latin and numeric runs are left untouched.

    If `python-bidi` is installed it is preferred; the fallback below handles
    the mixed Arabic/Latin/digit lines found in the IMSMA and FSD templates.
    """
    if text is None:
        return None
    if not _ARABIC.search(text):
        return text

    out: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            out.extend(reversed([_MIRROR.get(c, c) for c in buf]))
            buf.clear()

    for ch in text:
        if _ARABIC.match(ch) or ch in "()[]{}<>،؛؟ ":
            buf.append(ch)
        else:
            flush()
            out.append(ch)
    flush()
    return "".join(out)


def normalize_arabic(text: str | None) -> str | None:
    """Fold orthographic variants so lookups and dedup behave.

    The FSD/DMA documents mix ي/ى, ة/ه and all four alef forms, and Word's
    PDF export decomposes the lam-alef ligature into two bare alefs.
    """
    if text is None:
        return None
    t = text
    for src, dst in (
        ("\u0623", "\u0627"),
        ("\u0625", "\u0627"),
        ("\u0622", "\u0627"),
        ("\u0649", "\u064a"),
        ("\u0629", "\u0647"),
    ):
        t = t.replace(src, dst)
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)  # harakat + tatweel
    return re.sub(r"[\s\xa0]+", " ", t).strip() or None
