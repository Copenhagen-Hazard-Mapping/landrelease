#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""parse_completion_reports.py — FSD/DMA completion reports → validated GeoJSON.

Reads the three report formats found in the CHM corpus and emits one
FeatureCollection in the same conventions as the inherited pilot's polygon-cleaning script, so the
output drops straight into the existing mappings/ + ingest_all.py chain.

  .docx   FSD completion form   — python-docx, native tables, no OCR
  .xlsx   geometry sidecar      — openpyxl; authoritative coordinate source
  .pdf    DMA IMSMA form v22    — pdfplumber text layer + checkbox XObjects

Ring rule (identical to the inherited pilot's polygon-cleaning script, and independently
re-derived here from one record where the shoelace area reproduces field 4.1 exactly):
ring = [SP, TP1 … TPn, SP];  BM is a benchmark reference point and
is NOT a vertex — it is carried as bmLon/bmLat.

Every record is written out. Records failing a gate go to the quarantine file
with their flags rather than being dropped, so a silent parse failure cannot
shrink the corpus unnoticed.

Usage (from project root):
    python parser/parse_completion_reports.py --input-dir <input dir>
    python parser/parse_completion_reports.py --input-dir <dir> --strict
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

_here = str(Path(__file__).resolve().parent)
if _here in sys.path:
    sys.path.remove(_here)
sys.path.insert(0, _here)

from chm_geo import (  # noqa: E402
    MgrsError,
    area_tolerance,
    cross_check_mgrs,
    fix_bidi,
    in_region,
    mgrs_to_lonlat,
    normalize_arabic,
    parse_mgrs,
    perimeter,
    shoelace_area,
)

# One definition of the formula defusing, shared with the package's CSV outputs (D7). Imported by name so
# `parse_completion_reports.csv_safe` keeps working for callers of this module.
from landrelease.safe_text import csv_safe, terminal_safe  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = Path("parsed/completion_reports.geojson")
DEFAULT_QUAR = Path("parsed/completion_reports_quarantine.geojson")
DEFAULT_CSV = Path("parsed/completion_reports_validation.csv")

POINT_RE = re.compile(r"^(BM|SP|SM|TP\s*\d+|T\s*\d+|MPC)\b", re.I)

#: Labels that are *shaped* like a survey point but are not one the ring builder understands:
#: TPA1, TP1A, TPB3, SP2, EP2, "End P1", "End Point 1". Widening the point vocabulary to
#: swallow these would only move the boundary — a label the parser cannot place in a ring is
#: not thereby a contamination finding. They become a third outcome instead: neither.
#: Possessive whitespace runs (L-11 F2b, 6c): the three ``\s*`` were adjacent whenever the optional items between them
#: matched nothing, so a failing match tried every split of a space run - cubic, 2,000 spaces 18 s. No other item
#: matches whitespace, so taking each run whole decides every label as before; the differential test checks it.
POINT_LIKE_RE = re.compile(r"^(?:BM|SM|SP|EP|TP|T|END\s*+P(?:OINT)?)\s*+\d{0,3}\s*+[A-Z]?\s*+\d{0,3}$", re.I)
#: The longest label the point rules read (L-11, 6c; the 2 November report's bound). A longer one is never a vertex
#: nor point-like, and no label regex runs on it.
LABEL_MAX = 64
#: What the trailing strip removes: every character ``\s`` matches (``str.isspace``), the no-break space, ``-_.:``.
LABEL_TRAILING = "".join(c for c in map(chr, range(sys.maxunicode + 1)) if c.isspace()) + "\xa0-_.:"
MGRS_HINT = re.compile(r"\d{1,2}\s*[C-HJ-NP-X]\s*[A-Z]{2}\s*[\d\s]{6,}", re.I)
#: A closed hazard polygon's last leg is comparable to its others; a traverse that runs
#: somewhere and stops has a closing leg orders of magnitude longer. Across this corpus the
#: ratio stays close to 1 for most polygons, then shows a wide empirical gap before the few
#: open traverses. 10 sits in the middle of that gap: every threshold across it flags the same
#: few records, so the choice is not sensitive. Detection only — nothing is deleted or reclassified.
CORRIDOR_CLOSING_RATIO = 10.0

AREA_RE = re.compile(r"(?:total\s*area|المساحة)\D{0,30}?([\d.,]+)", re.I)
#: Bounded repetition (L-10): the unbounded ``(?:[\s\-./]*[A-Z]{1,4})*`` split a letter run in exponentially many
#: ways when no digits followed - 3.5 s on a 42-character sentence of prose after "ha". Bounded at 24 letters and 6
#: separators in a row, it extracts what the old pattern did within those bounds; the corpus differential is the
#: acceptance test.
ID_RE = re.compile(r"\b((?:HA|HZ)(?:[\s\-./]{0,6}[A-Z]){0,24}[\s\-./]{0,6}\d{3,6})\b", re.I)


def normalize_point_label(raw: str | None) -> str | None:
    """SM→SP, T1→TP1, strip trailing punctuation — as in the inherited pilot's polygon-cleaning script. A label
    over `LABEL_MAX` keeps its text, stripped and upper-cased, and is not read further (L-11, 6c)."""
    if not raw:
        return None
    s = str(raw).strip().rstrip(LABEL_TRAILING).upper()  # str.rstrip, linear (F2: the anchored regex was quadratic)
    if len(s) > LABEL_MAX:
        return s
    if s == "SM":
        return "SP"
    m = re.match(r"^T\s*(\d+)$", s)
    if m:
        return f"TP{int(m.group(1))}"
    m = re.match(r"^TP\s*(\d+)$", s)
    if m:
        return f"TP{int(m.group(1))}"
    return s if s in ("BM", "SP") or s.startswith("TP") else s


def classify_label(raw: str | None) -> tuple[str, str | None]:
    """Route a coordinate-table label to one of three outcomes.

    ``("point", canonical)``
        A vertex the ring builder understands: BM, SP, TP<n>.
    ``("unclassified", raw)``
        Shaped like a survey point but not a recognised one — ``TPA1``, ``TP1A``, ``SP2``,
        ``End P1``. It is excluded from the ring **and** from the findings list. Turning a
        boundary vertex into a contamination record is worse than losing it: a lost vertex
        makes a polygon obviously wrong, a fabricated finding is indistinguishable from a
        real one.
    ``("finding", canonical)``
        Anything else in a coordinate table carrying an MGRS — MPC, PJ, a munition name.
    """
    norm = normalize_point_label(raw)
    if norm and len(norm) > LABEL_MAX:  # measured after the trailing strip, as the vertex rules read it (L-11, 6c)
        return "finding", norm
    if norm in ("BM", "SP") or (norm and re.fullmatch(r"TP\d+", norm)):
        return "point", norm
    if raw and len(str(raw).strip()) <= LABEL_MAX and POINT_LIKE_RE.match(str(raw).strip()):
        return "unclassified", str(raw).strip()
    return "finding", norm


#: Columns of the validation report that carry free text lifted out of the source documents
#: (or off the filesystem). Only these are escaped for spreadsheets - the numeric columns are
#: left alone so a legitimately negative residual stays a number.
CSV_TEXT_COLUMNS = ("stem", "files", "hazardId", "status", "geomSource", "areaCheckType", "flags")
# ``files`` carries partner-supplied filenames verbatim and ``flags`` carries reader exception text,
# so these columns go through `csv_safe` (landrelease.safe_text) when the report is written.


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@dataclass
class Record:
    """One completion report, assembled from up to three source files."""

    stem: str
    hazardId: str | None = None
    place: str | None = None
    governorate: str | None = None
    district: str | None = None
    date: str | None = None
    points: dict = field(default_factory=dict)  # label -> (E, N) in UTM
    zone: int | None = None
    band: str | None = None
    findings: list = field(default_factory=list)  # {type, quantity, lonlat}
    areaReported: float | None = None
    areaCheckType: str = "none"  # derived | independent | none
    geomSource: str | None = None
    checkboxes: dict = field(default_factory=dict)
    sourceDocs: dict = field(default_factory=dict)
    unclassified: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    notes: str | None = None


# ── readers ────────────────────────────────────────────────────────────────


def read_xlsx(path: Path, rec: Record) -> None:
    """Geometry sidecar. Scans every cell for MGRS and labels it from its left
    neighbour, so it does not depend on the block sitting in columns D/E."""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True)
    for ws in wb:
        rows = list(ws.iter_rows(values_only=False))
        for row in rows:
            cells = [c for c in row]
            for i, cell in enumerate(cells):
                val = cell.value
                if val is None:
                    continue
                text = str(val).strip()

                if rec.areaReported is None:
                    m = AREA_RE.search(text)
                    if m:
                        try:
                            rec.areaReported = float(m.group(1).replace(",", ""))
                            rec.areaCheckType = "independent"
                        except ValueError:
                            pass
                if rec.hazardId is None:
                    m = ID_RE.search(text)
                    if m:
                        rec.hazardId = re.sub(r"[\s\-]+", "-", m.group(1).upper())

                if not MGRS_HINT.match(text.replace(" ", "")[:20]) and " " not in text:
                    pass
                try:
                    zone, band, e, n = parse_mgrs(text)
                except MgrsError:
                    continue

                raw_label = None
                for j in range(i - 1, max(-1, i - 4), -1):
                    if cells[j].value is not None and str(cells[j].value).strip():
                        raw_label = str(cells[j].value).strip()
                        break

                rec.zone, rec.band = zone, band
                kind, canonical = classify_label(raw_label)
                if kind == "point":
                    if canonical in rec.points:
                        rec.flags.append(f"duplicate_point_label:{canonical}")
                    rec.points[canonical] = (e, n)
                elif kind == "unclassified":
                    rec.flags.append(f"unclassified_label:{canonical}")
                    rec.unclassified.append({"label": canonical, "mgrs": text, "source": "xlsx"})
                else:
                    lon, lat = mgrs_to_lonlat(text)
                    rec.findings.append(
                        {
                            "type": normalize_arabic(canonical) or canonical,
                            "quantity": None,
                            "lonlat": [lon, lat],
                            "source": "xlsx",
                        }
                    )
    if rec.points:
        rec.geomSource = "xlsx"
    rec.sourceDocs["xlsx"] = sha256(path)


def read_docx(path: Path, rec: Record) -> None:
    """FSD completion form. Table roles are detected by content, not index, so
    the reader survives template drift."""
    import docx

    d = docx.Document(str(path))
    doc_points: dict = {}

    for tbl in d.tables:
        grid = [[normalize_arabic(c.text) for c in r.cells] for r in tbl.rows]
        if not grid:
            continue
        flat = [c for row in grid for c in row if c]
        mgrs_cells = []
        for row in grid:
            for c in row:
                if c:
                    try:
                        parse_mgrs(c)
                        mgrs_cells.append(True)
                    except MgrsError:
                        pass

        # coordinate table: majority of populated cells parse as MGRS
        if flat and len(mgrs_cells) >= max(2, len(flat) // 3):
            for row in grid:
                coord = label = None
                for c in row:
                    if not c:
                        continue
                    try:
                        parse_mgrs(c)
                        coord = c
                    except MgrsError:
                        label = normalize_point_label(c)
                if coord and label:
                    if label in doc_points:
                        rec.flags.append(f"duplicate_point_label_docx:{label}")
                    doc_points[label] = coord
            continue

        # key/value metadata table: exactly two columns
        if len(grid[0]) == 2:
            for a, b in ((r[0], r[1]) for r in grid if len(r) == 2):
                key, val = (b, a) if b and _looks_like_label(b) else (a, b)
                if not key or not val:
                    continue
                _assign_metadata(rec, key, val)
            continue

        # findings table: header row mentions a count column
        header = " ".join(c for c in grid[0] if c)
        if re.search(r"العدد|quantity|qty", header, re.I):
            hdr = grid[0]
            qty_col = next((i for i, c in enumerate(hdr) if c and re.search(r"العدد|quantity|qty", c, re.I)), None)
            type_col = next(
                (i for i, c in enumerate(hdr) if c and re.search(r"نوع|type", c, re.I) and i != qty_col), None
            )
            if qty_col is None:
                rec.flags.append("findings_table_no_quantity_column")
                continue
            for row in grid[1:]:
                if qty_col >= len(row):
                    continue
                raw_q = row[qty_col]
                qty = int(raw_q) if raw_q and re.fullmatch(r"\d{1,4}", raw_q) else None
                typ = row[type_col] if type_col is not None and type_col < len(row) else None
                if not typ:
                    typ = next((c for i, c in enumerate(row) if c and i not in (qty_col, 0)), None)
                if typ and (qty or typ):
                    rec.findings.append({"type": typ, "quantity": qty, "lonlat": None, "source": "docx"})

    paras = [normalize_arabic(p.text) for p in d.paragraphs]
    rec.notes = " ".join(p for p in paras if p) or None

    if doc_points:
        distinct = len(set(doc_points.values()))
        if distinct == 1 and len(doc_points) > 1:
            # Observed in one completion form: the BM value was
            # pasted into all five rows. Correct characters, wrong content — a
            # source error no OCR accuracy could catch.
            rec.flags.append("docx_coordinates_all_identical")
        elif not rec.points:
            for lab, txt in doc_points.items():
                try:
                    z, b, e, n = parse_mgrs(txt)
                    rec.zone, rec.band = z, b
                    rec.points[lab] = (e, n)
                except MgrsError:
                    rec.flags.append(f"unparseable_mgrs_docx:{lab}")
            if rec.points:
                rec.geomSource = "docx"
        else:
            for lab, txt in doc_points.items():
                try:
                    if lab in rec.points and parse_mgrs(txt)[2:] != rec.points[lab]:
                        rec.flags.append(f"coordinate_conflict:{lab}")
                except MgrsError:
                    pass
    rec.sourceDocs["docx"] = sha256(path)


_LABEL_HINTS = ("الاسم", "المحافظة", "القضاء", "القرية", "الناحية", "تاريخ", "رقم", "المساحة", "عدد")


def _looks_like_label(text: str) -> bool:
    return any(h in text for h in _LABEL_HINTS)


def _assign_metadata(rec: Record, key: str, val: str) -> None:
    k = key or ""
    if "المحافظة" in k and not rec.governorate:
        rec.governorate = val
    elif ("القضاء" in k or "الناحية" in k) and not rec.district:
        rec.district = val
    elif "القرية" in k and not rec.place:
        rec.place = val
    elif "تاريخ" in k and not rec.date:
        rec.date = _normalize_date(val, rec)
    elif "رقم" in k and not rec.hazardId:
        m = ID_RE.search(val)
        if m:
            rec.hazardId = re.sub(r"[\s\-]+", "-", m.group(1).upper())
    elif "المساحة" in k and rec.areaReported is None:
        m = re.search(r"([\d.,]+)", val)
        if m:
            try:
                rec.areaReported = float(m.group(1).replace(",", ""))
                rec.areaCheckType = "derived"
            except ValueError:
                pass


def _normalize_date(raw: str, rec: Record) -> str | None:
    """DD/MM/YYYY, MM/YYYY and the malformed '10/042025' seen in the B4 form."""
    s = re.sub(r"[\s\xa0]+", "", str(raw))
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m:
        return f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.match(r"^(\d{1,2})/(\d{4})$", s)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    m = re.match(r"^(\d{1,2})/(\d{2})(\d{4})$", s) or re.match(
        r"^(\d{2})(\d{2})(\d{4})$", s
    )  # '10/042025' → 10 04 2025
    if m:
        rec.flags.append(f"malformed_date_repaired:{raw}")
        return f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    rec.flags.append(f"unparsed_date:{raw}")
    return None


def read_pdf(path: Path, rec: Record) -> None:
    """DMA IMSMA form. Text layer + checkbox state from image XObjects."""
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        rec.checkboxes = _extract_checkboxes(pdf)
        for page in pdf.pages:
            for tbl in page.extract_tables():
                _read_pdf_coordinate_table(tbl, rec)
                # IDs are read from table cells, never from page text: pdfminer
                # returns page text in visual order, which mangles Latin runs
                # inside RTL paragraphs ('HZ-CI-0001' → '-0001CI-HZ'). Cell
                # extraction preserves them intact.
                if rec.hazardId is None:
                    for row in tbl:
                        for cell in row or []:
                            if not cell:
                                continue
                            m = ID_RE.search(cell)
                            if m:
                                rec.hazardId = re.sub(r"[\s\-./]+", "-", m.group(1).upper())
                                break
                        if rec.hazardId:
                            break
            if rec.areaReported is None:
                _read_imsma_area(page, rec)
            _read_pdf_metadata(page, rec)
        _label_checkboxes(pdf, rec)
    if rec.points and not rec.geomSource:
        rec.geomSource = "pdf"
    rec.sourceDocs["pdf"] = sha256(path)


def _read_pdf_coordinate_table(tbl: list, rec: Record) -> None:
    """Section 6.5 of the IMSMA form.

    The MGRS in a row belongs to the FROM point ('من النقطة'), not the TO point.
    This is not a guess: taking the from-column for one sample record reproduces field
    4.1 exactly (3671.0 m²), taking the to-column yields 2555 m². The column is
    located from the header rather than by position, so a reordered template
    still parses.
    """
    if not tbl or not tbl[0]:
        return
    header = [fix_bidi((c or "").replace("\n", " ")) for c in tbl[0]]
    want = normalize_arabic("من النقطة")
    from_col = next((i for i, h in enumerate(header) if h and want in (normalize_arabic(h) or "")), None)
    mgrs_col = next((i for i, h in enumerate(header) if h and re.search(r"MGRS", h, re.I)), None)
    if from_col is None or mgrs_col is None:
        return

    for row in tbl[1:]:
        if mgrs_col >= len(row) or from_col >= len(row):
            continue
        coord, raw_label = row[mgrs_col], row[from_col]
        if not coord or not raw_label:
            continue
        label = normalize_point_label(fix_bidi(raw_label.replace("\n", " ")))
        # 'نقطة الدلالة (BM)' and 'نقطه البداية / Start point' spell out BM and SP
        if label and "BM" in label:
            label = "BM"
        elif label and re.search(r"START|البداية", label, re.I):
            label = "SP"
        elif label and len(label) > LABEL_MAX:
            continue  # neither a vertex nor point-like (L-11, 6c)
        elif label and POINT_LIKE_RE.match(label) and not POINT_RE.match(label):
            # Shaped like a point but not one we can place: record it rather than dropping
            # it silently, which is what happened before.
            rec.flags.append(f"unclassified_label:{label}")
            rec.unclassified.append({"label": label, "mgrs": coord, "source": "pdf"})
            continue
        elif not (label and POINT_RE.match(label)):
            continue
        try:
            z, b, e, n = parse_mgrs(coord)
        except MgrsError:
            rec.flags.append(f"unparseable_mgrs_pdf:{coord!r}")
            continue
        rec.zone, rec.band = z, b
        if label in rec.points and rec.points[label] != (e, n):
            rec.flags.append(f"coordinate_conflict_pdf:{label}")
        rec.points.setdefault(label, (e, n))


def _read_pdf_metadata(page, rec: Record) -> None:
    """Pair label cells with their value cell in the section-1 key/value grid."""
    for tbl in page.extract_tables():
        for row in tbl:
            cells = [fix_bidi((c or "").replace("\n", " ")).strip() for c in row]
            cells = [normalize_arabic(c) for c in cells]
            for i, c in enumerate(cells):
                if not c or not _looks_like_label(c):
                    continue
                j = i - 1
                if j >= 0 and cells[j] and not _looks_like_label(cells[j]):
                    _assign_metadata(rec, c, cells[j])


def _label_checkboxes(pdf, rec: Record) -> None:
    """Attach the nearest option text to each marker for readability.

    HEURISTIC — the selected/unselected state above is exact, this label is not.
    Word puts the marker left of its text in some option groups and right of it
    in others, so proximity gets most but not all of them right (7 of 8 on
    one sample record; field 4.6 picks up the neighbouring option). For production use
    a per-template map keyed by (page, x, y); see templates/imsma_v22.json.
    """
    for key, cb in rec.checkboxes.items():
        page = pdf.pages[cb["page"] - 1]
        near = [
            w
            for w in page.extract_words()
            if abs((w["top"] + w["bottom"]) / 2 - (cb["y"] + 5)) < 8 and cb["x"] - 55 < w["x1"] <= cb["x"]
        ]
        if near:
            near.sort(key=lambda w: -w["x1"])
            cb["labelGuess"] = normalize_arabic(
                fix_bidi(" ".join(w["text"] for w in sorted(near[:3], key=lambda w: -w["x0"])))
            )


def _read_imsma_area(page, rec: Record) -> None:
    """Field 4.1 sits in a free-standing box, not in a ruled table, so it is
    located geometrically: find the 'total cleared area' label, then take the
    nearest numeric word to its left on the same line."""
    words = page.extract_words()
    label = None
    for w in words:
        t = normalize_arabic(fix_bidi(w["text"])) or ""
        if "المساحه" in t or "المساحة" in t:
            line = " ".join(normalize_arabic(fix_bidi(x["text"])) or "" for x in words if abs(x["top"] - w["top"]) < 6)
            if "الكليه" in line or "الكلية" in line:
                label = w
                break
    if label is None:
        return
    cands = [
        w
        for w in words
        if re.fullmatch(r"[\d.,]{1,9}", w["text"]) and w["x0"] < label["x0"] and abs(w["top"] - label["top"]) < 15
    ]
    if not cands:
        return
    best = max(cands, key=lambda w: w["x0"])  # nearest to the label
    try:
        val = float(best["text"].replace(",", ""))
    except ValueError:
        return
    if val < 1 or re.fullmatch(r"\d\.\d+", best["text"]):  # a section number
        return
    rec.areaReported = val
    # The form's own area is computed from the same coordinates, so this is a
    # parse check, not an independent measurement — unlike the Google Earth
    # figure in the FSD sidecar sheets.
    rec.areaCheckType = "derived"


def _extract_checkboxes(pdf) -> dict:
    """Checkbox/radio state from the small image XObjects Word emits.

    Object numbers are per-file, so they cannot be hard-coded. The state is read
    from the glyph itself: a ticked box and a filled radio are dark in the
    centre, an empty one is light. On one sample record the separation is wide —
    −98 and −119 for set, +39 to +129 for unset — so the sign is the decision.
    """
    cache: dict = {}
    out: dict = {}
    for pno, page in enumerate(pdf.pages, 1):
        for im in page.images:
            if (im["x1"] - im["x0"]) >= 20 or im.get("stream") is None:
                continue
            st = im["stream"]
            objid = st.objid
            if objid not in cache:
                cache[objid] = _center_minus_ring(st)
            delta = cache[objid]
            if delta is None:
                continue
            out[f"p{pno}_x{round(im['x0'])}_y{round(im['top'])}"] = {
                "selected": delta < 0,
                "delta": round(delta, 1),
                "page": pno,
                "x": round(im["x0"], 1),
                "y": round(im["top"], 1),
            }
    return out


def _center_minus_ring(stream) -> float | None:
    try:
        raw = stream.get_data()
        w, h = int(stream.get("Width")), int(stream.get("Height"))
    except Exception:
        return None
    comps = len(raw) // (w * h) if w * h else 0
    if comps not in (1, 3, 4) or len(raw) < w * h * comps:
        return None

    def lum(x, y):
        i = (y * w + x) * comps
        return sum(raw[i : i + 3]) / 3 if comps >= 3 else raw[i]

    cy, cx = h // 2, w // 2
    centre = [lum(x, y) for y in range(max(0, cy - 1), min(h, cy + 2)) for x in range(max(0, cx - 1), min(w, cx + 2))]
    ring = [lum(x, y) for y in range(h) for x in range(w) if not (cy - 2 <= y <= cy + 2 and cx - 2 <= x <= cx + 2)]
    if not centre or not ring:
        return None
    return sum(centre) / len(centre) - sum(ring) / len(ring)


# ── validation ─────────────────────────────────────────────────────────────


def _polygonal_parts(geom):
    """Polygon/MultiPolygon content of a repair result, discarding any lineal debris.

    ``make_valid`` on a self-intersecting ring can return a GeometryCollection that mixes
    polygons with the zero-width slivers where the ring touched itself. Only the areal parts
    are hazard area.
    """
    from shapely.geometry import MultiPolygon, Polygon

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not parts:
        return None
    return (
        parts[0]
        if len(parts) == 1
        else MultiPolygon([q for part in parts for q in (part.geoms if isinstance(part, MultiPolygon) else [part])])
    )


def _closing_leg_ratio(ring_utm: list) -> float | None:
    """Closing leg length divided by the median of the other legs, in metres.

    ``None`` when the ring is too small for the median to mean anything (fewer than three
    non-closing legs).
    """
    import math
    import statistics

    if len(ring_utm) < 4:
        return None
    legs = [math.dist(ring_utm[i], ring_utm[i + 1]) for i in range(len(ring_utm) - 1)]
    closing = math.dist(ring_utm[-1], ring_utm[0])
    median = statistics.median(legs)
    if median <= 0:
        return None
    return closing / median


def _repair_ring(ring_ll: list, ring_utm: list, rec: Record):
    """Detect and repair a self-intersecting ring.

    Returns ``(geometry_mapping, area_before_m2, area_after_m2)``; the two areas are ``None``
    when no repair was needed.

    Validity is judged, and area measured, on the **UTM** ring: a shoelace or shapely area in
    degrees is not a magnitude anyone can act on. The repair is then applied to the lon/lat
    ring, which is what gets written. ``make_valid`` is used rather than ``buffer(0)``:
    ``buffer(0)`` resolves a self-intersection by dropping whichever lobe the ring's
    orientation places outside the polygon, which on this corpus silently discards a large
    part of some records' area.
    """
    from shapely.geometry import Polygon, mapping
    from shapely.validation import make_valid

    closed_ll = ring_ll + [ring_ll[0]]
    if len(ring_utm) < 3:
        return {"type": "Polygon", "coordinates": [closed_ll]}, None, None

    metric = Polygon(ring_utm)
    if metric.is_valid:
        return {"type": "Polygon", "coordinates": [closed_ll]}, None, None

    rec.flags.append("self_intersecting")
    area_before = metric.area
    repaired_metric = _polygonal_parts(make_valid(metric))
    area_after = repaired_metric.area if repaired_metric is not None else None

    repaired_ll = _polygonal_parts(make_valid(Polygon(closed_ll)))
    if repaired_ll is None or repaired_ll.is_empty:
        # Nothing areal survived; keep the original ring so the record is not silently
        # emptied, and let the flag carry the problem forward.
        rec.flags.append("self_intersecting_unrepairable")
        return {"type": "Polygon", "coordinates": [closed_ll]}, area_before, area_after
    return mapping(repaired_ll), area_before, area_after


def build_and_validate(rec: Record) -> dict | None:
    """Assemble the ring and run every gate. Returns a GeoJSON Feature."""
    labels = sorted((l for l in rec.points if l.startswith("TP")), key=lambda s: int(re.sub(r"\D", "", s) or 0))
    ring_labels = (["SP"] if "SP" in rec.points else []) + labels
    ring_utm = [rec.points[l] for l in ring_labels]

    if len(ring_utm) < 3:
        rec.flags.append(f"insufficient_vertices:{len(ring_utm)}")
    if len(set(ring_utm)) < 3:
        rec.flags.append(f"degenerate_ring:{len(set(ring_utm))}_distinct")

    area = shoelace_area(ring_utm) if len(set(ring_utm)) >= 3 else 0.0
    peri = perimeter(ring_utm)
    eps = area_tolerance(area, ring_utm) if area else None
    residual = None

    if rec.areaReported and area:
        residual = abs(area - rec.areaReported)
        if residual > eps:
            rec.flags.append(f"area_mismatch:computed={area:.0f},reported={rec.areaReported:.0f},eps={eps:.0f}")

    ring_ll = []
    for e, n in ring_utm:
        from chm_geo import utm_to_wgs84

        lat, lon = utm_to_wgs84(rec.zone or 38, e, n, northern=(rec.band or "S") >= "N")
        if not in_region(lon, lat):
            rec.flags.append(f"outside_region_bbox:{lon:.4f},{lat:.4f}")
        ring_ll.append([round(lon, 7), round(lat, 7)])

    bm_lon = bm_lat = None
    if "BM" in rec.points:
        from chm_geo import utm_to_wgs84

        e, n = rec.points["BM"]
        bm_lat, bm_lon = utm_to_wgs84(rec.zone or 38, e, n, northern=(rec.band or "S") >= "N")
        bm_lon, bm_lat = round(bm_lon, 7), round(bm_lat, 7)
        if ring_utm:
            import math

            d = min(math.dist(rec.points["BM"], p) for p in ring_utm)
            if d > 250:
                rec.flags.append(f"bm_far_from_ring:{d:.0f}m")

    # Finding counts across sources
    qty_docx = sum(f["quantity"] or 0 for f in rec.findings if f["source"] == "docx")
    n_xlsx = sum(1 for f in rec.findings if f["source"] == "xlsx")
    if qty_docx and n_xlsx and qty_docx != n_xlsx:
        rec.flags.append(f"finding_count_conflict:docx={qty_docx},xlsx={n_xlsx}")

    geometry = area_before = area_after = None
    if ring_ll:
        geometry, area_before, area_after = _repair_ring(ring_ll, ring_utm, rec)

    # A road corridor is a LineString with a buffer width, not a polygon; forcing one into a
    # ring leaves a closing leg that dwarfs every other. Detection only - the record keeps its
    # geometry and its class is left to a human. There is precedent: a colleague removed
    # one such record by hand with the comment "road outline, not a hazard polygon".
    closing_ratio = _closing_leg_ratio(ring_utm)
    if closing_ratio is not None and closing_ratio >= CORRIDOR_CLOSING_RATIO:
        rec.flags.append(f"likely_corridor:closing_leg={closing_ratio:.1f}x_median")

    # `self_intersecting` is deliberately absent from HARD: the geometry is recoverable, so
    # quarantining these records would discard usable hazard areas. They are flagged and
    # repaired, not dropped.
    HARD = (
        "degenerate_ring",
        "insufficient_vertices",
        "outside_region_bbox",
        "docx_coordinates_all_identical",
        "area_mismatch",
        "reader_error",
    )
    is_hard = any(flag.startswith(h) for flag in rec.flags for h in HARD)
    status = "fail" if is_hard else ("warn" if rec.flags else "pass")

    props = {
        "hazardId": rec.hazardId,
        "place": rec.place,
        "governorate": rec.governorate,
        "district": rec.district,
        "date": rec.date,
        "organisation": "FSD",
        "reportType": "Completion",
        "areaReported": rec.areaReported,
        "areaComputed": round(area, 1) if area else None,
        "areaResidual": round(residual, 1) if residual is not None else None,
        "areaCheckEps": round(eps, 1) if eps else None,
        "areaCheckType": rec.areaCheckType,
        # Set only on a repaired record. `areaComputed` above is the signed shoelace sum of
        # the original ring, which for a self-intersecting ring is not an area anyone should
        # use; `areaAfterRepair` is the trustworthy figure for those records.
        "closingLegRatio": round(closing_ratio, 2) if closing_ratio is not None else None,
        "areaBeforeRepair": round(area_before, 1) if area_before is not None else None,
        "areaAfterRepair": round(area_after, 1) if area_after is not None else None,
        "perimeter": round(peri, 1) if peri else None,
        "vertexCount": len(ring_ll),
        "bmLon": bm_lon,
        "bmLat": bm_lat,
        "itemsFoundTotal": qty_docx or n_xlsx or 0,
        "findings": rec.findings or None,
        # Labels that are neither a placeable vertex nor a plausible finding. Carried raw so
        # the pattern can be examined; deliberately in neither the ring nor the findings.
        "unclassifiedLabels": rec.unclassified or None,
        "checkboxSelected": {k: v for k, v in rec.checkboxes.items() if v["selected"]} or None,
        "geomSource": rec.geomSource,
        "sourceDocs": rec.sourceDocs,
        "sourceStem": rec.stem,
        "validationStatus": status,
        "validationFlags": rec.flags or None,
        "notes": rec.notes,
    }
    return {"type": "Feature", "geometry": geometry, "properties": props}


# ── driver ─────────────────────────────────────────────────────────────────


def _build_or_quarantine(rec: Record) -> dict:
    """:func:`build_and_validate`, with a failure turned into a quarantined record instead of an aborted batch.

    The readers are already isolated per file; the assembly was not, so one record - a docx vertex label of more
    than 4 300 digits, which ``int()`` refuses - stopped every output from being written. The record is flagged
    ``build_error`` and quarantined with the fields the report needs; nothing else of it is assembled.
    """
    try:
        return build_and_validate(rec)
    except Exception as exc:  # noqa: BLE001 - any failure of one record is that record's, not the batch's
        rec.flags.append(f"build_error:{type(exc).__name__}:{exc}")
    props = {
        "hazardId": rec.hazardId,
        "areaReported": rec.areaReported,
        "areaComputed": None,
        "areaCheckType": rec.areaCheckType,
        "vertexCount": 0,
        "itemsFoundTotal": 0,
        "geomSource": rec.geomSource,
        "sourceDocs": rec.sourceDocs,
        "sourceStem": rec.stem,
        "validationStatus": "fail",
        "validationFlags": rec.flags,
    }
    return {"type": "Feature", "geometry": None, "properties": props}


READERS = {".xlsx": read_xlsx, ".docx": read_docx, ".pdf": read_pdf}
STEM_CLEAN = re.compile(r"[_\-\s]+")


def group_files(input_dir: Path) -> dict:
    """Group docx/xlsx/pdf belonging to the same report by normalised stem."""
    groups: dict = {}
    for p in sorted(input_dir.rglob("*")):
        if p.suffix.lower() not in READERS:
            continue
        key = STEM_CLEAN.sub("", p.stem).lower()
        groups.setdefault(key, []).append(p)
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quarantine", type=Path, default=DEFAULT_QUAR)
    ap.add_argument("--report", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any record fails a gate.")
    args = ap.parse_args()

    if not args.input_dir.is_dir():
        print(f"ERROR: not a directory: {args.input_dir}", file=sys.stderr)
        return 1

    groups = group_files(args.input_dir)
    print(f"{len(groups)} report group(s) in {args.input_dir}")

    passed, quarantined, rows = [], [], []
    for key, paths in groups.items():
        rec = Record(stem=key)
        # xlsx first: it is the authoritative geometry source
        for p in sorted(paths, key=lambda x: {".xlsx": 0, ".pdf": 1, ".docx": 2}[x.suffix.lower()]):
            try:
                READERS[p.suffix.lower()](p, rec)
            except Exception as e:
                rec.flags.append(f"reader_error:{p.suffix}:{type(e).__name__}:{e}")
        feat = _build_or_quarantine(rec)
        st = feat["properties"]["validationStatus"]
        (passed if st != "fail" else quarantined).append(feat)
        rows.append(
            {
                "stem": key,
                "files": " ".join(p.name for p in paths),
                "hazardId": feat["properties"]["hazardId"],
                "status": st,
                "geomSource": feat["properties"]["geomSource"],
                "vertices": feat["properties"]["vertexCount"],
                "areaComputed": feat["properties"]["areaComputed"],
                "areaReported": feat["properties"]["areaReported"],
                "areaCheckType": feat["properties"]["areaCheckType"],
                "itemsFound": feat["properties"]["itemsFoundTotal"],
                "flags": "; ".join(feat["properties"]["validationFlags"] or []),
            }
        )
        line = (
            f"  [{st.upper():5}] {key}  {feat['properties']['hazardId'] or '(no id)'}"
            f"  {', '.join(feat['properties']['validationFlags'] or ['—'])}"
        )
        print(terminal_safe(line))  # file stems, ids and flags come from the documents (L-11)

    for i, f in enumerate(passed, 1):
        f["properties"]["completionId"] = f"FSD-C-{i:04d}"
    for i, f in enumerate(quarantined, 1):
        f["properties"]["completionId"] = f"FSD-CQ-{i:04d}"

    for path, feats in ((args.out, passed), (args.quarantine, quarantined)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"type": "FeatureCollection", "features": feats}, fh, ensure_ascii=False, indent=2)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["stem"])
        w.writeheader()
        w.writerows({k: (csv_safe(v) if k in CSV_TEXT_COLUMNS else v) for k, v in row.items()} for row in rows)

    print(f"\nPassed      : {len(passed)}  → {args.out}")
    print(f"Quarantined : {len(quarantined)}  → {args.quarantine}")
    print(f"Report      : {args.report}")
    return 1 if (args.strict and quarantined) else 0


if __name__ == "__main__":
    sys.exit(main())
