# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map drawn: QGIS styles, the legend page and the mock-up map, every word from the label table.

* :func:`raster_qml` - the paletted style of ``priority_<model>.tif``, the packaged ``styles/class.qml`` with its
  palette replaced by the table's four classes; 0 (no map data) is nodata and shows nothing;
* :func:`classes_qml`, :func:`no_map_data_qml` - the vector styles of the GeoPackage's two layers: a categorised
  fill on ``class``, and a grey 45° hatch (0.3 mm lines, 2.5 mm apart) with a dashed outline, because a paletted
  raster cannot hatch; the class style is also written beside the GeoJSON under its base name
  (:func:`geojson_style_name`, owner 2026-12-09), so QGIS loads it with the layer;
* :func:`boundary_qml` - the map area's boundary as a dashed dark grey outline; :func:`overlay_qml` - an overlay of
  the field map's options (:mod:`landrelease.field_overlays`), a grey fill or sparse dots;
* :func:`legend_figure` / :func:`draw_legend` - one A4 page: title, the area's name and the hazard records' cut-off
  (:func:`face_lines`), the four classes and no map data with swatch, label and sentence, the fixed lines (the
  "does not mean safe" line in bold), then the small print (run_id, date, model, rule). With ``synthetic`` the
  mock-up mark is drawn too;
* :func:`sidecar_lines` - the technical small print kept off the face (owner, 2026-12-04): label policy, hazard
  filter, the cut-off as given, the area, the GeoJSON's name (:func:`geojson_line`); ``field-map`` writes it beside
  the pages, and :func:`pdf_metadata` puts label policy and hazard filter into each PDF's metadata, so they still
  travel with every artefact.

The map page itself is :mod:`landrelease.field_face`.

matplotlib is the ``analysis`` extra and imported only when a figure is drawn.
"""

from __future__ import annotations

import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from landrelease.field_config import Sources
from landrelease.field_map import FieldTexts
from landrelease.field_text import MAX_AREA_WORDS, Label
from landrelease.heatmap import style_template

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

DOCTYPE = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
QGIS_VERSION = "3.34.0"
HATCH = {"angle": "45", "distance": "2.5", "width": "0.3"}
BOUNDARY_GREY = "#4d4d4d"
A4 = (8.27, 11.69)
WRAP = 78
#: The face's area line without a name: a blank to write it in by hand.
BLANK = "_" * 24
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
#: The fixed lines drawn in bold (owner, 2026-12-04): whichever "does not mean safe" line is shown.
BOLD_LINES = ("legend.not_safe", "legend.not_safe_none")
#: The dots of the overlay of ground distant from every recorded hazard (a matplotlib hatch: sparse small dots),
#: and its QGIS fill style, a sparse dot pattern (owner, 2026-12-11).
DOTS = ".."
QGIS_DOTS = "dense6"
#: The dots' outline (pt): none, which draws the dots at half the diameter the hatch's default outline of 1.0 gave,
#: at the same spacing, so where most of a sheet carries them the classes and the names are still what one sees
#: first (owner, 2026-12-11).
DOTS_LINEWIDTH = 0.0
#: The legend's fixed lines (pt), each wrapped to a measured width in its own weight, not a count of characters:
#: :data:`LINE_WIDTH_PT`, about the width the lines reached at :data:`WRAP` characters (owner, 2026-12-11; every
#: fixed line, 2026-12-12). A last row never holds a single word while the row above can spare one and keep
#: :data:`LEAST_WORDS_ABOVE` (owner, 2026-12-12).
LINE_SIZE = 9
LINE_WIDTH_PT = 388.0
LEAST_WORDS_ABOVE = 3
#: The legend's small print (pt), drawn up from the foot; every other text of the legend is larger.
SMALL_SIZE = 7
#: Where the legend goes: the A4 legend page's axes, and the A3 sheet's (``field_face.map_figure``).
LEGEND_AXES = {"A4": (A4, (0.08, 0.05, 0.84, 0.9)), "A3": ((16.54, 11.69), (0.63, 0.06, 0.35, 0.88))}


@dataclass(frozen=True)
class Place:
    """What the face says about the ground: the hazard records' cut-off and, optionally, the area's name.

    No run records the cut-off (the hazard layer carries a date per record, not the date of the export), so
    ``field-map`` takes it as ``--records-up-to``; a date after today is refused. ``area_name`` is
    ``--area-name``: one line of at most :data:`MAX_AREA_WORDS` words; ``None`` leaves a blank on the face.
    ``boundary_source`` is ``--boundary-source``: one line naming where the boundary comes from and what its
    licence requires; the notes file carries it, the face does not. ``hazard_source`` is ``--hazard-source``: one
    neutral line on the hazard data, at the foot of the face and in the notes (owner, 2026-12-07); off by default.
    """

    records_up_to: date
    area_name: str | None = None
    boundary_source: str | None = None
    hazard_source: str | None = None

    def __post_init__(self) -> None:
        today = datetime.now(UTC).date()
        if self.records_up_to > today:
            raise ValueError(f"--records-up-to {self.records_up_to.isoformat()} lies after today ({today.isoformat()})")
        for option, value in (("--boundary-source", self.boundary_source), ("--hazard-source", self.hazard_source)):
            if value is not None and (not value.strip() or "\n" in value):
                raise ValueError(f"{option} must be one non-empty line, got {value!r}")
        if self.area_name is None:
            return
        words = self.area_name.split()
        if not words or "\n" in self.area_name or len(words) > MAX_AREA_WORDS:
            raise ValueError(f"--area-name must be one line of 1-{MAX_AREA_WORDS} words, got {self.area_name!r}")


@dataclass(frozen=True)
class Footer:
    """What the small print carries besides the rule: the run, the date, the model, what travels with it, the place."""

    run_id: str
    date: str
    model: str
    label_policy: str
    hazard_filter: str
    place: Place
    #: The base data's sources (``field.sources``): a line at the foot of the face, a block in the notes.
    sources: Sources = field(default_factory=Sources)


def _rows(table: list[Label]) -> dict[str, Label]:
    return {row.key: row for row in table}


def _rgba(colour: str, alpha: int = 255) -> str:
    return ",".join(str(int(colour[i : i + 2], 16)) for i in (1, 3, 5)) + f",{alpha}"


def _xml(root: ET.Element) -> str:
    ET.indent(root)
    return DOCTYPE + ET.tostring(root, encoding="unicode") + "\n"


# --------------------------------------------------------------------------- styles


def raster_qml(table: list[Label]) -> str:
    """The packaged class style with the table's four classes as its palette."""
    root = ET.fromstring(style_template("class"))
    palette = root.find(".//colorPalette")
    for entry in list(palette):
        palette.remove(entry)
    rows = _rows(table)
    for n in (1, 2, 3, 4):
        row = rows[f"class.{n}.label"]
        alpha = str(round(float(row.opacity) * 255))
        ET.SubElement(palette, "paletteEntry", value=str(n), color=row.colour, alpha=alpha, label=row.text)
    return _xml(root)


def _option(parent: ET.Element, name: str, value: str) -> None:
    ET.SubElement(parent, "Option", name=name, value=value, type="QString")


def _symbol(symbols: ET.Element, name: str, kind: str, alpha: str) -> ET.Element:
    return ET.SubElement(symbols, "symbol", type=kind, name=name, alpha=alpha, clip_to_extent="1", force_rhr="0")


def _simple_fill(symbol: ET.Element, colour: str, style: str, outline_style: str, outline: str) -> None:
    layer = ET.SubElement(symbol, "layer", {"class": "SimpleFill", "enabled": "1", "locked": "0", "pass": "0"})
    options = ET.SubElement(layer, "Option", type="Map")
    for name, value in (
        ("color", colour),
        ("style", style),
        ("outline_color", outline),
        ("outline_style", outline_style),
        ("outline_width", "0.26"),
        ("outline_width_unit", "MM"),
    ):
        _option(options, name, value)


def _categorised(categories: list[tuple[str, str]]) -> tuple[ET.Element, ET.Element]:
    """A vector style categorised on ``class``: the root, and the ``symbols`` element to fill."""
    root = ET.Element("qgis", version=QGIS_VERSION, styleCategories="Symbology")
    renderer = ET.SubElement(root, "renderer-v2", type="categorizedSymbol", attr="class", symbollevels="0")
    cats = ET.SubElement(renderer, "categories")
    for i, (value, label) in enumerate(categories):
        ET.SubElement(cats, "category", value=value, symbol=str(i), label=label, render="true")
    return root, ET.SubElement(renderer, "symbols")


def classes_qml(table: list[Label]) -> str:
    """The class polygons: a solid fill per class in the table's colour and opacity, no outline."""
    rows = _rows(table)
    labels = [rows[f"class.{n}.label"] for n in (1, 2, 3, 4)]
    root, symbols = _categorised([(str(n), row.text) for n, row in enumerate(labels, start=1)])
    for i, row in enumerate(labels):
        symbol = _symbol(symbols, str(i), "fill", row.opacity)
        _simple_fill(symbol, _rgba(row.colour), "solid", "no", _rgba(row.colour))
    return _xml(root)


def no_map_data_qml(table: list[Label]) -> str:
    """Ground inside the map area with no map data: a 45° hatch and a dashed outline, in the table's grey."""
    row = _rows(table)["no_map_data.label"]
    root, symbols = _categorised([("0", row.text)])
    symbol = _symbol(symbols, "0", "fill", row.opacity)
    hatch = ET.SubElement(symbol, "layer", {"class": "LinePatternFill", "enabled": "1", "locked": "0", "pass": "0"})
    options = ET.SubElement(hatch, "Option", type="Map")
    for name, value in (
        ("lineangle", HATCH["angle"]),
        ("distance", HATCH["distance"]),
        ("distance_unit", "MM"),
        ("line_width", HATCH["width"]),
        ("line_width_unit", "MM"),
        ("color", _rgba(row.colour)),
    ):
        _option(options, name, value)
    line = ET.SubElement(hatch, "symbol", type="line", name="@0@0", alpha="1", clip_to_extent="1", force_rhr="0")
    line_layer = ET.SubElement(line, "layer", {"class": "SimpleLine", "enabled": "1", "locked": "0", "pass": "0"})
    line_options = ET.SubElement(line_layer, "Option", type="Map")
    for name, value in (
        ("line_color", _rgba(row.colour)),
        ("line_width", HATCH["width"]),
        ("line_width_unit", "MM"),
        ("line_style", "solid"),
    ):
        _option(line_options, name, value)
    _simple_fill(symbol, _rgba(row.colour, 0), "no", "dash", _rgba(row.colour))
    return _xml(root)


def boundary_qml() -> str:
    """The map area's boundary: a dashed dark grey outline, no fill, no label."""
    root = ET.Element("qgis", version=QGIS_VERSION, styleCategories="Symbology")
    renderer = ET.SubElement(root, "renderer-v2", type="singleSymbol", symbollevels="0")
    symbol = _symbol(ET.SubElement(renderer, "symbols"), "0", "fill", "1")
    _simple_fill(symbol, _rgba(BOUNDARY_GREY, 0), "no", "dash", _rgba(BOUNDARY_GREY))
    return _xml(root)


def overlay_qml(row: Label) -> str:
    """An overlay of the field map's options: one symbol in the table's colour, a solid fill or, for ``dots``, a
    sparse dot pattern over the classes; no outline."""
    root = ET.Element("qgis", version=QGIS_VERSION, styleCategories="Symbology")
    renderer = ET.SubElement(root, "renderer-v2", type="singleSymbol", symbollevels="0")
    symbol = _symbol(ET.SubElement(renderer, "symbols"), "0", "fill", row.opacity)
    style = QGIS_DOTS if row.pattern == "dots" else "solid"
    _simple_fill(symbol, _rgba(row.colour), style, "no", _rgba(row.colour))
    return _xml(root)


# --------------------------------------------------------------------------- figures


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("the field legend and mock-ups need matplotlib: install the `analysis` extra") from exc
    return plt


def footer_lines(footer: Footer, rule: str) -> list[str]:
    """The small print on the face, in order: run, date and model, then the rule."""
    return [f"run {footer.run_id} · {footer.date} · model {footer.model}", rule]


def records_text(day: date) -> str:
    """A date in plain words: 2026-06-30 -> "30 June 2026", the same in any locale."""
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def face_lines(footer: Footer, table: list[Label]) -> list[str]:
    """The area line and the cut-off line, filled from the table."""
    rows = _rows(table)
    name = footer.place.area_name or BLANK
    return [
        rows["face.area"].text.replace("{area_name}", name),
        rows["face.records"].text.replace("{records_date}", records_text(footer.place.records_up_to)),
    ]


def foot_lines(footer: Footer, table: list[Label]) -> list[str]:
    """The lines at the foot of the map page: the sources line and the hazard line, each only when given."""
    rows = _rows(table)
    lines = []
    if footer.sources.face:
        lines.append(f"{rows['face.sources'].text}: {footer.sources.face}")
    if footer.place.hazard_source:
        lines.append(f"{rows['face.hazard_source'].text}: {footer.place.hazard_source}")
    return lines


def _source_lines(footer: Footer) -> list[str]:
    """The notes file's sources block and hazard line; "(not given)" where none was."""
    sources = ["Sources:", *(f"  {line}" for line in footer.sources.notes)] if footer.sources.notes else []
    hazard = footer.place.hazard_source
    return [
        *(sources or ["Sources: (not given)"]),
        "Hazard data: " + (f"{hazard} (given to field-map with --hazard-source)" if hazard else "(not given)"),
    ]


def _policy_line(footer: Footer) -> str:
    return f"Label policy: {footer.label_policy}. Hazard filter: {footer.hazard_filter}."


#: The notes file's line on the north arrow (owner, 2026-12-04): it points to grid north, the top of the page.
NORTH_LINE = (
    "North arrow: grid north, the top of the page in the run's projected CRS; not true north "
    "(in a UTM zone the two differ by a few degrees at most)"
)

#: The notes file's line on the capture figures' area (owner, 2026-12-07, for run K, a study region).
BUDGET_AREA_LINE = (
    "Capture figures: each area budget is a share of this run's assessed area, so they are not comparable with "
    "the figures of a run over another area (a study region against the whole country, or the reverse)"
)


def geojson_name(model: str) -> str:
    """The class polygons in EPSG:4326 (owner, 2026-12-09)."""
    return f"priority_{model}_classes.geojson"


def geojson_style_name(model: str) -> str:
    """The GeoJSON's style under its base name, which QGIS loads with the layer by itself."""
    return f"priority_{model}_classes.qml"


def geojson_line(model: str) -> str:
    """The notes file's line naming the GeoJSON."""
    return (
        f"GeoJSON: {geojson_name(model)}, the class polygons in EPSG:4326 (longitude and latitude, WGS 84), "
        f"coordinates to 6 decimals (about 0.1 m), styled by {geojson_style_name(model)}; the GeoPackage keeps "
        "the run's projected CRS"
    )


def sidecar_lines(footer: Footer, texts: FieldTexts) -> list[str]:
    """The technical small print, off the face: the run, the rule, what travels with it, the place as given, the
    boundary's source, the north arrow's north, that capture figures of another area are not comparable, the
    GeoJSON's name, and the sources of the base data and the hazard data."""
    source = footer.place.boundary_source
    return [
        f"run_id: {footer.run_id}",
        f"date: {footer.date}",
        f"model: {footer.model}",
        texts.rule_line,
        _policy_line(footer),
        (
            f"Latest hazard data: {footer.place.records_up_to.isoformat()}, the date the hazard records were last "
            "received (given to field-map with --records-up-to); the export date at source is to be confirmed"
        ),
        f"Area: {footer.place.area_name or '(not given)'}",
        "Boundary source: " + (f"{source} (given to field-map with --boundary-source)" if source else "(not given)"),
        NORTH_LINE,
        BUDGET_AREA_LINE,
        geojson_line(footer.model),
        *_source_lines(footer),
        *texts.notes,
    ]


def pdf_metadata(footer: Footer) -> dict[str, str]:
    """The PDF's metadata: label policy and hazard filter travel with the page without being on its face."""
    return {"Title": f"field map, run {footer.run_id}, model {footer.model}", "Keywords": _policy_line(footer)}


def _wrap(text: str, width: int = WRAP) -> str:
    return "\n".join(textwrap.wrap(text, width))


def dots_style(row: Label) -> dict[str, Any]:
    """The drawing style of a ``dots`` row: small dots in its colour over whatever lies under them."""
    style = {"facecolor": "none", "edgecolor": row.colour, "hatch": DOTS, "linewidth": 0.0}
    return style | {"hatch_linewidth": DOTS_LINEWIDTH}


def line_width(key: str, text: str) -> float:
    """The width (pt) of ``text`` drawn as the fixed line ``key``: :data:`LINE_SIZE`, bold for :data:`BOLD_LINES`."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=LINE_SIZE, weight="bold" if key in BOLD_LINES else "normal")
    return TextToPath().get_text_width_height_descent(text, font, ismath=False)[0]


def line_rows(key: str, line: str) -> list[str]:
    """A fixed line's rows: as many words as fit :data:`LINE_WIDTH_PT` in the line's own weight, then
    :func:`no_lone_last_word`."""
    rows: list[str] = []
    for word in line.split():
        wider = f"{rows[-1]} {word}" if rows else word
        if rows and line_width(key, wider) <= LINE_WIDTH_PT:
            rows[-1] = wider
        else:
            rows.append(word)
    return no_lone_last_word(rows)


def no_lone_last_word(rows: list[str]) -> list[str]:
    """``rows`` with a single-word last row given the last word of the row above, if that row keeps at least
    :data:`LEAST_WORDS_ABOVE` words; otherwise unchanged. The row only gets shorter, so it still fits."""
    if len(rows) < 2 or len(rows[-1].split()) > 1:
        return rows
    above = rows[-2].split()
    if len(above) - 1 < LEAST_WORDS_ABOVE:
        return rows
    return [*rows[:-2], " ".join(above[:-1]), f"{above[-1]} {rows[-1]}"]


def _swatch(ax: Axes, x: float, y: float, row: Label) -> None:
    from matplotlib.patches import Rectangle

    if row.pattern == "hatch":
        style = {"facecolor": "none", "edgecolor": row.colour, "hatch": "//", "linestyle": "--", "linewidth": 0.8}
    elif row.pattern == "dots":
        style = dots_style(row)
    else:
        style = {"facecolor": row.colour, "alpha": float(row.opacity), "edgecolor": "#636363", "linewidth": 0.3}
    patch = Rectangle((x, y - 0.012), 0.06, 0.024, **style)
    ax.add_patch(patch)


def draw_legend(ax: Axes, texts: FieldTexts, table: list[Label], footer: Footer, *, synthetic: bool) -> None:
    """The legend into ``ax`` (axes coordinates 0-1): title, classes, no map data, fixed lines, small print."""
    rows = _rows(table)
    ax.set_axis_off()
    ax.text(0.0, 0.98, texts.title, fontsize=16, fontweight="bold", va="top")
    for i, line in enumerate(face_lines(footer, table)):
        ax.text(0.0, 0.945 - 0.02 * i, line, fontsize=10, va="top")
    y = 0.87
    entries = [(rows[f"class.{c.number}.label"], c.label, c.text) for c in texts.classes]
    if texts.show_no_map_data:
        entries.append((rows["no_map_data.label"], *texts.no_map_data))
    entries += [(rows[key], label, sentence) for key, label, sentence in texts.overlays]
    for row, label, sentence in entries:
        _swatch(ax, 0.0, y, row)
        ax.text(0.08, y, label, fontsize=11, fontweight="bold", va="center")
        ax.text(0.08, y - 0.022, _wrap(sentence, WRAP - 8), fontsize=8.5, va="top")
        y -= 0.022 + 0.016 * len(textwrap.wrap(sentence, WRAP - 8)) + 0.03
    for key, line in texts.lines:
        wrapped = line_rows(key, line)
        weight = "bold" if key in BOLD_LINES else "normal"
        ax.text(0.0, y, "\n".join(wrapped), fontsize=LINE_SIZE, va="top", fontweight=weight)
        y -= 0.017 * len(wrapped) + 0.012
    small = [*footer_lines(footer, texts.rule_line), *texts.notes]
    if synthetic:
        small.append(rows["synthetic.mark"].text)
    y = 0.0
    for line in reversed(small):
        ax.text(0.0, y, _wrap(line, WRAP + 14), fontsize=SMALL_SIZE, va="bottom", color="#333333")
        y += 0.013 * len(textwrap.wrap(line, WRAP + 14)) + 0.004


def legend_room(texts: FieldTexts, table: list[Label], footer: Footer) -> dict[str, float]:
    """Per page (A4 legend, A3 sheet), the room (inches) between the legend's lowest text and the top of its small
    print, the legend drawn alone in the page's axes; below zero they overlap."""
    from matplotlib.text import Text

    plt = _pyplot()
    room = {}
    for page, (size, rect) in LEGEND_AXES.items():
        figure = plt.figure(figsize=size)
        ax = figure.add_axes(rect)
        draw_legend(ax, texts, table, footer, synthetic=True)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        drawn = [t for t in ax.findobj(Text) if t.get_text().strip()]
        small = [t.get_window_extent(renderer).y1 for t in drawn if t.get_fontsize() == SMALL_SIZE]
        upper = [t.get_window_extent(renderer).y0 for t in drawn if t.get_fontsize() != SMALL_SIZE]
        room[page] = (min(upper) - max(small)) / figure.dpi
        plt.close(figure)
    return room


def legend_figure(texts: FieldTexts, table: list[Label], footer: Footer, *, synthetic: bool) -> Figure:
    """The legend on one A4 page."""
    plt = _pyplot()
    figure = plt.figure(figsize=A4)
    draw_legend(figure.add_axes((0.08, 0.05, 0.84, 0.9)), texts, table, footer, synthetic=synthetic)
    return figure


def drawn_texts(figure: Figure) -> list[str]:
    """Every text drawn on ``figure``, newlines of wrapping undone, empty ones left out."""
    from matplotlib.text import Text

    # Each item is drawn as one text; wrapping only put newlines where spaces were.
    return [" ".join(t.get_text().split("\n")) for t in figure.findobj(Text) if t.get_text().strip()]


def save_pdf(figure: Figure, path: Path, metadata: dict[str, str] | None = None) -> Path:
    """``figure`` as a one-page PDF, with ``metadata`` in its document information; the figure is closed."""
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf", metadata=metadata)
    plt.close(figure)
    return path


def save_png(figure: Figure, path: Path, dpi: int = 110) -> Path:
    """``figure`` as a PNG; the figure stays open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", dpi=dpi)
    return path
