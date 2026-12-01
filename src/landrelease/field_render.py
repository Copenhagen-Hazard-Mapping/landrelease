# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map drawn: QGIS styles, the legend page and the mock-up map, every word from the label table.

* :func:`raster_qml` - the paletted style of ``priority_<model>.tif``, the packaged ``styles/class.qml`` with its
  palette replaced by the table's four classes; 0 (no map data) is nodata and shows nothing;
* :func:`classes_qml`, :func:`no_map_data_qml` - the vector styles of the GeoPackage's two layers: a categorised
  fill on ``class``, and a grey 45° hatch (0.3 mm lines, 2.5 mm apart) with a dashed outline, because a paletted
  raster cannot hatch;
* :func:`boundary_qml` - the map area's boundary as a dashed dark grey outline;
* :func:`legend_figure` / :func:`draw_legend` - one A4 page: title, the four classes and no map data with swatch,
  label and sentence, the fixed lines, then the small print (run_id, date, model, rule, label policy, hazard
  filter). With ``synthetic`` the mock-up mark is drawn too;
* :func:`map_figure` - the mock-up: classes and hatch over a base map of roads, rivers and buildings, the boundary
  dashed, the legend beside it, and the mock-up mark across the face and in the footer, always.

matplotlib is the ``analysis`` extra and imported only when a figure is drawn.
"""

from __future__ import annotations

import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from landrelease.field_map import FieldTexts
from landrelease.field_text import Label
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


@dataclass(frozen=True)
class Footer:
    """What the small print carries besides the rule: the run, the date, the model, and what travels with it."""

    run_id: str
    date: str
    model: str
    label_policy: str
    hazard_filter: str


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
    """The small print, in order."""
    return [
        f"run {footer.run_id} · {footer.date} · model {footer.model}",
        rule,
        f"Label policy: {footer.label_policy}. Hazard filter: {footer.hazard_filter}.",
    ]


def _wrap(text: str, width: int = WRAP) -> str:
    return "\n".join(textwrap.wrap(text, width))


def _swatch(ax: Axes, x: float, y: float, row: Label) -> None:
    from matplotlib.patches import Rectangle

    if row.pattern == "hatch":
        style = {"facecolor": "none", "edgecolor": row.colour, "hatch": "//", "linestyle": "--", "linewidth": 0.8}
    else:
        style = {"facecolor": row.colour, "alpha": float(row.opacity), "edgecolor": "#636363", "linewidth": 0.3}
    patch = Rectangle((x, y - 0.012), 0.06, 0.024, **style)
    ax.add_patch(patch)


def draw_legend(ax: Axes, texts: FieldTexts, table: list[Label], footer: Footer, *, synthetic: bool) -> None:
    """The legend into ``ax`` (axes coordinates 0-1): title, classes, no map data, fixed lines, small print."""
    rows = _rows(table)
    ax.set_axis_off()
    ax.text(0.0, 0.98, texts.title, fontsize=16, fontweight="bold", va="top")
    y = 0.91
    entries = [(rows[f"class.{c.number}.label"], c.label, c.text) for c in texts.classes]
    entries.append((rows["no_map_data.label"], *texts.no_map_data))
    for row, label, sentence in entries:
        _swatch(ax, 0.0, y, row)
        ax.text(0.08, y, label, fontsize=11, fontweight="bold", va="center")
        ax.text(0.08, y - 0.022, _wrap(sentence, WRAP - 8), fontsize=8.5, va="top")
        y -= 0.022 + 0.016 * len(textwrap.wrap(sentence, WRAP - 8)) + 0.03
    for _, line in texts.lines:
        ax.text(0.0, y, _wrap(line), fontsize=9, va="top")
        y -= 0.017 * len(textwrap.wrap(line, WRAP)) + 0.012
    small = [*footer_lines(footer, texts.rule_line), *texts.notes]
    if synthetic:
        small.append(rows["synthetic.mark"].text)
    y = 0.0
    for line in reversed(small):
        ax.text(0.0, y, _wrap(line, WRAP + 14), fontsize=7, va="bottom", color="#333333")
        y += 0.013 * len(textwrap.wrap(line, WRAP + 14)) + 0.004


def legend_figure(texts: FieldTexts, table: list[Label], footer: Footer, *, synthetic: bool) -> Figure:
    """The legend on one A4 page."""
    plt = _pyplot()
    figure = plt.figure(figsize=A4)
    draw_legend(figure.add_axes((0.08, 0.05, 0.84, 0.9)), texts, table, footer, synthetic=synthetic)
    return figure


def map_figure(layers: dict[str, Any], texts: FieldTexts, table: list[Label], footer: Footer) -> Figure:
    """The mock-up: the map left, the legend right, the mock-up mark across the face and in the footer.

    ``layers`` holds GeoDataFrames: ``classes`` (``class``, polygons), ``no_map_data``, ``boundary``, and the base
    map's ``roads``, ``waterways`` and ``buildings``, any of which may be absent.
    """
    plt = _pyplot()
    rows = _rows(table)
    figure = plt.figure(figsize=(16.54, 11.69))
    ax = figure.add_axes((0.02, 0.06, 0.58, 0.88))
    ax.set_axis_off()
    _draw_base(ax, layers)
    for n in (1, 2, 3, 4):
        part = layers["classes"][layers["classes"]["class"] == n]
        row = rows[f"class.{n}.label"]
        if len(part):
            part.plot(ax=ax, color=row.colour, alpha=float(row.opacity), linewidth=0, zorder=2)
    grey = rows["no_map_data.label"].colour
    if layers.get("no_map_data") is not None and len(layers["no_map_data"]):
        layers["no_map_data"].plot(ax=ax, facecolor="none", edgecolor=grey, hatch="//", linewidth=0.3, zorder=3)
    if layers.get("boundary") is not None:
        layers["boundary"].boundary.plot(ax=ax, color=BOUNDARY_GREY, linestyle="--", linewidth=1.0, zorder=4)
    mark = rows["synthetic.mark"].text
    face = {"fontsize": 22, "color": "#4d4d4d", "alpha": 0.35, "rotation": 30, "ha": "center", "va": "center"}
    ax.text(0.5, 0.5, mark, transform=ax.transAxes, zorder=5, **face)
    draw_legend(figure.add_axes((0.63, 0.06, 0.35, 0.88)), texts, table, footer, synthetic=True)
    return figure


def _draw_base(ax: Axes, layers: dict[str, Any]) -> None:
    """Roads grey, rivers light blue, buildings small dark points: under the classes, never green."""
    styles = {
        "waterways": {"color": "#9ecae1", "linewidth": 1.2},
        "roads": {"color": "#969696", "linewidth": 0.8},
        "buildings": {"color": "#525252", "markersize": 2},
    }
    for name, style in styles.items():
        layer = layers.get(name)
        if layer is not None and len(layer):
            layer.plot(ax=ax, zorder=1, **style)


def drawn_texts(figure: Figure) -> list[str]:
    """Every text drawn on ``figure``, newlines of wrapping undone, empty ones left out."""
    from matplotlib.text import Text

    # Each item is drawn as one text; wrapping only put newlines where spaces were.
    return [" ".join(t.get_text().split("\n")) for t in figure.findobj(Text) if t.get_text().strip()]


def save_pdf(figure: Figure, path: Path) -> Path:
    """``figure`` as a one-page PDF; the figure is closed."""
    plt = _pyplot()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf")
    plt.close(figure)
    return path


def save_png(figure: Figure, path: Path, dpi: int = 110) -> Path:
    """``figure`` as a PNG; the figure stays open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", dpi=dpi)
    return path
