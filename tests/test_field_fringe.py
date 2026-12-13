# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The class images of the field map's PDF hold only class colours (owner, 2026-12-13). Synthetic.

A PDF keeps an image's colours and its soft mask apart. The clear pixels of the class images were black, and a viewer
that smooths the images while scaling blended that black into every edge between classes: a grey fringe round each
patch. Pinned here:

* no class image in the PDF holds black, as a palette entry or as a pixel colour; every colour it holds is a class
  colour;
* the clear pixels take the colour of the nearest drawn pixel, and stay clear;
* the lower-priority fill lies under the priority classes too, so an edge between them blends two class colours; what
  is seen does not change: the priority classes are opaque, the fill keeps its colour on the page, and the roads still
  lie between the two images.
"""

from __future__ import annotations

import re
import struct
import zlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from test_field_review import _footer, _texts
from test_field_roads_labels import BOTTOM, LEFT, RIGHT, TOP, _hex, _lattice, _layers, _rgb

from landrelease import field_face as FF
from landrelease import field_render as FR
from landrelease import field_text as FT

pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


# --------------------------------------------------------------------------- reading the PDF's images


def _pdf_string(data: bytes, start: int) -> bytes:
    """The literal string of a PDF from just after its ``(``: escapes and balanced parentheses undone."""
    out, depth, i = bytearray(), 0, start
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while True:
        byte = data[i]
        if byte == ord("\\"):
            nxt = data[i + 1]
            octal = re.match(rb"[0-7]{1,3}", data[i + 1 : i + 4])
            if octal:
                out.append(int(octal.group(0), 8) & 0xFF)
                i += 1 + len(octal.group(0))
                continue
            out.append(escapes.get(nxt, nxt))
            i += 2
            continue
        if byte == ord(")") and depth == 0:
            return bytes(out)
        depth += {ord("("): 1, ord(")"): -1}.get(byte, 0)
        out.append(byte)
        i += 1


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack("!L", len(body)) + kind + body + struct.pack("!L", zlib.crc32(kind + body))


def _pixels(head: bytes, stream: bytes, palette: bytes | None) -> np.ndarray:
    """The image's pixel colours (rows, cols, 3): its PNG-predicted stream rebuilt as a PNG and decoded."""
    width = int(re.search(rb"/Width (\d+)", head).group(1))
    height = int(re.search(rb"/Height (\d+)", head).group(1))
    bits = int(re.search(rb"/BitsPerComponent (\d+)", head).group(1))
    kind = 3 if palette is not None else 2
    ihdr = struct.pack("!IIBBBBB", width, height, bits, kind, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
    png += (_chunk(b"PLTE", palette) if palette is not None else b"") + _chunk(b"IDAT", stream) + _chunk(b"IEND", b"")
    return np.asarray(Image.open(BytesIO(png)).convert("RGB"))


def class_images(pdf: bytes) -> list[tuple[set[tuple[int, int, int]] | None, np.ndarray]]:
    """Each colour image with a soft mask in ``pdf`` (the class images): its palette, ``None`` if it has none, and
    its pixel colours."""
    found = []
    for match in re.finditer(rb"\d+ 0 obj\n(<<.*?)\nstream\n", pdf, re.DOTALL):
        head = match.group(1)
        if b"/Subtype /Image" not in head or b"/SMask" not in head:
            continue
        stream = pdf[match.end() : pdf.index(b"\nendstream", match.end())]
        indexed = re.search(rb"/Indexed /DeviceRGB \d+ \(", head)
        palette = _pdf_string(head, indexed.end()) if indexed else None
        entries = {tuple(palette[i : i + 3]) for i in range(0, len(palette), 3)} if palette else None
        found.append((entries, _pixels(head, stream, palette)))
    return found


# --------------------------------------------------------------------------- the sheet


def _sheet_layers(table) -> FF.MapLayers:
    """Class 1 left, class 4 right, with single cells of classes 2 and 3 and of no map data inside class 4."""
    lattice = _lattice()
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    classes = np.where(xs < (LEFT + RIGHT) / 2, 1, 4).astype("uint8")
    classes[5:25:6, 28:38:4] = 2
    classes[8:26:6, 30:38:4] = 3
    classes[2, 36] = 0
    xy = (xs.ravel(), ys.ravel())
    low, extent = FF.class_image(lattice, xy, classes.ravel(), table, levels=FF.LOWER_LEVELS)
    high, _ = FF.class_image(lattice, xy, classes.ravel(), table, levels=FF.PRIORITY_LEVELS)
    base = _layers(table)
    return FF.MapLayers(low, extent, None, base.boundary, base.base, priority=high)


def _class_colours(table) -> set[tuple[int, int, int]]:
    return {tuple(int(v) for v in _hex(row.colour)) for row in table if re.fullmatch(r"class\.\d\.label", row.key)}


def test_no_class_image_in_the_pdf_holds_black_and_each_holds_only_class_colours(table, tmp_path):
    figure = FF.map_figure(_sheet_layers(table), _texts(table), table, _footer(), mark=None)
    FR.save_pdf(figure, tmp_path / "sheet.pdf")
    images = class_images((tmp_path / "sheet.pdf").read_bytes())
    assert len(images) == 2  # the lower-priority fill and the priority classes
    colours = _class_colours(table)
    for palette, pixels in images:
        held = {tuple(int(v) for v in p) for p in np.unique(pixels.reshape(-1, 3), axis=0)}
        assert (0, 0, 0) not in held and (palette is None or (0, 0, 0) not in palette)
        assert held <= colours, held - colours
        assert palette is None or palette <= colours


def test_the_reader_finds_black_where_the_images_are_not_bled(table, tmp_path, monkeypatch):
    """The check above can fail: with the images as they were drawn before, it finds the black."""
    monkeypatch.setattr(FF, "bled", lambda image: image)
    monkeypatch.setattr(FF, "under_priority", lambda lower, priority: lower)
    FR.save_pdf(FF.map_figure(_sheet_layers(table), _texts(table), table, _footer(), mark=None), tmp_path / "old.pdf")
    images = class_images((tmp_path / "old.pdf").read_bytes())
    assert len(images) == 2 and all((0, 0, 0) in palette for palette, _ in images)


def test_clear_pixels_take_the_nearest_drawn_colour_and_stay_clear():
    image = np.zeros((1, 5, 4), dtype=np.uint8)
    image[0, 0] = (153, 0, 13, 255)
    image[0, 4] = (230, 85, 13, 255)
    out = FF.bled(image)
    assert out[0, :, 3].tolist() == [255, 0, 0, 0, 255]
    assert [tuple(out[0, i, :3]) for i in range(5)] == [(153, 0, 13)] * 2 + [tuple(out[0, 2, :3])] + [(230, 85, 13)] * 2
    assert tuple(out[0, 2, :3]) in {(153, 0, 13), (230, 85, 13)}
    empty = np.zeros((2, 2, 4), dtype=np.uint8)
    assert FF.bled(empty) is empty


def test_the_lower_fill_lies_under_the_priority_classes_and_nowhere_else(table):
    layers = _sheet_layers(table)
    lower = FF.under_priority(layers.image, layers.priority)
    fill = tuple(layers.image[layers.image[..., 3] > 0][0])
    covered = (layers.image[..., 3] > 0) | (layers.priority[..., 3] > 0)
    assert (lower[..., 3] > 0).tolist() == covered.tolist()
    assert {tuple(p) for p in lower[covered]} == {fill}
    assert set(np.unique(layers.priority[..., 3])) <= {0, 255}  # opaque, so the fill under them is never seen


def test_what_is_seen_does_not_change(table, monkeypatch):
    """The page's colours at a cell of each class and on the road over the fill, before and after."""
    middle = (BOTTOM + TOP) / 2
    points = [(LEFT + 2_000, BOTTOM + 3_000), (RIGHT - 1_000, BOTTOM + 1_000), (RIGHT - 2_000, middle)]

    def colours():
        figure = FF.map_figure(_layers(table), _texts(table), table, _footer(), mark=None)
        figure.canvas.draw()
        return [_rgb(figure, figure.axes[0], x, y).tolist() for x, y in points]

    after = colours()
    monkeypatch.setattr(FF, "bled", lambda image: image)
    monkeypatch.setattr(FF, "under_priority", lambda lower, priority: lower)
    assert colours() == after
    assert np.abs(np.array(after[1]) - _hex("#fef0e1")).max() <= 2  # the lower-priority fill on the page
