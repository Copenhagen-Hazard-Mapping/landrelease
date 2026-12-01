# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's class colours, read from ``field/labels.csv``: readable in grey-scale and to colour-blind readers.

The arithmetic is numpy only (no colour library): sRGB to CIELAB (D65), and the colour-vision-deficiency simulation
of Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear RGB. The rules (field plan, 3.6):

* lightness L* strictly falls with priority, in steps of at least 12, so the classes keep their order in grey-scale;
* neighbouring classes differ by ΔE76 >= 15 under protan, deutan and tritan simulation;
* no class hue lies in 90-200° (the greens, which read as "go");
* the lowest class is light, L* above 85, so the base map shows through.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from landrelease import field_text as FT

#: Machado et al. 2009, Table 1, severity 1.0, for linear RGB.
MACHADO = {
    "protan": np.array(
        [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]
    ),
    "deutan": np.array(
        [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]
    ),
    "tritan": np.array(
        [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]
    ),
}
#: sRGB (D65) linear RGB to XYZ, and the D65 white.
RGB_TO_XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
)
WHITE = np.array([0.95047, 1.0, 1.08883])


def _linear(hex_colour: str) -> np.ndarray:
    c = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(linear: np.ndarray) -> np.ndarray:
    t = (RGB_TO_XYZ @ np.clip(linear, 0, 1)) / WHITE
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


@pytest.fixture(scope="module")
def colours() -> list[str]:
    rows = {row.key: row for row in FT.load_labels()}
    return [rows[f"class.{n}.label"].colour for n in (1, 2, 3, 4)]


def test_every_class_has_a_hex_colour(colours):
    assert all(len(c) == 7 and c.startswith("#") for c in colours)


def test_lightness_falls_with_priority_in_steps_of_at_least_12(colours):
    lightness = [_lab(_linear(c))[0] for c in colours]
    steps = np.diff(lightness)
    assert (steps >= 12).all(), lightness


def test_the_lowest_class_is_light(colours):
    assert _lab(_linear(colours[-1]))[0] > 85


def test_no_class_is_green(colours):
    for colour in colours:
        _, a, b = _lab(_linear(colour))
        hue = np.degrees(np.arctan2(b, a)) % 360
        assert not 90 <= hue <= 200, (colour, hue)


@pytest.mark.parametrize("kind", sorted(MACHADO))
def test_neighbouring_classes_stay_apart_for_colour_blind_readers(colours, kind):
    seen = [_lab(MACHADO[kind] @ _linear(c)) for c in colours]
    gaps = [float(np.linalg.norm(a - b)) for a, b in pairwise(seen)]
    assert min(gaps) >= 15, (kind, gaps)


def test_the_simulation_reproduces_the_plan_s_measurement(colours):
    """The plan's figures (2026-11-23): smallest neighbour ΔE76 protan 28.4, deutan 25.9, tritan 27.8."""
    smallest = {}
    for kind, matrix in MACHADO.items():
        seen = [_lab(matrix @ _linear(c)) for c in colours]
        smallest[kind] = min(float(np.linalg.norm(a - b)) for a, b in pairwise(seen))
    assert smallest == pytest.approx({"protan": 28.4, "deutan": 25.9, "tritan": 27.8}, abs=0.05)
