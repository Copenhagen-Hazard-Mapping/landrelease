# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Plain-language labels for the distance columns of layers a config adds.

:data:`landrelease.explain.LABELS` labels every column the code knows. A layer declared only in a config (a file under
``paths.rasters`` and a name under ``features.layers``) gives a column ``dist_<name>`` that the code cannot label, so
the config may give it one in a section of its own::

    feature_labels:
      <layer name>: <label>

A config layer without a label is called :data:`FALLBACK` ("distance to the nearest feature of layer <name>"), and
``landrelease check`` warns about it once. The labels of the columns the code knows cannot be set here.

**Text only.** The section is read from the config's raw mapping and is no part of ``features``: the feature spec,
the samples, the folds, the cell-feature cache key (which hashes ``features``) and every metric are the same with
and without it. Mappings merge as everywhere (``extends``), so a run's labels reach a config that extends it. Pure
functions of a :class:`~landrelease.config.Config`; nothing is written.
"""

from __future__ import annotations

from collections.abc import Mapping

from landrelease import explain
from landrelease.config import Config

#: The config section holding the labels, keyed by layer name.
CONFIG_KEY = "feature_labels"
#: The label of a config layer the section does not name.
FALLBACK = "distance to the nearest feature of layer {name}"
#: The longest label accepted: a label is a phrase, not a paragraph.
MAX_CHARS = 200


def config_layers(cfg: Config) -> list[str]:
    """The layers of ``cfg`` whose distance column the code does not label, in declared order."""
    return [layer.name for layer in cfg.features.layers if f"dist_{layer.name}" not in explain.LABELS]


def configured(cfg: Config) -> dict[str, str]:
    """The section as given, checked: ``TypeError`` if it is no mapping, ``ValueError`` naming a wrong entry.

    ``{}`` without one.
    """
    block = cfg.raw.get(CONFIG_KEY)
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise TypeError(f"{CONFIG_KEY} must map a layer name to its label, got {type(block).__name__}")
    declared = {layer.name for layer in cfg.features.layers}
    own = set(config_layers(cfg))
    for name, text in block.items():
        _check_entry(name, text, declared, own)
    return {str(name): str(text) for name, text in block.items()}


def _check_entry(name: object, text: object, declared: set[str], own: set[str]) -> None:
    where = f"{CONFIG_KEY}.{name}"
    if name not in declared:
        raise ValueError(f"{where}: the config declares no layer {name!r} under features.layers")
    if name not in own:
        raise ValueError(f"{where}: dist_{name} is labelled in code (explain.LABELS); its label cannot be set here")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{where}: the label must be non-empty text")
    if "\n" in text or "\r" in text:
        raise ValueError(f"{where}: the label must be one line")
    if len(text) > MAX_CHARS:
        raise ValueError(f"{where}: the label must be at most {MAX_CHARS} characters, got {len(text)}")


def labels(cfg: Config) -> dict[str, str]:
    """:data:`explain.LABELS` plus ``dist_<name>`` of every config layer: its label, or :data:`FALLBACK`."""
    given = configured(cfg)
    added = {f"dist_{name}": given.get(name, FALLBACK.format(name=name)) for name in config_layers(cfg)}
    return {**explain.LABELS, **added}


def unlabelled(cfg: Config) -> list[str]:
    """The config layers the section does not name, in declared order."""
    given = configured(cfg)
    return [name for name in config_layers(cfg) if name not in given]
