# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""LandRelease: geospatial ML pipeline for humanitarian mine-action desk assessment."""

__version__ = "0.1.0"

from landrelease.config import Config, load_config, read_cfg

__all__ = ["Config", "__version__", "load_config", "read_cfg"]
