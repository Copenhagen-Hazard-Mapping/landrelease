# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Show which model parameters a config leaves to ``models.DEFAULTS``, and write a pinned copy of it.

A config may leave a parameter unnamed; ``models.DEFAULTS`` then supplies it, and a later change of ``DEFAULTS``
would move every run made with that config. A reference run - the Gate 1 one - must not move, so:

* ``--config X`` prints, per enabled model, whether it is pinned, the parameters the config names, and the ones
  ``DEFAULTS`` would supply. Parameter names only; no path, no value of any input.
* ``--config X --write Y --suffix S`` writes ``Y`` beside ``X``: ``X``'s settings, ``models.pinned`` listing every
  enabled model, every ``DEFAULTS`` value ``X`` left unnamed written out, and every path ``train`` and ``predict``
  write renamed with ``S`` before its extension, so that no artefact of ``X``'s runs is overwritten. ``samples``,
  ``splits``, ``features`` and the cell-feature cache keep ``X``'s paths: the pinned run reads them.
* ``--mode unpinned`` writes the same copy without pinning: ``X``'s models block as it is, only the outputs
  renamed. It is the other half of the pinning test (owner, 2026-11-24): ``X`` run with today's code must give
  the pinned run's result, and the copy lets it run without overwriting ``X``'s artefacts.

``X`` is read, never written; its sha256 is checked before and after. ``Y`` is refused when it exists, when it is
``X``, or when it is not in ``X``'s directory (a relative ``extends`` would then point elsewhere). After writing,
``Y`` is loaded and must resolve every model's parameters exactly as ``X`` does under today's ``DEFAULTS``; if not,
``Y`` is removed and the exit code is 1. Comments of ``X`` are not carried into ``Y``; its header says what it is.

A pinned model's unnamed parameters fall to the library's defaults, which the locked versions hold.

Exit codes: 0 done; 1 refused or the check failed; 2 usage.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from landrelease.config import INPUT_KEYS, Config, PathsCfg, load_config
from landrelease.digest import sha256
from landrelease.models import DEFAULTS, _resolve_params, parameter_report
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

#: Path keys the pinned copy keeps: what `train` reads, and the seed-independent cell cache.
KEPT_PATHS = frozenset({"samples", "splits", "features", "cell_features"})


def report_lines(cfg: Config) -> list[str]:
    """One line per enabled model: pinned, the parameters named, those ``DEFAULTS`` would supply."""
    lines = []
    for name, entry in parameter_report(cfg).items():
        supplied = ", ".join(entry["from_defaults"]) or "none"
        lines.append(
            f"model {name}: pinned {'yes' if entry['pinned'] else 'no'}; {len(entry['named'])} parameter(s) named; "
            f"from DEFAULTS: {supplied}"
        )
    return lines


def suffixed(path: Path, suffix: str) -> Path:
    """``path`` with ``suffix`` before its extension: ``metrics_a.json`` -> ``metrics_a_pin.json``."""
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


MODES = ("pinned", "unpinned")


def copy_document(source: Path, cfg: Config, suffix: str, mode: str) -> dict[str, Any]:
    """``source``'s own YAML with the outputs renamed, and - in mode ``pinned`` - every enabled model pinned."""
    data = yaml.safe_load(source.read_text()) or {}
    if mode == "pinned":
        data["models"] = _pinned_models(data, cfg)
    paths = dict(data.get("paths") or {})
    for key in sorted(PathsCfg.keys() - INPUT_KEYS - KEPT_PATHS):
        paths[key] = str(suffixed(Path(cfg.paths.get(key)), suffix))
    data["paths"] = paths
    return data


def _pinned_models(data: dict[str, Any], cfg: Config) -> dict[str, Any]:
    """The models block with every enabled model pinned and the ``DEFAULTS`` it left unnamed written out."""
    models = dict(data.get("models") or {})
    models["pinned"] = list(cfg.models.enabled)
    for name, entry in parameter_report(cfg).items():
        block = dict(models.get(name) or {})
        for key in entry["from_defaults"]:
            block[key] = _plain(DEFAULTS[name][key])
        if block:
            models[name] = block
    return models


def _plain(value: Any) -> Any:
    """YAML has no tuple: ``DEFAULTS`` writes the network sizes as tuples, configs read them as lists."""
    return [_plain(v) for v in value] if isinstance(value, tuple | list) else value


def write_copy(source: Path, target: Path, suffix: str, mode: str) -> int:
    """Write the copy and check it; 0 on success, 1 when refused or the check fails."""
    if target.exists() or target.resolve() == source.resolve():
        log.error("refused: the target exists already or is the config itself; nothing written")
        return 1
    if target.resolve().parent != source.resolve().parent:
        log.error("refused: the pinned copy must sit beside the config, so that a relative `extends` still holds")
        return 1
    before = sha256(source)
    cfg = load_config(source)
    what = {
        "pinned": "Every enabled model skips models.DEFAULTS (models.pinned)",
        "unpinned": "Models as in the original, not pinned",
    }[mode]
    header = (
        f"# {mode.capitalize()} copy of {source.name}, written by scripts/pin_model_params.py.\n"
        f"# {what}; outputs end in {suffix}. The original is unchanged.\n"
    )
    partial = target.with_name(f"{target.name}.partial")
    partial.write_text(header + yaml.safe_dump(copy_document(source, cfg, suffix, mode), sort_keys=False))
    partial.rename(target)
    copy = load_config(target)
    differing = [n for n in cfg.models.enabled if _resolve_params(copy, n) != _resolve_params(cfg, n)]
    if differing or sha256(source) != before:
        target.unlink()
        log.error("the %s copy did not resolve the same parameters (%s); it was removed", mode, differing or "source")
        return 1
    renamed = len(PathsCfg.keys() - INPUT_KEYS - KEPT_PATHS)
    print(f"wrote {mode} copy: {len(copy.models.pinned)} model(s) pinned; {renamed} output path(s) end in {suffix}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--write", type=Path, help="the pinned copy to write, beside the config")
    parser.add_argument("--suffix", help="added to every output path of the pinned copy, e.g. _pin")
    parser.add_argument("--mode", choices=MODES, default="pinned", help="pin the models (default) or only rename")
    args = parser.parse_args(argv)
    if args.write is not None and not args.suffix:
        parser.error("--write needs --suffix, so that the pinned run cannot overwrite the original's artefacts")
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    for line in report_lines(load_config(args.config)):
        print(line)
    if args.write is None:
        return 0
    return write_copy(args.config, args.write, args.suffix, args.mode)


if __name__ == "__main__":
    sys.exit(main())
