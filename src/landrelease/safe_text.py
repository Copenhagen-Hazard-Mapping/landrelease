# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Text from the data, made safe for the three places it is shown: spreadsheets, Markdown tables, terminals.

Layer attributes, file names and model names come from files a run reads, so they can hold a spreadsheet
formula, a ``|`` that breaks a Markdown table, or control and bidi characters that forge a terminal line.
Each helper neutralises exactly one of these for one medium. Logging output reaches the same terminal, so the
logging formatter every entry point installs (:func:`configure_logging`, D16) escapes the same characters, keeping
the newlines and tabs of multi-line messages and tracebacks; Python warnings and uncaught exceptions go the same way.

What this module deliberately does not do: it does not validate or reject text, it does not touch numbers
(a negative value must stay a number in a CSV), and it does not escape JSON - ``json.dumps`` already does.
"""

from __future__ import annotations

import logging
import sys
import traceback
from types import TracebackType

#: Leading characters that make Excel / LibreOffice treat a cell as a formula.
_CSV_FORMULA_LEAD = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(value: object) -> object:
    """Neutralise a spreadsheet formula in a free-text cell.

    Free text lifted from source files or the filesystem can carry a formula: a value named
    ``=cmd|'...'!A1`` would execute when an analyst opens the CSV. Prefixing with an apostrophe is the
    standard defusing: the cell still reads as the original string, it is simply no longer a formula.
    Only ``str`` values are touched; numbers, ``None`` and everything else are returned as they are.
    """
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_LEAD):
        return "'" + value
    return value


def md_cell(value: object) -> str:
    """``str(value)`` as one Markdown table cell: ``|`` escaped as ``\\|``, each ``\\r`` and ``\\n`` a space."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def terminal_safe(text: str) -> str:
    """``text`` with every unprintable character written as its escape, as ``repr`` writes it.

    A newline becomes ``\\n``, ESC ``\\x1b``, a right-to-left override ``\\u202e``: a value read from the
    data cannot start a new report line, send a terminal control sequence or reorder what is displayed.
    Printable characters - Arabic and every other script included - stay as they are. "Unprintable" is
    ``str.isprintable()`` being false.
    """
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in text)


#: Unprintable characters a log line keeps as they are: the line breaks and indentation of multi-line messages and
#: tracebacks.
_LOG_LAYOUT = frozenset("\n\t")


def log_safe(text: str) -> str:
    """:func:`terminal_safe`, keeping ``\\n`` and ``\\t``: for a whole formatted log record."""
    return "".join(char if char.isprintable() or char in _LOG_LAYOUT else repr(char)[1:-1] for char in text)


class TerminalSafeFormatter(logging.Formatter):
    """A :class:`logging.Formatter` whose whole output - message, arguments, exception text - is :func:`log_safe`.

    Log lines interpolate file names, layer values and config values; ESC, bidi and other control characters among
    them are written as escapes, so a value cannot drive the terminal or reorder what is displayed (D16).
    """

    def format(self, record: logging.LogRecord) -> str:
        return log_safe(super().format(record))


def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
    """``sys.excepthook``: the traceback Python would print, through :func:`log_safe`.

    Our own errors name input paths (``InputPathError``, ``FileNotFoundError``, ``MissingCRSError``). A
    ``KeyboardInterrupt`` keeps the default hook. The interpreter still exits with status 1 after the hook.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    sys.stderr.write(log_safe("".join(traceback.format_exception(exc_type, exc, tb))))
    sys.stderr.flush()


def configure_logging(level: int, fmt: str) -> None:
    """``logging.basicConfig(level=level, format=fmt)``, with everything that reaches the terminal escaped (D16).

    The one way an entry point configures logging:

    - the handler's output goes through :class:`TerminalSafeFormatter`;
    - Python warnings (``warnings.warn``, from a library naming a file) are routed into logging
      (``logging.captureWarnings``), so they pass the same formatter;
    - an uncaught exception is printed by :func:`_excepthook`.

    Like ``basicConfig``, it does nothing when the root logger already has a handler. That includes the warning
    capture and the hook: a host that configured its own logging - pytest, for one - keeps its own.
    """
    if logging.root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(TerminalSafeFormatter(fmt))
    logging.basicConfig(level=level, handlers=[handler])
    logging.captureWarnings(True)
    sys.excepthook = _excepthook


class _OncePerRun(logging.Filter):
    """Passes each distinct message once: a library warning repeated at every fit is printed the first time."""

    def __init__(self) -> None:
        super().__init__()
        self._seen: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if message in self._seen:
            return False
        self._seen.add(message)
        return True


def warnings_once() -> None:
    """Print each distinct Python warning once per run, for a tool that fits many models (owner, 2026-12-04).

    After :func:`configure_logging`, warnings reach the ``py.warnings`` logger; a filter there drops a repeat of the
    same text - scikit-learn's imputer warns about an all-missing column at every fit, and its filter changes reset
    the registry Python's own ``"once"`` action relies on. Calling it again adds no second filter.
    """
    logger = logging.getLogger("py.warnings")
    if not any(isinstance(f, _OncePerRun) for f in logger.filters):
        logger.addFilter(_OncePerRun())
