"""Reusable log parser module for LogSense AI.

Pure Python and Pandas implementation (completely independent of Streamlit).
Supports `.log` and `.txt` files, multiple common timestamp formats,
recognized severity levels, component/logger extraction, multiline stack
traces, and graceful handling of unstructured lines.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, BinaryIO, Sequence, TextIO, Union

import pandas as pd

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".log", ".txt")
OUTPUT_COLUMNS: list[str] = ["timestamp", "level", "component", "message", "raw_log"]
RECOGNIZED_LEVELS: tuple[str, ...] = (
    "ERROR",
    "CRITICAL",
    "FATAL",
    "WARNING",
    "WARN",
    "INFO",
    "DEBUG",
)

LogSource = Union[str, Path, bytes, BinaryIO, TextIO]

_LEVEL_ALT = "|".join(RECOGNIZED_LEVELS)

# Timestamp regex fragments (ordered from most specific to least specific).
_ISO_TS = (
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
    r"(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?"
)
_SLASH_TS = (
    r"\d{4}/\d{2}/\d{2}[T ]\d{2}:\d{2}:\d{2}"
    r"(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?"
)
_CLF_TS = r"\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?"
_SYSLOG_TS = r"[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"

_TS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(rf"^(?:\[(?P<ts_b>{_ISO_TS})\]|(?P<ts>{_ISO_TS}))(?:\s+(?P<rest>.*)|\s*)$")),
    ("slash", re.compile(rf"^(?:\[(?P<ts_b>{_SLASH_TS})\]|(?P<ts>{_SLASH_TS}))(?:\s+(?P<rest>.*)|\s*)$")),
    ("clf", re.compile(rf"^(?:\[(?P<ts_b>{_CLF_TS})\]|(?P<ts>{_CLF_TS}))(?:\s+(?P<rest>.*)|\s*)$")),
    ("syslog", re.compile(rf"^(?P<ts>{_SYSLOG_TS})(?:\s+(?P<rest>.*)|\s*)$")),
)

# Structured body patterns (evaluated on text remaining after timestamp extraction).
_BODY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Pipe-delimited: | LEVEL | component | message
    re.compile(
        rf"^\|\s*(?P<level>{_LEVEL_ALT})\s*\|\s*(?P<component>[^|]+?)\s*\|\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Pipe-delimited: | component | LEVEL | message
    re.compile(
        rf"^\|\s*(?P<component>[^|]+?)\s*\|\s*(?P<level>{_LEVEL_ALT})\s*\|\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Pipe-delimited: | LEVEL | message
    re.compile(
        rf"^\|\s*(?P<level>{_LEVEL_ALT})\s*\|\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Dash-delimited (Python logging): - component - LEVEL - message
    re.compile(
        rf"^-\s+(?P<component>[^-|\[\]]+?)\s+-\s+(?P<level>{_LEVEL_ALT})\s+-\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Dash-delimited: - LEVEL - component - message
    re.compile(
        rf"^-\s+(?P<level>{_LEVEL_ALT})\s+-\s+(?P<component>[^-|\[\]]+?)\s+-\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Dash-delimited: - LEVEL - message
    re.compile(
        rf"^-\s+(?P<level>{_LEVEL_ALT})\s+-\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Bracketed level + optional bracketed component: [ERROR] [db.pool] msg
    re.compile(
        rf"^\[(?P<level>{_LEVEL_ALT})\]\s*(?:\[(?P<component>[^\]]+)\]\s*)?(?:[-:|]\s*)?(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Bracketed component + level: [db.pool] [ERROR] msg  or  [db.pool] ERROR msg
    re.compile(
        rf"^\[(?P<component>[^\]]+)\]\s+\[?(?P<level>{_LEVEL_ALT})\]?(?:\s*[-:|]\s*|\s+)(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Level + bracketed component: ERROR [app.orders] msg
    re.compile(
        rf"^(?P<level>{_LEVEL_ALT})\s+\[(?P<component>[^\]]+)\]\s*[-:|]?\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Component + delimiter + LEVEL + delimiter + msg: app.orders | ERROR | msg
    re.compile(
        rf"^(?P<component>[A-Za-z0-9_./-]+)(?:\[\d+\])?\s*[|]\s*(?P<level>{_LEVEL_ALT})\s*[|:]\s*(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Component - LEVEL - msg: app.orders - ERROR - msg
    re.compile(
        rf"^(?P<component>[A-Za-z0-9_./-]+)(?:\[\d+\])?\s+-\s+(?P<level>{_LEVEL_ALT})\s+-\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Level + component with colon/pipe delimiter: ERROR app.orders: msg
    re.compile(
        rf"^(?P<level>{_LEVEL_ALT})\s+(?P<component>[A-Za-z0-9_./-]+)(?:\[\d+\])?\s*[:|]\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Level + qualified logger (contains ., _, or -): ERROR scheduler.jobs msg
    re.compile(
        rf"^(?P<level>{_LEVEL_ALT})\s+(?P<component>[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+)(?:\[\d+\])?\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Level + message (no component): ERROR Something failed
    re.compile(
        rf"^(?P<level>{_LEVEL_ALT})\s*[:|-]?\s+(?P<message>.*)$",
        re.IGNORECASE,
    ),
    # Level only
    re.compile(
        rf"^(?P<level>{_LEVEL_ALT})\s*:?\s*$",
        re.IGNORECASE,
    ),
)

# Syslog host + process[pid]: (optional level) message
_SYSLOG_BODY_PATTERN = re.compile(
    rf"^(?P<host>[A-Za-z0-9._-]+)\s+(?P<component>[A-Za-z0-9_./-]+)(?:\[\d+\])?:\s*"
    rf"(?:(?P<level>{_LEVEL_ALT})\s*[:|-]?\s+)?(?P<message>.*)$",
    re.IGNORECASE,
)

# Bracketed component without a level (used only when a timestamp was present).
_TS_COMPONENT_ONLY_PATTERN = re.compile(
    r"^\[(?P<component>[^\]]+)\]\s*[-:|]?\s*(?P<message>.*)$"
)

# Traceback / stack trace detection patterns.
_TRACEBACK_START_RE = re.compile(
    r"^(?:"
    r"Traceback \(most recent call last\):|"
    r"During handling of the above exception, another exception occurred:|"
    r"The above exception was the direct cause of the following exception:|"
    r"Caused by:\s+.*|"
    r"Stack trace:"
    r")$"
)
_TRACEBACK_FRAME_RE = re.compile(
    r"^\s+(?:File \".*\", line \d+|at\s+[\w.$<>]+\(.*\)|\.\.\.\s+\d+\s+more|[~^]+)"
)
_EXCEPTION_LINE_RE = re.compile(
    r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning|Fault|Failure)(?:\s*:.*)?$"
)


def _extract_timestamp(line: str) -> tuple[str | None, str | None, str]:
    """Extract a leading timestamp from a log line if present.

    Returns:
        Tuple of (timestamp, format_name, remaining_text).
    """
    for fmt_name, pattern in _TS_PATTERNS:
        match = pattern.match(line)
        if match:
            ts = match.groupdict().get("ts_b") or match.groupdict().get("ts")
            rest = (match.groupdict().get("rest") or "").strip()
            return ts, fmt_name, rest
    return None, None, line


def _normalize_component(value: str | None) -> str:
    """Clean up an extracted component name or fall back to 'Unknown'."""
    if not value:
        return "Unknown"
    cleaned = value.strip()
    return cleaned if cleaned else "Unknown"


def _normalize_level(value: str | None) -> str:
    """Uppercase a recognized log level or fall back to 'Unknown'."""
    if not value:
        return "Unknown"
    upper = value.strip().upper()
    return upper if upper in RECOGNIZED_LEVELS else "Unknown"


def parse_log_line(line: str) -> dict[str, Any]:
    """Parse a single log line into the standard schema dictionary.

    Missing timestamps are returned as ``None``. Missing levels or
    components are returned as ``"Unknown"``.
    """
    raw = line.rstrip("\r\n")
    stripped = raw.strip()

    if not stripped:
        return {
            "timestamp": None,
            "level": "Unknown",
            "component": "Unknown",
            "message": "",
            "raw_log": raw,
        }

    timestamp, ts_format, rest = _extract_timestamp(stripped)

    # Check structured body patterns first.
    for pattern in _BODY_PATTERNS:
        match = pattern.match(rest)
        if match:
            groups = match.groupdict()
            return {
                "timestamp": timestamp,
                "level": _normalize_level(groups.get("level")),
                "component": _normalize_component(groups.get("component")),
                "message": (groups.get("message") or "").strip(),
                "raw_log": raw,
            }

    # Check syslog host + process[pid]: message format when timestamp is syslog.
    if ts_format == "syslog":
        syslog_match = _SYSLOG_BODY_PATTERN.match(rest)
        if syslog_match:
            groups = syslog_match.groupdict()
            return {
                "timestamp": timestamp,
                "level": _normalize_level(groups.get("level")),
                "component": _normalize_component(groups.get("component")),
                "message": (groups.get("message") or "").strip(),
                "raw_log": raw,
            }

    # If a timestamp is present and followed by [component], extract component.
    if timestamp is not None:
        comp_match = _TS_COMPONENT_ONLY_PATTERN.match(rest)
        if comp_match:
            return {
                "timestamp": timestamp,
                "level": "Unknown",
                "component": _normalize_component(comp_match.group("component")),
                "message": (comp_match.group("message") or "").strip(),
                "raw_log": raw,
            }

    # Fallback: preserve the line safely without crashing.
    return {
        "timestamp": timestamp,
        "level": "Unknown",
        "component": "Unknown",
        "message": rest if timestamp is not None else stripped,
        "raw_log": raw,
    }


def _is_continuation_line(raw_line: str, in_traceback: bool) -> bool:
    """Determine whether a non-empty line belongs to the preceding log entry."""
    stripped = raw_line.strip()

    # A line with a recognized leading timestamp always starts a new entry.
    timestamp, _, _ = _extract_timestamp(stripped)
    if timestamp is not None:
        return False

    # Explicit traceback / exception chaining markers.
    if _TRACEBACK_START_RE.match(stripped):
        return True

    # Indented continuation lines (stack frames, SQL snippets, JSON payloads).
    if raw_line[0] in (" ", "\t"):
        return True

    # Exception line immediately following stack trace frames.
    if in_traceback:
        return True

    return False


def _update_traceback_state(raw_line: str, in_traceback: bool) -> bool:
    """Update whether the parser is currently inside a multiline stack trace."""
    stripped = raw_line.strip()
    if _TRACEBACK_START_RE.match(stripped):
        return True
    if _TRACEBACK_FRAME_RE.match(raw_line):
        return True
    if in_traceback and _EXCEPTION_LINE_RE.match(stripped):
        # Final exception line closes the current traceback block.
        return False
    return in_traceback


def parse_log_text(content: str) -> pd.DataFrame:
    """Parse raw multiline log text into a Pandas DataFrame.

    Output columns:
        ``timestamp | level | component | message | raw_log``
    """
    if not content or not content.strip():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    entries: list[dict[str, Any]] = []
    in_traceback = False
    allow_continuation = False

    for line in content.splitlines():
        raw_line = line.rstrip("\r\n")

        if not raw_line.strip():
            # Blank lines terminate continuation blocks so unrelated lines stay separate.
            in_traceback = False
            allow_continuation = False
            continue

        if allow_continuation and entries and _is_continuation_line(raw_line, in_traceback):
            current = entries[-1]
            if current["message"]:
                current["message"] = f"{current['message']}\n{raw_line}"
            else:
                current["message"] = raw_line
            current["raw_log"] = f"{current['raw_log']}\n{raw_line}"
            in_traceback = _update_traceback_state(raw_line, in_traceback)
            continue

        entry = parse_log_line(raw_line)
        entries.append(entry)
        allow_continuation = True
        in_traceback = _update_traceback_state(raw_line, False)

    return pd.DataFrame(entries, columns=OUTPUT_COLUMNS)


def _decode_bytes(data: bytes) -> str:
    """Decode log file bytes safely as UTF-8 with replacement for bad bytes."""
    return data.decode("utf-8", errors="replace")


def _read_source_text(file_source: LogSource) -> str:
    """Read log content from a path, bytes object, or file-like stream."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        return _decode_bytes(path.read_bytes())

    if isinstance(file_source, bytes):
        return _decode_bytes(file_source)

    if hasattr(file_source, "getvalue"):
        data = file_source.getvalue()
        return _decode_bytes(data) if isinstance(data, bytes) else str(data)

    if hasattr(file_source, "read"):
        if hasattr(file_source, "seek"):
            try:
                file_source.seek(0)
            except (OSError, io.UnsupportedOperation):
                pass
        data = file_source.read()
        return _decode_bytes(data) if isinstance(data, bytes) else str(data)

    raise TypeError(f"Unsupported log source type: {type(file_source).__name__}")


def parse_log_file(file_source: LogSource) -> pd.DataFrame:
    """Read and parse a single log file into a Pandas DataFrame.

    Args:
        file_source: File path (`str` or `Path`), raw `bytes`, or a file-like
            object (such as `io.BytesIO`, `io.StringIO`, or Streamlit's
            `UploadedFile`).

    Returns:
        DataFrame with columns ``timestamp``, ``level``, ``component``,
        ``message``, and ``raw_log``.
    """
    content = _read_source_text(file_source)
    return parse_log_text(content)


def parse_log_files(file_sources: Sequence[LogSource]) -> pd.DataFrame:
    """Parse multiple log files and return a single concatenated DataFrame."""
    frames = [parse_log_file(source) for source in file_sources]
    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.concat(non_empty, ignore_index=True)[OUTPUT_COLUMNS]


def get_log_summary(df: pd.DataFrame) -> dict[str, int]:
    """Compute severity counts from a parsed logs DataFrame.

    ``critical`` includes both ``CRITICAL`` and ``FATAL``.
    ``warning`` includes both ``WARNING`` and ``WARN``.
    """
    if df is None or df.empty or "level" not in df.columns:
        return {
            "total": 0,
            "error": 0,
            "critical": 0,
            "warning": 0,
            "info": 0,
            "debug": 0,
            "unknown": 0,
        }

    levels = df["level"].fillna("Unknown").astype(str).str.upper()
    return {
        "total": int(len(df)),
        "error": int((levels == "ERROR").sum()),
        "critical": int(levels.isin(["CRITICAL", "FATAL"]).sum()),
        "warning": int(levels.isin(["WARNING", "WARN"]).sum()),
        "info": int((levels == "INFO").sum()),
        "debug": int((levels == "DEBUG").sum()),
        "unknown": int((levels == "UNKNOWN").sum()),
    }
