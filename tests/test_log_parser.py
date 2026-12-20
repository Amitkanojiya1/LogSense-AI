"""Automated tests for backend.log_parser."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from backend.log_parser import (
    OUTPUT_COLUMNS,
    get_log_summary,
    parse_log_file,
    parse_log_files,
    parse_log_line,
    parse_log_text,
)

SAMPLE_LOGS_DIR = Path(__file__).resolve().parent.parent / "sample_logs"


class TestNormalLogParsing:
    """Tests for standard structured log formats and output schema."""

    def test_standard_bracketed_component(self) -> None:
        line = "2026-12-20 10:15:30,123 INFO [cartflow.auth] User usr_101 logged in"
        df = parse_log_text(line)

        assert list(df.columns) == OUTPUT_COLUMNS
        assert len(df) == 1
        row = df.iloc[0]
        assert row["timestamp"] == "2026-12-20 10:15:30,123"
        assert row["level"] == "INFO"
        assert row["component"] == "cartflow.auth"
        assert row["message"] == "User usr_101 logged in"
        assert row["raw_log"] == line

    def test_dash_delimited_python_format(self) -> None:
        line = "2026-12-20 10:15:30.456 - app.orders - ERROR - Failed to save order ORD-77"
        parsed = parse_log_line(line)

        assert parsed["timestamp"] == "2026-12-20 10:15:30.456"
        assert parsed["level"] == "ERROR"
        assert parsed["component"] == "app.orders"
        assert parsed["message"] == "Failed to save order ORD-77"
        assert parsed["raw_log"] == line

    def test_pipe_delimited_format(self) -> None:
        line = "2026-12-20 10:15:30 | WARNING | db.pool | Connection pool near limit"
        parsed = parse_log_line(line)

        assert parsed["timestamp"] == "2026-12-20 10:15:30"
        assert parsed["level"] == "WARNING"
        assert parsed["component"] == "db.pool"
        assert parsed["message"] == "Connection pool near limit"
        assert parsed["raw_log"] == line

    def test_level_without_component_uses_unknown(self) -> None:
        line = "2026-12-20 10:15:30 ERROR Failed to connect to gateway"
        parsed = parse_log_line(line)

        assert parsed["timestamp"] == "2026-12-20 10:15:30"
        assert parsed["level"] == "ERROR"
        assert parsed["component"] == "Unknown"
        assert parsed["message"] == "Failed to connect to gateway"
        assert parsed["raw_log"] == line

    def test_colon_delimited_logger_preserves_message_colons(self) -> None:
        line = "2026-12-20T10:15:30Z ERROR ledgersync.tx: Deadlock: lock lk_12 held by tx_9"
        parsed = parse_log_line(line)

        assert parsed["timestamp"] == "2026-12-20T10:15:30Z"
        assert parsed["level"] == "ERROR"
        assert parsed["component"] == "ledgersync.tx"
        assert parsed["message"] == "Deadlock: lock lk_12 held by tx_9"


class TestTimestampFormats:
    """Tests for multiple common timestamp formats."""

    @pytest.mark.parametrize(
        "line, expected_ts, expected_level, expected_component",
        [
            (
                "2026-12-20T10:15:30Z INFO app.api: Server ready",
                "2026-12-20T10:15:30Z",
                "INFO",
                "app.api",
            ),
            (
                "2026-12-20T10:15:30.987+05:30 DEBUG [app.cache] Cache hit",
                "2026-12-20T10:15:30.987+05:30",
                "DEBUG",
                "app.cache",
            ),
            (
                "2026-12-20 10:15:30,001 WARN scheduler.jobs Delayed tick",
                "2026-12-20 10:15:30,001",
                "WARN",
                "scheduler.jobs",
            ),
            (
                "2026/12/20 10:15:30 WARNING [worker.pool] Queue backlog high",
                "2026/12/20 10:15:30",
                "WARNING",
                "worker.pool",
            ),
            (
                "[2026-12-20 10:15:30] [CRITICAL] [db.wal] Volume full",
                "2026-12-20 10:15:30",
                "CRITICAL",
                "db.wal",
            ),
            (
                "[20/Dec/2026:10:15:30 +0000] INFO gateway.http GET /health 200",
                "20/Dec/2026:10:15:30 +0000",
                "INFO",
                "gateway.http",
            ),
            (
                "Dec 20 10:15:30 web-01 nginx[4120]: ERROR Upstream timed out",
                "Dec 20 10:15:30",
                "ERROR",
                "nginx",
            ),
        ],
    )
    def test_various_timestamps(
        self,
        line: str,
        expected_ts: str,
        expected_level: str,
        expected_component: str,
    ) -> None:
        parsed = parse_log_line(line)
        assert parsed["timestamp"] == expected_ts
        assert parsed["level"] == expected_level
        assert parsed["component"] == expected_component
        assert parsed["raw_log"] == line


class TestUnknownFormats:
    """Tests ensuring unrecognized lines never crash and preserve raw_log."""

    def test_plain_unstructured_line(self) -> None:
        line = "random unstructured log line without metadata"
        df = parse_log_text(line)

        assert len(df) == 1
        row = df.iloc[0]
        assert row["timestamp"] is None
        assert row["level"] == "Unknown"
        assert row["component"] == "Unknown"
        assert row["message"] == line
        assert row["raw_log"] == line

    def test_word_error_in_prose_is_not_misclassified(self) -> None:
        line = "The operator mentioned an error happened earlier today."
        parsed = parse_log_line(line)

        assert parsed["timestamp"] is None
        assert parsed["level"] == "Unknown"
        assert parsed["component"] == "Unknown"
        assert parsed["raw_log"] == line

    def test_timestamp_only_without_level_or_component(self) -> None:
        line = "2026-12-20 10:15:30 Heartbeat ok"
        parsed = parse_log_line(line)

        assert parsed["timestamp"] == "2026-12-20 10:15:30"
        assert parsed["level"] == "Unknown"
        assert parsed["component"] == "Unknown"
        assert parsed["message"] == "Heartbeat ok"
        assert parsed["raw_log"] == line

    def test_non_utf8_bytes_do_not_crash(self) -> None:
        raw_bytes = b"2026-12-20 10:15:30 INFO [app] Valid prefix \xff\xfe tail\n"
        df = parse_log_file(raw_bytes)

        assert len(df) == 1
        assert df.iloc[0]["level"] == "INFO"
        assert df.iloc[0]["component"] == "app"


class TestMultilineStackTraces:
    """Tests for attaching stack trace continuation lines to preceding entries."""

    def test_python_traceback_attaches_to_preceding_entry(self) -> None:
        log_text = "\n".join(
            [
                "2026-12-20 08:04:19,642 ERROR [cartflow.payments] Payment failed",
                "Traceback (most recent call last):",
                '  File "/opt/cartflow/payments.py", line 64, in authorize',
                '    raise TimeoutError("Gateway timeout")',
                "TimeoutError: Gateway timeout",
                "2026-12-20 08:04:20,011 INFO [cartflow.payments] Retry scheduled",
            ]
        )

        df = parse_log_text(log_text)
        assert len(df) == 2

        first = df.iloc[0]
        assert first["level"] == "ERROR"
        assert first["component"] == "cartflow.payments"
        assert "Traceback (most recent call last):" in first["message"]
        assert "TimeoutError: Gateway timeout" in first["message"]
        assert "Traceback (most recent call last):" in first["raw_log"]
        assert "TimeoutError: Gateway timeout" in first["raw_log"]

        second = df.iloc[1]
        assert second["level"] == "INFO"
        assert second["message"] == "Retry scheduled"

    def test_chained_python_traceback_stays_attached(self) -> None:
        log_text = "\n".join(
            [
                "[2026/12/20 08:04:00] [ERROR] [pulsecron.jobs] Job failed",
                "Traceback (most recent call last):",
                '  File "/opt/job.py", line 10, in fetch',
                '    raise ConnectionError("Refused")',
                "ConnectionError: Refused",
                "During handling of the above exception, another exception occurred:",
                "Traceback (most recent call last):",
                '  File "/opt/runner.py", line 20, in run',
                '    raise RuntimeError("Aborted")',
                "RuntimeError: Aborted",
                "Unrelated trailing line",
            ]
        )

        df = parse_log_text(log_text)
        assert len(df) == 2
        assert "ConnectionError: Refused" in df.iloc[0]["raw_log"]
        assert "RuntimeError: Aborted" in df.iloc[0]["raw_log"]
        assert df.iloc[1]["level"] == "Unknown"
        assert df.iloc[1]["message"] == "Unrelated trailing line"

    def test_indented_continuation_attaches(self) -> None:
        log_text = "\n".join(
            [
                "2026-12-20 09:00:00 ERROR [db.query] Query execution failed",
                "    SELECT * FROM orders",
                "    WHERE status = 'PENDING'",
                "2026-12-20 09:00:01 INFO [db.query] Recovery started",
            ]
        )

        df = parse_log_text(log_text)
        assert len(df) == 2
        assert "SELECT * FROM orders" in df.iloc[0]["message"]
        assert "WHERE status = 'PENDING'" in df.iloc[0]["raw_log"]


class TestEmptyFilesAndInputs:
    """Tests for empty strings, whitespace-only inputs, and empty files."""

    def test_empty_string_returns_empty_dataframe_with_schema(self) -> None:
        df = parse_log_text("")
        assert isinstance(df, pd.DataFrame)
        assert df.empty
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_whitespace_only_text_returns_empty_dataframe(self) -> None:
        df = parse_log_text("   \n\t\n  \r\n")
        assert df.empty
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_empty_file_on_disk(self, tmp_path: Path) -> None:
        empty_file = tmp_path / "empty.log"
        empty_file.write_text("", encoding="utf-8")

        df = parse_log_file(empty_file)
        assert df.empty
        assert list(df.columns) == OUTPUT_COLUMNS

    def test_empty_bytes_io(self) -> None:
        df = parse_log_file(io.BytesIO(b""))
        assert df.empty
        assert list(df.columns) == OUTPUT_COLUMNS


class TestMultipleLogLevelsAndSummary:
    """Tests for all recognized severity levels and summary metrics."""

    def test_all_recognized_levels(self) -> None:
        log_text = "\n".join(
            [
                "2026-12-20 10:00:00 DEBUG [app] debug msg",
                "2026-12-20 10:00:01 INFO [app] info msg",
                "2026-12-20 10:00:02 WARN [app] warn msg",
                "2026-12-20 10:00:03 WARNING [app] warning msg",
                "2026-12-20 10:00:04 ERROR [app] error msg",
                "2026-12-20 10:00:05 CRITICAL [app] critical msg",
                "2026-12-20 10:00:06 FATAL [app] fatal msg",
                "unstructured line",
            ]
        )

        df = parse_log_text(log_text)
        assert list(df["level"]) == [
            "DEBUG",
            "INFO",
            "WARN",
            "WARNING",
            "ERROR",
            "CRITICAL",
            "FATAL",
            "Unknown",
        ]

        summary = get_log_summary(df)
        assert summary == {
            "total": 8,
            "error": 1,
            "critical": 2,
            "warning": 2,
            "info": 1,
            "debug": 1,
            "unknown": 1,
        }

    def test_multiple_files_including_txt_extension(self, tmp_path: Path) -> None:
        file_one = tmp_path / "one.log"
        file_two = tmp_path / "two.txt"
        file_one.write_text("2026-12-20 10:00:00 INFO [svc.a] Started\n", encoding="utf-8")
        file_two.write_text("2026-12-20 10:00:01 ERROR [svc.b] Crashed\n", encoding="utf-8")

        df = parse_log_files([file_one, file_two])
        assert list(df.columns) == OUTPUT_COLUMNS
        assert len(df) == 2
        assert list(df["level"]) == ["INFO", "ERROR"]

    def test_case_insensitive_level_normalized_uppercase(self) -> None:
        parsed = parse_log_line("2026-12-20 10:00:00 error [app.api] Lowercase level")
        assert parsed["level"] == "ERROR"


class TestSampleLogsIntegration:
    """Integration tests verifying the generated sample_logs/ files."""

    @pytest.mark.parametrize(
        "filename",
        ["application.log", "database.log", "scheduler.log"],
    )
    def test_sample_log_parses_cleanly(self, filename: str) -> None:
        path = SAMPLE_LOGS_DIR / filename
        assert path.exists(), f"Missing sample log: {path}"

        df = parse_log_file(path)
        assert list(df.columns) == OUTPUT_COLUMNS
        assert not df.empty

        summary = get_log_summary(df)
        assert summary["info"] >= 1
        assert summary["warning"] >= 1
        assert summary["error"] >= 1
        assert summary["critical"] >= 1
        assert any("Traceback (most recent call last):" in raw for raw in df["raw_log"])
        assert "Unknown" not in set(df["level"])
