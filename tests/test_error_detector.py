"""Automated tests for backend.error_detector."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from backend.error_detector import (
    INCIDENT_COLUMNS,
    SEVERITY_RULES,
    analyze_errors,
    build_error_signature,
    classify_severity,
    detect_and_group_errors,
    detect_error_category,
    generate_incident_id,
    get_incident_summary,
    normalize_error_message,
)
from backend.log_parser import OUTPUT_COLUMNS, parse_log_file, parse_log_files

SAMPLE_LOGS_DIR = Path(__file__).resolve().parent.parent / "sample_logs"


def _make_df(rows: list[tuple[str | None, str, str, str]]) -> pd.DataFrame:
    """Helper to build a Phase 2 schema DataFrame from (timestamp, level, component, message)."""
    records = [
        {
            "timestamp": ts,
            "level": level,
            "component": comp,
            "message": msg,
            "raw_log": f"{ts or ''} {level} [{comp}] {msg}".strip(),
        }
        for ts, level, comp, msg in rows
    ]
    return pd.DataFrame(records, columns=OUTPUT_COLUMNS)


class TestErrorDetection:
    """Tests for rule-based error detection and categorization."""

    @pytest.mark.parametrize(
        "level, message, expected_category",
        [
            ("ERROR", "Unable to connect to database host=db01", "Database Connection Failure"),
            ("ERROR", "Connection pool exhausted while acquiring client", "Connection Pool Exhaustion"),
            ("ERROR", "Upstream returned HTTP 500 Internal Server Error", "HTTP 5xx Failure"),
            ("ERROR", "Gateway responded with status=502 Bad Gateway", "HTTP 5xx Failure"),
            ("ERROR", "API returned HTTP 503 Service Unavailable", "HTTP 5xx Failure"),
            ("ERROR", "Upstream call failed with HTTP 504 Gateway Timeout", "HTTP 5xx Failure"),
            ("ERROR", "API request timed out after 5.0s calling billing", "Request Timeout"),
            ("ERROR", "Authentication failed for user usr_1042", "Authentication Failure"),
            (
                "ERROR",
                "Failed processing payload\nTraceback (most recent call last):\n  File \"a.py\", line 1\nValueError: bad int",
                "Python Exception",
            ),
            ("ERROR", "Job job_invoice_sync failed (run_id=run_2004)", "Scheduler/Batch Job Failure"),
            ("CRITICAL", "Unhandled exception in worker; circuit breaker opened", "Application Crash"),
            ("FATAL", "Entering read-only protection mode until WAL space is reclaimed", "Critical Infrastructure Failure"),
            ("WARNING", "Active connections reached 17/20 (85% utilization)", "Warning"),
            ("WARN", "Cache latency elevated above threshold", "Warning"),
            ("ERROR", "PDF rendering failed due to missing font asset", "Other Application Error"),
        ],
    )
    def test_detect_error_categories(
        self, level: str, message: str, expected_category: str
    ) -> None:
        assert detect_error_category(level, message) == expected_category

    def test_info_and_debug_ignored_by_default(self) -> None:
        assert detect_error_category("INFO", "Request timeout handler initialized") is None
        assert detect_error_category("DEBUG", "Simulated HTTP 500 test fixture loaded") is None

    def test_unknown_level_detected_only_on_specific_pattern(self) -> None:
        assert detect_error_category("Unknown", "Random heartbeat text ok") is None
        assert (
            detect_error_category("Unknown", "HTTP 503 Service Unavailable from proxy")
            == "HTTP 5xx Failure"
        )
        assert (
            detect_error_category("Unknown", "Unable to connect to database host=db03")
            == "Database Connection Failure"
        )


class TestSeverityClassification:
    """Tests ensuring accurate severity mapping and NOT classifying all ERRORs as Critical."""

    def test_critical_severities(self) -> None:
        assert (
            classify_severity("ERROR", "Database Connection Failure", "Database unavailable: primary down", 1)
            == "Critical"
        )
        assert (
            classify_severity("ERROR", "Connection Pool Exhaustion", "Connection pool exhausted", 1)
            == "Critical"
        )
        assert (
            classify_severity("CRITICAL", "Application Crash", "Application crashed unexpectedly", 1)
            == "Critical"
        )
        assert (
            classify_severity("FATAL", "Critical Infrastructure Failure", "No space left on device", 1)
            == "Critical"
        )

    def test_not_every_error_is_critical(self) -> None:
        assert (
            classify_severity("ERROR", "Authentication Failure", "Authentication failed for user usr_1", 1)
            == "Medium"
        )
        assert (
            classify_severity("ERROR", "Other Application Error", "PDF export failed", 1)
            == "Medium"
        )
        assert (
            classify_severity("ERROR", "Other Application Error", "Non-critical telemetry upload failed", 1)
            == "Low"
        )
        assert (
            classify_severity("ERROR", "HTTP 5xx Failure", "HTTP 503 Service Unavailable", 1)
            == "High"
        )

    def test_high_severities_and_repetition_escalation(self) -> None:
        # Isolated timeout / DB connection failure -> Medium
        assert (
            classify_severity("ERROR", "Request Timeout", "API request timed out", 1) == "Medium"
        )
        assert (
            classify_severity(
                "ERROR", "Database Connection Failure", "Unable to connect to database host=db01", 2
            )
            == "Medium"
        )
        # Repeated timeout / DB connection failure (>= 3) -> High
        assert (
            classify_severity("ERROR", "Request Timeout", "API request timed out", 3) == "High"
        )
        assert (
            classify_severity(
                "ERROR", "Database Connection Failure", "Unable to connect to database host=db01", 5
            )
            == "High"
        )
        # Important vs individual batch job failure
        assert (
            classify_severity("ERROR", "Scheduler/Batch Job Failure", "Job job_invoice_sync failed", 1)
            == "High"
        )
        assert (
            classify_severity("ERROR", "Scheduler/Batch Job Failure", "Job job_daily_cleanup failed", 1)
            == "Medium"
        )

    def test_low_severity_for_warnings_and_isolated_non_critical(self) -> None:
        assert classify_severity("WARNING", "Warning", "Disk usage at 80%", 1) == "Low"
        assert classify_severity("WARN", "Warning", "Slow response", 5) == "Low"
        assert (
            classify_severity(
                "ERROR", "Other Application Error", "Non-critical UI telemetry export failed", 1
            )
            == "Low"
        )

    def test_custom_severity_rules_are_respected(self) -> None:
        custom_rules = {
            **SEVERITY_RULES,
            "High": {
                **SEVERITY_RULES["High"],
                "repeat_threshold": 10,
            },
        }
        assert (
            classify_severity(
                "ERROR",
                "Request Timeout",
                "API request timed out",
                5,
                severity_rules=custom_rules,
            )
            == "Medium"
        )


class TestNormalization:
    """Tests for variable identifier normalization while keeping meaningful details."""

    def test_normalizes_hostnames(self) -> None:
        a = normalize_error_message("Unable to connect to database host=db01")
        b = normalize_error_message("Unable to connect to database host=db02")
        assert a == b
        assert "<HOST>" in a

    def test_normalizes_ips_uuids_req_tx_and_numeric_ids(self) -> None:
        msg1 = (
            "DB error host=db01 ip=10.20.1.5 tx_id=tx_1001 req_id=req_2002 "
            "uuid=550e8400-e29b-41d4-a716-446655440000 order_id=ORD-901 port=5432 duration=5.2s"
        )
        msg2 = (
            "DB error host=db09 ip=192.168.10.44 tx_id=tx_9999 req_id=req_8888 "
            "uuid=123e4567-e89b-12d3-a456-426614174000 order_id=ORD-456 port=5433 duration=12.8s"
        )
        norm1 = normalize_error_message(msg1)
        norm2 = normalize_error_message(msg2)
        assert norm1 == norm2
        for token in ("<HOST>", "<IP>", "<TX_ID>", "<REQ_ID>", "<UUID>", "<ID>", "<NUM>", "<DURATION>"):
            assert token in norm1
        # Key names themselves must not be mangled by prefixed ID regexes.
        assert "tx_id=<TX_ID>" in norm1
        assert "req_id=<REQ_ID>" in norm1

    def test_preserves_http_status_codes(self) -> None:
        n500 = normalize_error_message("Upstream /api/v1/orders returned HTTP 500 Internal Server Error")
        n502 = normalize_error_message("Upstream /api/v1/orders returned HTTP 502 Bad Gateway")
        n503 = normalize_error_message("Upstream /api/v1/orders returned HTTP 503 Service Unavailable")
        n504 = normalize_error_message("Upstream /api/v1/orders returned HTTP 504 Gateway Timeout")

        assert len({n500, n502, n503, n504}) == 4
        assert "500" in n500
        assert "502" in n502
        assert "503" in n503
        assert "504" in n504

    def test_preserves_exception_type_for_multiline_tracebacks(self) -> None:
        m1 = "Worker task failed\nTraceback (most recent call last):\n  File \"a.py\", line 1\nValueError: bad"
        m2 = "Worker task failed\nTraceback (most recent call last):\n  File \"b.py\", line 2\nKeyError: missing"
        assert normalize_error_message(m1) != normalize_error_message(m2)


class TestGroupingAndSeparation:
    """Tests for incident grouping, separation, counts, timestamps, and determinism."""

    def test_similar_database_errors_group_together(self) -> None:
        df = _make_df(
            [
                ("2026-12-20T08:01:00Z", "ERROR", "orders.db", "Unable to connect to database host=db01"),
                ("2026-12-20T08:02:00Z", "ERROR", "billing.db", "Unable to connect to database host=db02"),
                ("2026-12-20T08:03:00Z", "ERROR", "orders.db", "Unable to connect to database host=db03"),
            ]
        )
        incidents = detect_and_group_errors(df)

        assert list(incidents.columns) == INCIDENT_COLUMNS
        assert len(incidents) == 1
        row = incidents.iloc[0]
        assert row["error_category"] == "Database Connection Failure"
        assert row["severity"] == "High"  # Repeated (>= 3)
        assert row["occurrences"] == 3
        assert row["first_seen"] == "2026-12-20 08:01:00"
        assert row["last_seen"] == "2026-12-20 08:03:00"
        assert row["affected_components"] == ["billing.db", "orders.db"]
        assert len(row["sample_raw_logs"]) == 3

    def test_unrelated_errors_sharing_word_remain_separate(self) -> None:
        df = _make_df(
            [
                ("2026-12-20T08:00:00Z", "ERROR", "db.client", "Database connection failed host=db01"),
                ("2026-12-20T08:00:01Z", "ERROR", "pdf.service", "PDF invoice rendering failed"),
                ("2026-12-20T08:00:02Z", "ERROR", "email.service", "Email template compilation failed"),
                ("2026-12-20T08:00:03Z", "ERROR", "auth.service", "Authentication failed for user usr_1"),
                ("2026-12-20T08:00:04Z", "ERROR", "gateway", "HTTP 500 Internal Server Error on /api/orders"),
                ("2026-12-20T08:00:05Z", "ERROR", "gateway", "HTTP 503 Service Unavailable on /api/orders"),
            ]
        )
        incidents = detect_and_group_errors(df)
        assert len(incidents) == 6

    def test_unknown_generic_errors_kept_separate_across_components(self) -> None:
        df = _make_df(
            [
                ("2026-12-20T08:00:00Z", "ERROR", "svc.alpha", "Unexpected operation failure"),
                ("2026-12-20T08:00:01Z", "ERROR", "svc.beta", "Unexpected operation failure"),
                ("2026-12-20T08:00:02Z", "ERROR", "svc.alpha", "Totally unrelated glitch"),
            ]
        )
        incidents = detect_and_group_errors(df)
        assert len(incidents) == 3

    def test_first_and_last_seen_computed_chronologically_when_unsorted(self) -> None:
        df = _make_df(
            [
                ("2026-12-20 09:05:00,000", "ERROR", "api", "API request timed out request_id=req_2"),
                ("2026-12-20T09:01:00Z", "ERROR", "api", "API request timed out request_id=req_1"),
                ("2026/12/20 09:10:00", "ERROR", "api", "API request timed out request_id=req_3"),
            ]
        )
        incidents = detect_and_group_errors(df)
        assert len(incidents) == 1
        assert incidents.iloc[0]["first_seen"] == "2026-12-20 09:01:00"
        assert incidents.iloc[0]["last_seen"] == "2026-12-20 09:10:00"

    def test_deterministic_incident_id(self) -> None:
        sig1 = build_error_signature(
            "Database Connection Failure",
            "Unable to connect to database host=db01",
            "svc.a",
        )
        sig2 = build_error_signature(
            "Database Connection Failure",
            "Unable to connect to database host=db09",
            "svc.b",
        )
        assert sig1 == sig2
        assert generate_incident_id(sig1) == generate_incident_id(sig2)
        assert generate_incident_id(sig1).startswith("INC-")

    def test_500_similar_errors_produce_single_incident(self) -> None:
        base_time = datetime(2026, 12, 20, 10, 0, 0)
        rows = []
        for i in range(500):
            ts = (base_time + timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
            host = f"db{(i % 5) + 1:02d}"
            ip = f"10.0.{(i // 250) + 1}.{(i % 250) + 1}"
            msg = (
                f"Unable to connect to database host={host} ip={ip} "
                f"tx_id=tx_{10000 + i} req_id=req_{20000 + i} "
                f"uuid=550e8400-e29b-41d4-a716-{i:012d}"
            )
            rows.append((ts, "ERROR", "ledgersync.db", msg))

        df = _make_df(rows)
        incidents, detected = analyze_errors(df)

        assert len(detected) == 500
        assert len(incidents) == 1
        inc = incidents.iloc[0]
        assert inc["occurrences"] == 500
        assert inc["severity"] == "High"
        assert inc["error_category"] == "Database Connection Failure"
        assert inc["first_seen"] == "2026-12-20 10:00:00"
        assert inc["last_seen"] == "2026-12-20 10:08:19"
        assert len(inc["sample_raw_logs"]) == 5


class TestEmptyInputAndSummary:
    """Tests for empty inputs and summary metric calculations."""

    def test_empty_dataframe_and_none(self) -> None:
        empty_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        inc_empty = detect_and_group_errors(empty_df)
        inc_none = detect_and_group_errors(None)

        assert inc_empty.empty
        assert list(inc_empty.columns) == INCIDENT_COLUMNS
        assert inc_none.empty
        assert list(inc_none.columns) == INCIDENT_COLUMNS

        summary = get_incident_summary(inc_empty)
        assert summary == {
            "total_incidents": 0,
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "total_occurrences": 0,
        }

    def test_info_only_dataframe_produces_no_incidents(self) -> None:
        df = _make_df(
            [
                ("2026-12-20T08:00:00Z", "INFO", "app", "Server started cleanly"),
                ("2026-12-20T08:00:01Z", "DEBUG", "app", "Loaded configuration"),
            ]
        )
        incidents, detected = analyze_errors(df)
        assert incidents.empty
        assert detected.empty


class TestSampleLogsPhase3Integration:
    """Integration tests against the updated synthetic sample logs."""

    def test_database_sample_collapses_500_similar_errors(self) -> None:
        df = parse_log_file(SAMPLE_LOGS_DIR / "database.log")
        incidents = detect_and_group_errors(df)

        db_conn_incidents = incidents[
            incidents["error_category"] == "Database Connection Failure"
        ]
        assert len(db_conn_incidents) == 1
        assert int(db_conn_incidents.iloc[0]["occurrences"]) == 500
        assert db_conn_incidents.iloc[0]["severity"] == "High"

        pool_incidents = incidents[
            incidents["error_category"] == "Connection Pool Exhaustion"
        ]
        assert len(pool_incidents) == 1
        assert pool_incidents.iloc[0]["severity"] == "Critical"

    def test_all_sample_logs_end_to_end(self) -> None:
        paths = [
            SAMPLE_LOGS_DIR / "application.log",
            SAMPLE_LOGS_DIR / "database.log",
            SAMPLE_LOGS_DIR / "scheduler.log",
        ]
        df = parse_log_files(paths)
        incidents, detected = analyze_errors(df)
        summary = get_incident_summary(incidents)

        assert summary["total_incidents"] > 0
        assert summary["critical"] >= 1
        assert summary["high"] >= 1
        assert summary["medium"] >= 1
        assert summary["low"] >= 1
        assert summary["total_occurrences"] == len(detected)

        categories = set(incidents["error_category"].tolist())
        assert "Database Connection Failure" in categories
        assert "Connection Pool Exhaustion" in categories
        assert "HTTP 5xx Failure" in categories
        assert "Request Timeout" in categories
        assert "Authentication Failure" in categories
        assert "Scheduler/Batch Job Failure" in categories

        # Distinct HTTP 5xx errors (500, 502, 503, 504) must remain separate incidents.
        http_incidents = incidents[incidents["error_category"] == "HTTP 5xx Failure"]
        assert len(http_incidents) == 4
