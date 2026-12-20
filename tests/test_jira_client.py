"""Unit tests for backend.jira_client (all HTTP calls are mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from backend.jira_client import (
    JiraClientError,
    add_occurrence_comment,
    build_adf_description,
    build_issue_summary,
    build_jira_labels,
    build_plain_description,
    compute_incident_fingerprint,
    create_jira_issue,
    find_issues_by_fingerprints,
    find_similar_issues,
    get_jira_configuration_status,
    map_severity_to_priority,
)


def _sample_incident() -> dict:
    return {
        "incident_id": "INC-79B44432",
        "signature": "Database Connection Failure|*|unable to connect to database host=<HOST>",
        "error_category": "Database Connection Failure",
        "severity": "High",
        "first_seen": "2026-12-20 08:00:00",
        "last_seen": "2026-12-20 08:15:00",
        "occurrences": 500,
        "representative_message": "Unable to connect to database host=db01 api_key=AIzaSySecretToken1234567890",
        "error_description": "Unable to connect to database host=db01",
        "affected_components": ["db-client", "orders-api"],
    }


def _sample_ai_analysis() -> dict:
    return {
        "incident_summary": "500 database connection failures occurred across db-client and orders-api.",
        "issue_start_time": "2026-12-20 08:00:00",
        "last_event_time": "2026-12-20 08:15:00",
        "incident_duration": "15 minutes",
        "impacted_users": "Unknown — no user identifiers present",
        "affected_services": ["db-client", "orders-api"],
        "application_name": "Database",
        "probable_root_causes": [
            {"cause": "Database host unreachable", "reasoning": "Connection refused on port 5432"}
        ],
        "recommended_actions": ["Verify database listener status"],
        "investigation_steps": ["Check DB server logs"],
    }


def _set_jira_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JIRA_BASE_URL", "https://example.atlassian.net/jira/software/projects/LS/boards/1")
    monkeypatch.setenv("JIRA_EMAIL", "dev@example.com")
    monkeypatch.setenv("JIRA_API_TOKEN", "SUPER_SECRET_JIRA_TOKEN_123")
    monkeypatch.setenv("JIRA_PROJECT_KEY", "ls")
    monkeypatch.setenv("JIRA_ISSUE_TYPE", "Bug")


def _mock_response(status_code: int, json_data: dict | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text or ("" if json_data is None else "{}")
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


class TestConfiguration:
    def test_missing_env_reports_missing_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in ("JIRA_BASE_URL", "JIRA_EMAIL", "JIRA_API_TOKEN", "JIRA_PROJECT_KEY"):
            monkeypatch.delenv(key, raising=False)
        status = get_jira_configuration_status(load_env=False)
        assert status.configured is False
        assert "JIRA_API_TOKEN" in status.reason
        assert "JIRA_PROJECT_KEY" in status.reason

    def test_valid_env_normalizes_url_and_hides_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        status = get_jira_configuration_status(load_env=False)
        assert status.configured is True
        assert status.base_url == "https://example.atlassian.net"
        assert status.project_key == "LS"
        assert "SUPER_SECRET_JIRA_TOKEN_123" not in repr(status)


class TestFormattingAndSanitization:
    def test_fingerprint_is_deterministic_and_normalized(self) -> None:
        inc1 = _sample_incident()
        inc2 = {**_sample_incident(), "incident_id": "INC-OTHER", "occurrences": 3}
        assert compute_incident_fingerprint(inc1) == compute_incident_fingerprint(inc2)
        assert compute_incident_fingerprint(inc1).startswith("logsense-sig-")

    def test_labels_and_priority_mapping(self) -> None:
        labels = build_jira_labels(_sample_incident(), application_name="Database")
        assert "logsense-ai" in labels
        assert "database" in labels
        assert any(lbl.startswith("logsense-sig-") for lbl in labels)
        assert map_severity_to_priority("Critical") == "Highest"
        assert map_severity_to_priority("High") == "High"
        assert map_severity_to_priority("Low") == "Low"

    def test_descriptions_sanitize_secrets(self) -> None:
        inc = _sample_incident()
        summary = build_issue_summary(inc)
        plain = build_plain_description(inc, _sample_ai_analysis())
        adf = build_adf_description(inc, _sample_ai_analysis())
        assert "Database Connection Failure" in summary
        assert "AIzaSySecretToken1234567890" not in plain
        assert "AIzaSySecretToken1234567890" not in str(adf)
        assert adf["type"] == "doc"


class TestDuplicateDetection:
    def test_layer1_exact_open_match_skips_fuzzy_search(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        fp = compute_incident_fingerprint(_sample_incident())
        session = MagicMock()
        session.request.return_value = _mock_response(
            200,
            {
                "issues": [
                    {
                        "key": "LS-12",
                        "fields": {
                            "summary": "[High] Database Connection Failure",
                            "status": {"name": "In Progress", "statusCategory": {"name": "In Progress"}},
                            "labels": ["logsense-ai", fp],
                        },
                    }
                ]
            },
        )
        result = find_similar_issues(_sample_incident(), session=session, load_env=False)
        assert result["exact_open_match"]["key"] == "LS-12"
        assert result["similar_open_matches"] == []
        assert session.request.call_count == 1

    def test_layer1_closed_and_layer2_fuzzy_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        fp = compute_incident_fingerprint(_sample_incident())
        session = MagicMock()
        session.request.side_effect = [
            _mock_response(
                200,
                {
                    "issues": [
                        {
                            "key": "LS-5",
                            "fields": {
                                "summary": "Old DB failure",
                                "status": {"name": "Done", "statusCategory": {"name": "Done"}},
                                "labels": [fp],
                            },
                        }
                    ]
                },
            ),
            _mock_response(
                200,
                {
                    "issues": [
                        {
                            "key": "LS-19",
                            "fields": {
                                "summary": "Database connection failure in orders-api",
                                "status": {"name": "To Do", "statusCategory": {"name": "To Do"}},
                                "labels": [],
                            },
                        },
                        {
                            "key": "LS-20",
                            "fields": {
                                "summary": "Update homepage footer color",
                                "status": {"name": "To Do", "statusCategory": {"name": "To Do"}},
                                "labels": [],
                            },
                        },
                    ]
                },
            ),
        ]
        result = find_similar_issues(_sample_incident(), session=session, load_env=False)
        assert result["exact_open_match"] is None
        assert [c["key"] for c in result["exact_closed_matches"]] == ["LS-5"]
        assert [s["key"] for s in result["similar_open_matches"]] == ["LS-19"]


class TestBatchFingerprintLookup:
    def test_empty_incidents_returns_empty_without_http(self) -> None:
        session = MagicMock()
        assert find_issues_by_fingerprints([], session=session, load_env=False) == {}
        assert session.request.call_count == 0

    def test_matches_multiple_and_prefers_open_over_done(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_jira_env(monkeypatch)
        inc_db = _sample_incident()
        inc_app = {
            **_sample_incident(),
            "incident_id": "INC-APP001",
            "signature": "Application Crash|*|unhandled crash",
            "error_category": "Application Crash",
        }
        fp_db = compute_incident_fingerprint(inc_db)
        fp_app = compute_incident_fingerprint(inc_app)

        session = MagicMock()
        session.request.return_value = _mock_response(
            200,
            {
                "issues": [
                    {
                        "key": "LS-1",
                        "fields": {
                            "summary": "Closed DB ticket",
                            "status": {"name": "Done", "statusCategory": {"name": "Done"}},
                            "labels": ["logsense-ai", fp_db],
                        },
                    },
                    {
                        "key": "LS-42",
                        "fields": {
                            "summary": "Open DB ticket",
                            "status": {"name": "In Progress", "statusCategory": {"name": "In Progress"}},
                            "labels": ["logsense-ai", fp_db],
                        },
                    },
                    {
                        "key": "LS-9",
                        "fields": {
                            "summary": "Closed App crash",
                            "status": {"name": "Done", "statusCategory": {"name": "Done"}},
                            "labels": ["logsense-ai", fp_app],
                        },
                    },
                ]
            },
        )
        matched = find_issues_by_fingerprints([inc_db, inc_app], session=session, load_env=False)
        assert session.request.call_count == 1
        assert matched["INC-79B44432"]["key"] == "LS-42"
        assert matched["INC-79B44432"]["linked_via"] == "auto_matched"
        assert matched["INC-APP001"]["key"] == "LS-9"
        assert matched["INC-APP001"]["linked_via"] == "auto_matched_closed"

    def test_chunks_large_fingerprint_batches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        incidents = [
            {
                "incident_id": f"INC-{i}",
                "signature": f"sig-{i}",
                "error_category": "Other Application Error",
            }
            for i in range(5)
        ]
        session = MagicMock()
        session.request.return_value = _mock_response(200, {"issues": []})
        matched = find_issues_by_fingerprints(
            incidents,
            chunk_size=2,
            session=session,
            load_env=False,
        )
        assert matched == {}
        assert session.request.call_count == 3


class TestCreateAndComment:
    def test_create_issue_race_guard_returns_existing_duplicate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_jira_env(monkeypatch)
        session = MagicMock()
        session.request.return_value = _mock_response(
            200,
            {
                "issues": [
                    {
                        "key": "LS-77",
                        "fields": {
                            "summary": "[High] Database Connection Failure",
                            "status": {"name": "To Do", "statusCategory": {"name": "To Do"}},
                            "labels": [],
                        },
                    }
                ]
            },
        )
        outcome = create_jira_issue(
            _sample_incident(),
            _sample_ai_analysis(),
            session=session,
            load_env=False,
        )
        assert outcome["created"] is False
        assert outcome["duplicate_found"] is True
        assert outcome["issue"]["key"] == "LS-77"
        assert session.request.call_count == 1

    def test_create_issue_retries_without_priority_and_links_regression(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_jira_env(monkeypatch)
        session = MagicMock()
        session.request.side_effect = [
            _mock_response(200, {"issues": []}),  # Layer 1
            _mock_response(200, {"issues": []}),  # Layer 2
            _mock_response(
                400,
                {"errors": {"priority": "Field 'priority' cannot be set."}},
            ),
            _mock_response(201, {"key": "LS-88"}),
            _mock_response(201, {}),  # Relates issueLink
        ]
        outcome = create_jira_issue(
            _sample_incident(),
            _sample_ai_analysis(),
            relates_to_key="LS-5",
            session=session,
            load_env=False,
        )
        assert outcome["created"] is True
        assert outcome["issue"]["key"] == "LS-88"
        assert outcome["issue"]["url"] == "https://example.atlassian.net/browse/LS-88"
        # Retry call must omit priority
        retry_json = session.request.call_args_list[3].kwargs["json"]
        assert "priority" not in retry_json["fields"]
        # Regression link call made
        assert session.request.call_args_list[4].kwargs["url"].endswith("/rest/api/3/issueLink")

    def test_add_occurrence_comment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        session = MagicMock()
        session.request.return_value = _mock_response(201, {"id": "10042"})
        res = add_occurrence_comment("ls-12", _sample_incident(), session=session, load_env=False)
        assert res["issue_key"] == "LS-12"
        assert res["comment_id"] == "10042"
        assert session.request.call_args.kwargs["url"].endswith("/rest/api/3/issue/LS-12/comment")

    def test_network_error_redacts_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_jira_env(monkeypatch)
        session = MagicMock()
        session.request.side_effect = requests.ConnectionError(
            "Failed with token=SUPER_SECRET_JIRA_TOKEN_123"
        )
        with pytest.raises(JiraClientError) as exc_info:
            find_similar_issues(_sample_incident(), session=session, load_env=False)
        assert "SUPER_SECRET_JIRA_TOKEN_123" not in exc_info.value.message
        assert "[REDACTED]" in exc_info.value.message
