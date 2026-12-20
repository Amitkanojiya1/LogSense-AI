"""Jira Cloud REST API v3 integration for LogSense AI.

Pure Python implementation (completely independent of Streamlit).
Supports:
- Safe environment configuration checks without exposing tokens
- Deterministic incident fingerprinting via ``logsense-sig-<hash>`` labels
- Two-layer duplicate detection:
  1. Exact open/closed fingerprint match (JQL label search)
  2. Fuzzy similarity match against recent open tickets (catches manual tickets)
- Race-condition guard before issue creation
- Regression linking (``Relates``) when recreating a previously resolved issue
- Occurrence comments on existing linked tickets
- Sanitized Atlassian Document Format (ADF) descriptions and comments
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests
from dotenv import load_dotenv

from backend.ai_analyzer import infer_application_name, sanitize_log_text

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_PATH = _PROJECT_ROOT / ".env"

DEFAULT_JIRA_ISSUE_TYPE: str = "Bug"
DEFAULT_TIMEOUT_SECONDS: float = 20.0
DEFAULT_SIMILARITY_THRESHOLD: float = 0.30
DEFAULT_MAX_SIMILAR_RESULTS: int = 5
DEFAULT_MAX_SEARCH_CANDIDATES: int = 30

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "your_jira_api_token_here",
        "your_api_token_here",
        "paste_your_copied_token_here",
        "your-email@example.com",
        "https://your-site.atlassian.net",
        "https://your-domain.atlassian.net",
        "changeme",
        "placeholder",
    }
)

_SEVERITY_TO_PRIORITY: dict[str, str] = {
    "critical": "Highest",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "while",
        "when",
        "error",
        "failed",
        "failure",
        "exception",
        "log",
        "logs",
        "unknown",
        "host",
        "port",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class JiraClientError(Exception):
    """Safe, user-facing exception raised on Jira configuration or API errors."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "api_error",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.status_code = status_code


@dataclass(frozen=True)
class JiraConfig:
    """Resolved Jira Cloud connection configuration."""

    base_url: str
    email: str
    api_token: str
    project_key: str
    issue_type: str = DEFAULT_JIRA_ISSUE_TYPE


@dataclass(frozen=True)
class JiraConfigStatus:
    """Safe configuration snapshot that never exposes API tokens."""

    configured: bool
    base_url: str = ""
    project_key: str = ""
    issue_type: str = DEFAULT_JIRA_ISSUE_TYPE
    reason: str = ""


def _load_env(env_path: str | Path | None = None) -> None:
    target = Path(env_path) if env_path is not None else _DEFAULT_ENV_PATH
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)
    else:
        load_dotenv(override=False)


def _normalize_base_url(value: str | None) -> str:
    if not value:
        return ""
    cleaned = value.strip().rstrip("/")
    # Accept a site root even if someone pasted a /jira/... path.
    jira_idx = cleaned.lower().find("/jira/")
    if jira_idx > 0:
        cleaned = cleaned[:jira_idx]
    return cleaned


def _is_non_placeholder(value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and stripped.lower() not in _PLACEHOLDER_VALUES


def _resolve_jira_config(
    *,
    base_url: str | None = None,
    email: str | None = None,
    api_token: str | None = None,
    project_key: str | None = None,
    issue_type: str | None = None,
    load_env: bool = True,
) -> JiraConfig | None:
    if load_env:
        _load_env()

    resolved_url = _normalize_base_url(base_url if base_url is not None else os.getenv("JIRA_BASE_URL"))
    resolved_email = (email if email is not None else os.getenv("JIRA_EMAIL") or "").strip()
    resolved_token = (api_token if api_token is not None else os.getenv("JIRA_API_TOKEN") or "").strip()
    resolved_project = (
        project_key if project_key is not None else os.getenv("JIRA_PROJECT_KEY") or ""
    ).strip().upper()
    resolved_issue_type = (
        issue_type if issue_type is not None else os.getenv("JIRA_ISSUE_TYPE") or DEFAULT_JIRA_ISSUE_TYPE
    ).strip() or DEFAULT_JIRA_ISSUE_TYPE

    if not all(
        [
            _is_non_placeholder(resolved_url),
            _is_non_placeholder(resolved_email),
            _is_non_placeholder(resolved_token),
            _is_non_placeholder(resolved_project),
        ]
    ):
        return None

    return JiraConfig(
        base_url=resolved_url,
        email=resolved_email,
        api_token=resolved_token,
        project_key=resolved_project,
        issue_type=resolved_issue_type,
    )


def get_jira_configuration_status(*, load_env: bool = True) -> JiraConfigStatus:
    """Return a safe Jira configuration snapshot without exposing credentials."""
    if load_env:
        _load_env()

    base_url = _normalize_base_url(os.getenv("JIRA_BASE_URL"))
    email = (os.getenv("JIRA_EMAIL") or "").strip()
    api_token = (os.getenv("JIRA_API_TOKEN") or "").strip()
    project_key = (os.getenv("JIRA_PROJECT_KEY") or "").strip().upper()
    issue_type = (os.getenv("JIRA_ISSUE_TYPE") or DEFAULT_JIRA_ISSUE_TYPE).strip() or DEFAULT_JIRA_ISSUE_TYPE

    missing: list[str] = []
    if not _is_non_placeholder(base_url):
        missing.append("JIRA_BASE_URL")
    if not _is_non_placeholder(email):
        missing.append("JIRA_EMAIL")
    if not _is_non_placeholder(api_token):
        missing.append("JIRA_API_TOKEN")
    if not _is_non_placeholder(project_key):
        missing.append("JIRA_PROJECT_KEY")

    if missing:
        return JiraConfigStatus(
            configured=False,
            base_url=base_url if _is_non_placeholder(base_url) else "",
            project_key=project_key if _is_non_placeholder(project_key) else "",
            issue_type=issue_type,
            reason=f"Missing Jira setting(s): {', '.join(missing)}.",
        )

    return JiraConfigStatus(
        configured=True,
        base_url=base_url,
        project_key=project_key,
        issue_type=issue_type,
    )


def _redact_token(text: str, token: str) -> str:
    if not text or not token:
        return text
    return text.replace(token, "[REDACTED]")


def _escape_jql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _slugify_label(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return cleaned or "unknown"


def compute_incident_fingerprint(incident: Mapping[str, Any] | None) -> str:
    """Return a stable Jira label fingerprint derived from the normalized incident signature."""
    if not incident or not isinstance(incident, Mapping):
        seed = "unknown"
    else:
        seed = (
            str(incident.get("signature") or "").strip()
            or str(incident.get("error_description") or "").strip()
            or str(incident.get("representative_message") or "").strip()
            or str(incident.get("error_category") or "").strip()
            or str(incident.get("incident_id") or "unknown").strip()
        )
    digest = hashlib.sha256(seed.lower().encode("utf-8")).hexdigest()[:12]
    return f"logsense-sig-{digest}"


def map_severity_to_priority(severity: str | None) -> str:
    """Map LogSense severity level to standard Jira Cloud priority name."""
    if not severity:
        return "Medium"
    return _SEVERITY_TO_PRIORITY.get(severity.strip().lower(), "Medium")


def build_jira_labels(
    incident: Mapping[str, Any],
    *,
    application_name: str | None = None,
) -> list[str]:
    """Build deterministic Jira labels for filtering and duplicate prevention."""
    app_label = application_name or infer_application_name(incident)
    labels = ["logsense-ai", compute_incident_fingerprint(incident)]
    slug = _slugify_label(app_label)
    if slug and slug != "unknown":
        labels.append(slug)
    return list(dict.fromkeys(labels))


def build_issue_summary(incident: Mapping[str, Any]) -> str:
    """Build a concise, sanitized Jira issue summary."""
    severity = str(incident.get("severity") or "Unknown").strip()
    category = str(incident.get("error_category") or "Log Error").strip()
    inc_id = str(incident.get("incident_id") or "").strip()
    occurrences = int(incident.get("occurrences") or 1)
    suffix = f" — {inc_id}" if inc_id else ""
    raw = f"[{severity}] {category}{suffix} (×{occurrences})"
    sanitized = sanitize_log_text(raw).replace("\n", " ").strip()
    return sanitized[:240]


def _adf_paragraph(text: str) -> dict[str, Any]:
    return {
        "type": "paragraph",
        "content": [{"type": "text", "text": text}],
    }


def _adf_heading(text: str, level: int = 3) -> dict[str, Any]:
    return {
        "type": "heading",
        "attrs": {"level": level},
        "content": [{"type": "text", "text": text}],
    }


def _adf_bullet_list(items: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "bulletList",
        "content": [
            {"type": "listItem", "content": [_adf_paragraph(item)]}
            for item in items
        ],
    }


def _adf_code_block(code: str) -> dict[str, Any]:
    return {
        "type": "codeBlock",
        "attrs": {"language": "text"},
        "content": [{"type": "text", "text": code}],
    }


def build_plain_description(
    incident: Mapping[str, Any],
    ai_analysis: Mapping[str, Any] | None = None,
) -> str:
    """Build a readable, sanitized plain-text description preview for the confirmation form."""
    app_name = (
        str(ai_analysis.get("application_name")).strip()
        if ai_analysis and ai_analysis.get("application_name")
        else ""
    )
    if not app_name or app_name.lower() == "unknown":
        app_name = infer_application_name(incident)

    start_time = (
        (ai_analysis or {}).get("issue_start_time")
        or incident.get("first_seen")
        or "Unknown"
    )
    last_time = (
        (ai_analysis or {}).get("last_event_time")
        or incident.get("last_seen")
        or "Unknown"
    )
    duration = (ai_analysis or {}).get("incident_duration") or "Unknown"
    impacted_users = (
        (ai_analysis or {}).get("impacted_users")
        or "Unknown — no user identifiers found in supplied logs"
    )
    services = (
        (ai_analysis or {}).get("affected_services")
        or incident.get("affected_components")
        or []
    )
    services_str = ", ".join(str(s) for s in services) if services else "Unknown"
    fingerprint = compute_incident_fingerprint(incident)
    rep_msg = sanitize_log_text(
        str(incident.get("representative_message") or incident.get("error_description") or "")
    ).strip()

    lines = [
        f"Incident ID: {incident.get('incident_id') or 'Unknown'}",
        f"Fingerprint: {fingerprint}",
        f"Severity: {incident.get('severity') or 'Unknown'}",
        f"Category: {incident.get('error_category') or 'Unknown'}",
        f"Occurrences: {int(incident.get('occurrences') or 1)}",
        f"Application Name: {app_name}",
        f"Issue Start Time: {start_time}",
        f"Last Event Time: {last_time}",
        f"Incident Duration: {duration}",
        f"Impacted Users: {impacted_users}",
        f"Affected Services: {services_str}",
        "",
    ]

    if ai_analysis:
        summary = sanitize_log_text(str(ai_analysis.get("incident_summary") or "")).strip()
        if summary:
            lines.extend(["AI Summary (Generated Hypothesis):", summary, ""])

        causes = ai_analysis.get("probable_root_causes") or []
        if causes:
            lines.append("Probable Root Causes:")
            for rc in causes:
                cause = sanitize_log_text(str(rc.get("cause") or "")).strip()
                if cause:
                    lines.append(f"- {cause}")
            lines.append("")

        actions = ai_analysis.get("recommended_actions") or []
        if actions:
            lines.append("Recommended Actions:")
            for act in actions:
                lines.append(f"- {sanitize_log_text(str(act)).strip()}")
            lines.append("")

        steps = ai_analysis.get("investigation_steps") or []
        if steps:
            lines.append("Investigation Steps:")
            for idx, step in enumerate(steps, start=1):
                lines.append(f"{idx}. {sanitize_log_text(str(step)).strip()}")
            lines.append("")

    if rep_msg:
        lines.extend(["Representative Error (Sanitized):", rep_msg[:1500]])

    return "\n".join(lines).strip()


def text_to_adf(text: str) -> dict[str, Any]:
    """Convert plain text into valid Atlassian Document Format (ADF)."""
    content: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        cleaned = block.strip()
        if not cleaned:
            continue
        lines = [line.rstrip() for line in cleaned.splitlines()]
        if all(line.startswith("- ") for line in lines):
            content.append(_adf_bullet_list([line[2:].strip() for line in lines]))
        else:
            content.append(_adf_paragraph("\n".join(lines)))

    if not content:
        content.append(_adf_paragraph("Created from LogSense AI."))

    return {"version": 1, "type": "doc", "content": content}


def build_adf_description(
    incident: Mapping[str, Any],
    ai_analysis: Mapping[str, Any] | None = None,
    *,
    custom_description: str | None = None,
) -> dict[str, Any]:
    """Build a structured ADF document for Jira Cloud issue creation."""
    if custom_description is not None and custom_description.strip():
        return text_to_adf(sanitize_log_text(custom_description))

    plain = build_plain_description(incident, ai_analysis)
    # Keep structured headings when using the default generated body.
    content: list[dict[str, Any]] = [_adf_heading("LogSense AI — Incident Report", level=2)]
    meta_lines = [line for line in plain.splitlines()[:11] if line.strip()]
    if meta_lines:
        content.append(_adf_bullet_list(meta_lines))

    if ai_analysis:
        summary = sanitize_log_text(str(ai_analysis.get("incident_summary") or "")).strip()
        if summary:
            content.append(_adf_heading("AI Summary (Hypotheses — Verify Before Action)"))
            content.append(_adf_paragraph(summary))

        causes = ai_analysis.get("probable_root_causes") or []
        if causes:
            cause_items = []
            for rc in causes:
                cause = sanitize_log_text(str(rc.get("cause") or "")).strip()
                reasoning = sanitize_log_text(str(rc.get("reasoning") or "")).strip()
                if cause:
                    cause_items.append(f"{cause} ({reasoning})" if reasoning else cause)
            if cause_items:
                content.append(_adf_heading("Probable Root Causes"))
                content.append(_adf_bullet_list(cause_items))

        actions = [
            sanitize_log_text(str(a)).strip()
            for a in (ai_analysis.get("recommended_actions") or [])
            if str(a).strip()
        ]
        if actions:
            content.append(_adf_heading("Recommended Actions"))
            content.append(_adf_bullet_list(actions))

        steps = [
            sanitize_log_text(str(s)).strip()
            for s in (ai_analysis.get("investigation_steps") or [])
            if str(s).strip()
        ]
        if steps:
            content.append(_adf_heading("Investigation Steps"))
            content.append(_adf_bullet_list(steps))

    rep_msg = sanitize_log_text(
        str(incident.get("representative_message") or incident.get("error_description") or "")
    ).strip()
    if rep_msg:
        content.append(_adf_heading("Representative Error (Sanitized)"))
        content.append(_adf_code_block(rep_msg[:1500]))

    return {"version": 1, "type": "doc", "content": content}


def _extract_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 3 and tok not in _STOP_WORDS
    }


def _compute_similarity(incident: Mapping[str, Any], issue_summary: str) -> float:
    """Compute a normalized similarity score in [0, 1] between an incident and a Jira summary."""
    incident_text = " ".join(
        [
            str(incident.get("error_category") or ""),
            str(incident.get("representative_message") or incident.get("error_description") or ""),
            " ".join(str(c) for c in (incident.get("affected_components") or [])),
        ]
    )
    inc_tokens = _extract_tokens(incident_text)
    issue_tokens = _extract_tokens(issue_summary)
    if not inc_tokens or not issue_tokens:
        return 0.0

    overlap = len(inc_tokens & issue_tokens)
    jaccard = overlap / len(inc_tokens | issue_tokens)
    coverage = overlap / len(issue_tokens)
    cat_ratio = SequenceMatcher(
        None,
        str(incident.get("error_category") or "").lower(),
        issue_summary.lower(),
    ).ratio()
    return round(min(1.0, max(jaccard, 0.55 * coverage + 0.45 * cat_ratio)), 2)


def _format_issue(raw: Mapping[str, Any], base_url: str, *, similarity: float | None = None) -> dict[str, Any]:
    key = str(raw.get("key") or "")
    fields = raw.get("fields") or {}
    status_obj = fields.get("status") or {}
    status_cat = (status_obj.get("statusCategory") or {}).get("name") or ""
    issue_dict: dict[str, Any] = {
        "key": key,
        "summary": str(fields.get("summary") or ""),
        "status": str(status_obj.get("name") or "Unknown"),
        "status_category": str(status_cat),
        "labels": list(fields.get("labels") or []),
        "url": f"{base_url}/browse/{key}" if key else base_url,
    }
    if similarity is not None:
        issue_dict["similarity"] = similarity
    return issue_dict


def _request_json(
    method: str,
    url: str,
    config: JiraConfig,
    *,
    json_body: dict[str, Any] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
) -> dict[str, Any]:
    requester = session if session is not None else requests
    try:
        response = requester.request(
            method=method,
            url=url,
            auth=(config.email, config.api_token),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json=json_body,
            timeout=timeout_seconds,
        )
    except requests.Timeout as exc:
        raise JiraClientError(
            "Jira API request timed out. Please retry.",
            error_type="timeout",
        ) from exc
    except requests.RequestException as exc:
        safe_msg = _redact_token(str(exc), config.api_token)
        raise JiraClientError(
            f"Unable to reach Jira Cloud: {safe_msg}",
            error_type="network_error",
        ) from exc

    status_code = int(getattr(response, "status_code", 0))
    if 200 <= status_code < 300:
        if status_code == 204 or not getattr(response, "text", "").strip():
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise JiraClientError(
                "Jira returned invalid JSON.",
                error_type="invalid_response",
                status_code=status_code,
            ) from exc

    detail = ""
    try:
        err_json = response.json()
        msgs = list(err_json.get("errorMessages") or [])
        field_errs = [f"{k}: {v}" for k, v in (err_json.get("errors") or {}).items()]
        detail = "; ".join(msgs + field_errs)
    except ValueError:
        detail = (getattr(response, "text", "") or "")[:300]

    detail = _redact_token(detail.strip(), config.api_token)

    if status_code in (401, 403):
        raise JiraClientError(
            "Jira authentication or permission failed. Verify JIRA_EMAIL, JIRA_API_TOKEN, "
            "and project permissions in .env.",
            error_type="authentication",
            status_code=status_code,
        )
    if status_code == 404:
        raise JiraClientError(
            f"Jira resource or project '{config.project_key}' not found. "
            f"Check JIRA_BASE_URL and JIRA_PROJECT_KEY.{f' ({detail})' if detail else ''}",
            error_type="not_found",
            status_code=status_code,
        )
    if status_code == 429:
        raise JiraClientError(
            "Jira API rate limit exceeded. Please wait and retry.",
            error_type="rate_limit",
            status_code=status_code,
        )

    suffix = f": {detail}" if detail else ""
    raise JiraClientError(
        f"Jira API error (HTTP {status_code}){suffix}",
        error_type="api_error",
        status_code=status_code,
    )


def _search_jql(
    jql: str,
    config: JiraConfig,
    *,
    max_results: int = DEFAULT_MAX_SEARCH_CANDIDATES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
) -> list[dict[str, Any]]:
    url = f"{config.base_url}/rest/api/3/search/jql"
    body = {
        "jql": jql,
        "maxResults": max_results,
        "fields": ["summary", "status", "labels"],
    }
    data = _request_json(
        "POST",
        url,
        config,
        json_body=body,
        timeout_seconds=timeout_seconds,
        session=session,
    )
    return list(data.get("issues") or [])


def find_similar_issues(
    incident: Mapping[str, Any],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    max_similar: int = DEFAULT_MAX_SIMILAR_RESULTS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
    load_env: bool = True,
) -> dict[str, Any]:
    """Run two-layer duplicate detection against Jira Cloud.

    Returns a dictionary containing:
    - ``fingerprint``: deterministic ``logsense-sig-<hash>`` label
    - ``exact_open_match``: first open issue with the exact fingerprint label (or ``None``)
    - ``exact_closed_matches``: resolved/done issues with the exact fingerprint label
    - ``similar_open_matches``: top fuzzy-matched open issues (catches manually raised tickets)
    """
    config = _resolve_jira_config(load_env=load_env)
    if config is None:
        status = get_jira_configuration_status(load_env=load_env)
        raise JiraClientError(status.reason, error_type="configuration")

    fingerprint = compute_incident_fingerprint(incident)
    proj = _escape_jql_string(config.project_key)
    fp_escaped = _escape_jql_string(fingerprint)

    # Layer 1: Exact fingerprint label lookup (open and closed).
    exact_raw = _search_jql(
        f'project = "{proj}" AND labels = "{fp_escaped}" ORDER BY updated DESC',
        config,
        max_results=10,
        timeout_seconds=timeout_seconds,
        session=session,
    )

    exact_open_match: dict[str, Any] | None = None
    exact_closed_matches: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for raw in exact_raw:
        formatted = _format_issue(raw, config.base_url, similarity=1.0)
        seen_keys.add(formatted["key"])
        if formatted["status_category"].lower() == "done":
            exact_closed_matches.append(formatted)
        elif exact_open_match is None:
            exact_open_match = formatted

    # Layer 2: Fuzzy match against recent open tickets in the project.
    similar_open_matches: list[dict[str, Any]] = []
    if exact_open_match is None:
        recent_open = _search_jql(
            f'project = "{proj}" AND statusCategory != Done ORDER BY updated DESC',
            config,
            max_results=DEFAULT_MAX_SEARCH_CANDIDATES,
            timeout_seconds=timeout_seconds,
            session=session,
        )
        scored: list[dict[str, Any]] = []
        for raw in recent_open:
            key = str(raw.get("key") or "")
            if key in seen_keys:
                continue
            summary = str((raw.get("fields") or {}).get("summary") or "")
            score = _compute_similarity(incident, summary)
            if score >= similarity_threshold:
                scored.append(_format_issue(raw, config.base_url, similarity=score))

        scored.sort(key=lambda item: float(item.get("similarity") or 0.0), reverse=True)
        similar_open_matches = scored[:max_similar]

    return {
        "fingerprint": fingerprint,
        "exact_open_match": exact_open_match,
        "exact_closed_matches": exact_closed_matches,
        "similar_open_matches": similar_open_matches,
    }


def find_issues_by_fingerprints(
    incidents: Sequence[Mapping[str, Any]] | None,
    *,
    chunk_size: int = 50,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
    load_env: bool = True,
) -> dict[str, dict[str, Any]]:
    """Batch-lookup existing Jira tickets matching any incident fingerprint.

    Returns a mapping of ``{incident_id: formatted_issue}`` using one JQL call
    per ``chunk_size`` unique fingerprints. Open issues are always preferred over
    Done/resolved issues when both share the same fingerprint.
    """
    if not incidents:
        return {}

    config = _resolve_jira_config(load_env=load_env)
    if config is None:
        status = get_jira_configuration_status(load_env=load_env)
        raise JiraClientError(status.reason, error_type="configuration")

    fp_to_ids: dict[str, list[str]] = {}
    for inc in incidents:
        if not isinstance(inc, Mapping):
            continue
        inc_id = str(inc.get("incident_id") or "").strip()
        if not inc_id:
            continue
        fp = compute_incident_fingerprint(inc)
        fp_to_ids.setdefault(fp, []).append(inc_id)

    if not fp_to_ids:
        return {}

    proj = _escape_jql_string(config.project_key)
    all_fps = list(fp_to_ids.keys())
    step = max(1, int(chunk_size))

    best_by_fp: dict[str, dict[str, Any]] = {}
    for start in range(0, len(all_fps), step):
        chunk = all_fps[start : start + step]
        labels_csv = ", ".join(f'"{_escape_jql_string(fp)}"' for fp in chunk)
        jql = f'project = "{proj}" AND labels in ({labels_csv}) ORDER BY updated DESC'
        raw_issues = _search_jql(
            jql,
            config,
            max_results=100,
            timeout_seconds=timeout_seconds,
            session=session,
        )

        for raw in raw_issues:
            formatted = _format_issue(raw, config.base_url, similarity=1.0)
            is_done = formatted["status_category"].lower() == "done"
            for label in formatted.get("labels") or []:
                if label not in fp_to_ids:
                    continue
                existing = best_by_fp.get(label)
                if existing is None:
                    best_by_fp[label] = {
                        **formatted,
                        "linked_via": "auto_matched_closed" if is_done else "auto_matched",
                    }
                elif existing["status_category"].lower() == "done" and not is_done:
                    # Prefer an open issue over a resolved one for the same signature.
                    best_by_fp[label] = {
                        **formatted,
                        "linked_via": "auto_matched",
                    }

    matched_by_id: dict[str, dict[str, Any]] = {}
    for fp, issue in best_by_fp.items():
        for inc_id in fp_to_ids.get(fp, ()):
            matched_by_id[inc_id] = dict(issue)
    return matched_by_id


def _link_related_issues(
    new_issue_key: str,
    related_issue_key: str,
    config: JiraConfig,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
) -> None:
    """Best-effort creation of a 'Relates' link between a new regression issue and a closed issue."""
    url = f"{config.base_url}/rest/api/3/issueLink"
    body = {
        "type": {"name": "Relates"},
        "inwardIssue": {"key": new_issue_key},
        "outwardIssue": {"key": related_issue_key},
    }
    try:
        _request_json(
            "POST",
            url,
            config,
            json_body=body,
            timeout_seconds=timeout_seconds,
            session=session,
        )
    except JiraClientError:
        # Linking is best-effort; never fail the already-created Jira issue.
        return


def create_jira_issue(
    incident: Mapping[str, Any],
    ai_analysis: Mapping[str, Any] | None = None,
    *,
    summary: str | None = None,
    description_text: str | None = None,
    issue_type: str | None = None,
    priority: str | None = None,
    project_key: str | None = None,
    relates_to_key: str | None = None,
    force_create: bool = False,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
    load_env: bool = True,
) -> dict[str, Any]:
    """Create a Jira Cloud issue with duplicate-prevention fingerprint labeling.

    If an open issue with the exact incident fingerprint already exists and
    ``force_create`` is False, returns that existing issue with
    ``created=False, duplicate_found=True`` instead of creating a duplicate.
    """
    config = _resolve_jira_config(
        project_key=project_key,
        issue_type=issue_type,
        load_env=load_env,
    )
    if config is None:
        status = get_jira_configuration_status(load_env=load_env)
        raise JiraClientError(status.reason, error_type="configuration")

    # Race-condition guard: re-check exact open fingerprint right before creation.
    if not force_create:
        matches = find_similar_issues(
            incident,
            timeout_seconds=timeout_seconds,
            session=session,
            load_env=load_env,
        )
        if matches["exact_open_match"] is not None:
            existing = matches["exact_open_match"]
            return {
                "created": False,
                "duplicate_found": True,
                "issue": existing,
            }

    app_name = (
        str(ai_analysis.get("application_name")).strip()
        if ai_analysis and ai_analysis.get("application_name")
        else None
    )
    if not app_name or app_name.lower() == "unknown":
        app_name = infer_application_name(incident)

    issue_summary = sanitize_log_text((summary or build_issue_summary(incident)).strip())[:250]
    issue_priority = (priority or map_severity_to_priority(str(incident.get("severity") or ""))).strip()
    labels = build_jira_labels(incident, application_name=app_name)
    adf_description = build_adf_description(
        incident,
        ai_analysis,
        custom_description=description_text,
    )

    fields: dict[str, Any] = {
        "project": {"key": config.project_key},
        "issuetype": {"name": config.issue_type},
        "summary": issue_summary,
        "description": adf_description,
        "labels": labels,
    }
    if issue_priority:
        fields["priority"] = {"name": issue_priority}

    url = f"{config.base_url}/rest/api/3/issue"
    try:
        data = _request_json(
            "POST",
            url,
            config,
            json_body={"fields": fields},
            timeout_seconds=timeout_seconds,
            session=session,
        )
    except JiraClientError as exc:
        # Some team-managed Kanban boards omit Priority on the Create screen.
        if exc.status_code == 400 and "priority" in exc.message.lower() and "priority" in fields:
            fields_without_priority = {k: v for k, v in fields.items() if k != "priority"}
            data = _request_json(
                "POST",
                url,
                config,
                json_body={"fields": fields_without_priority},
                timeout_seconds=timeout_seconds,
                session=session,
            )
        else:
            raise

    issue_key = str(data.get("key") or "")
    if relates_to_key and issue_key:
        _link_related_issues(
            issue_key,
            relates_to_key,
            config,
            timeout_seconds=timeout_seconds,
            session=session,
        )

    return {
        "created": True,
        "duplicate_found": False,
        "issue": {
            "key": issue_key,
            "summary": issue_summary,
            "status": "Open",
            "status_category": "To Do",
            "labels": labels,
            "url": f"{config.base_url}/browse/{issue_key}" if issue_key else config.base_url,
        },
    }


def add_occurrence_comment(
    issue_key: str,
    incident: Mapping[str, Any],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    session: Any | None = None,
    load_env: bool = True,
) -> dict[str, Any]:
    """Append a sanitized occurrence update comment to an existing Jira issue."""
    config = _resolve_jira_config(load_env=load_env)
    if config is None:
        status = get_jira_configuration_status(load_env=load_env)
        raise JiraClientError(status.reason, error_type="configuration")

    clean_key = issue_key.strip().upper()
    if not clean_key:
        raise JiraClientError("A valid Jira issue key is required.", error_type="invalid_input")

    occurrences = int(incident.get("occurrences") or 1)
    first_seen = str(incident.get("first_seen") or "Unknown")
    last_seen = str(incident.get("last_seen") or "Unknown")
    components = ", ".join(str(c) for c in (incident.get("affected_components") or [])) or "Unknown"
    rep_msg = sanitize_log_text(
        str(incident.get("representative_message") or incident.get("error_description") or "")
    ).strip()[:1000]

    lines = [
        f"LogSense AI detected this error again ({incident.get('incident_id') or 'Unknown'}).",
        f"- Occurrences: {occurrences}",
        f"- Window: {first_seen} → {last_seen}",
        f"- Affected Components: {components}",
    ]
    if rep_msg:
        lines.append(f"- Representative Error: {rep_msg}")

    url = f"{config.base_url}/rest/api/3/issue/{clean_key}/comment"
    body = {"body": text_to_adf("\n".join(lines))}
    data = _request_json(
        "POST",
        url,
        config,
        json_body=body,
        timeout_seconds=timeout_seconds,
        session=session,
    )
    return {
        "issue_key": clean_key,
        "comment_id": str(data.get("id") or ""),
        "url": f"{config.base_url}/browse/{clean_key}",
    }
