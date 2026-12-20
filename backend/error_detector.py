"""Rule-based error detection, normalization, and incident grouping for LogSense AI.

Pure Python and Pandas implementation (completely independent of Streamlit).
Consumes the Phase 2 parsed log DataFrame with schema:
    timestamp | level | component | message | raw_log
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

INCIDENT_COLUMNS: list[str] = [
    "incident_id",
    "signature",
    "error_category",
    "severity",
    "first_seen",
    "last_seen",
    "occurrences",
    "representative_message",
    "error_description",
    "affected_components",
    "sample_raw_logs",
    "levels",
]

DETECTED_ERROR_COLUMNS: list[str] = [
    "timestamp",
    "parsed_timestamp",
    "level",
    "component",
    "message",
    "raw_log",
    "error_category",
    "normalized_message",
    "signature",
    "incident_id",
    "severity",
]

SEVERITY_ORDER: tuple[str, ...] = ("Critical", "High", "Medium", "Low")
SEVERITY_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SEVERITY_ORDER)}

ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL", "FATAL"})
WARNING_LEVELS: frozenset[str] = frozenset({"WARNING", "WARN"})

DEFAULT_MAX_SAMPLE_LOGS: int = 5
DEFAULT_REPEAT_THRESHOLD: int = 3

# ---------------------------------------------------------------------------
# Configurable error detection rules (ordered from most specific to general)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectionRule:
    """Configurable keyword and regex rule for classifying an error entry."""

    name: str
    category: str
    patterns: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    priority: int = 100

    def compile(self) -> tuple[re.Pattern[str], ...]:
        """Compile regex patterns with case-insensitive matching."""
        return tuple(re.compile(p, re.IGNORECASE) for p in self.patterns)


DETECTION_RULES: tuple[DetectionRule, ...] = (
    DetectionRule(
        name="connection_pool_exhaustion",
        category="Connection Pool Exhaustion",
        priority=10,
        patterns=(
            r"connection\s+pool\s+(?:exhausted|full|depleted|starved|saturated)",
            r"no\s+available\s+connections?\s+in\s+(?:the\s+)?pool",
            r"max(?:imum)?\s+connections?\s+(?:reached|exceeded|limit)",
            r"timeout\s+waiting\s+for\s+(?:a\s+)?connection\s+from\s+(?:the\s+)?pool",
            r"queuepool\s+limit\s+of\s+size",
        ),
        keywords=(
            "pool exhausted",
            "too many clients already",
            "remaining connection slots are reserved",
        ),
    ),
    DetectionRule(
        name="critical_infrastructure_failure",
        category="Critical Infrastructure Failure",
        priority=15,
        patterns=(
            r"wal\s+volume\s+.*(?:full|9\d%|100%|exhausted)",
            r"(?:disk|volume|storage|filesystem)\s+.*(?:full|no\s+space\s+left|exhausted|9[5-9]%|100%)",
            r"no\s+space\s+left\s+on\s+device",
            r"out\s+of\s+memory|oom[-\s]?killer|memoryerror",
            r"entering\s+read-only\s+protection\s+mode",
            r"missed\s+\d+\s+consecutive\s+heartbeats.*offline",
            r"node\s+.*(?:offline|unreachable|down)",
            r"cluster\s+(?:quorum\s+lost|unavailable|failed)",
        ),
        keywords=(
            "read-only protection mode",
            "kernel panic",
            "infrastructure failure",
        ),
    ),
    DetectionRule(
        name="application_crash",
        category="Application Crash",
        priority=20,
        patterns=(
            r"application\s+(?:crash(?:ed)?|terminated\s+unexpectedly|aborted)",
            r"unhandled\s+exception",
            r"fatal\s+(?:error|crash|exception|signal)",
            r"segmentation\s+fault|sigsegv|sigkill|sigabrt",
            r"process\s+(?:exited|crashed)\s+with\s+(?:code|status)\s+[1-9]\d*",
            r"circuit\s+breaker\s+opened",
        ),
        keywords=(
            "application crashed",
            "fatal crash",
            "system exit",
        ),
    ),
    DetectionRule(
        name="http_5xx_failure",
        category="HTTP 5xx Failure",
        priority=25,
        patterns=(
            r"\bhttp(?:/\d(?:\.\d)?)?\s+50[0234]\b",
            r"\bstatus(?:_code)?\s*[=:]\s*50[0234]\b",
            r"\bresponse\s+(?:code\s+)?50[0234]\b",
            r"\b500\s+internal\s+server\s+error\b",
            r"\b502\s+bad\s+gateway\b",
            r"\b503\s+service\s+unavailable\b",
            r"\b504\s+gateway\s+time-?out\b",
        ),
        keywords=(
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "internal server error",
        ),
    ),
    DetectionRule(
        name="database_connection_failure",
        category="Database Connection Failure",
        priority=30,
        patterns=(
            r"(?:unable|failed|cannot|could\s+not)\s+to\s+connect\s+to\s+(?:the\s+)?(?:database|db|postgres(?:ql)?|mysql|mariadb|oracle|sql\s*server|replica|primary)",
            r"(?:database|db|postgres(?:ql)?|mysql)\s+(?:connection\s+(?:failed|refused|lost|reset|closed|error|timed?\s*out)|unavailable|unreachable|down)",
            r"connection\s+(?:refused|lost|reset)\s+(?:to|by)\s+(?:database|db|postgres|mysql|host\s*[=:]\s*db)",
            r"operationalerror.*(?:connect|database|server\s+closed|connection\s+refused)",
            r"lost\s+connection\s+to\s+(?:mysql|postgres|database|db)",
        ),
        keywords=(
            "database unavailable",
            "db connection failed",
            "database connection error",
            "database connection refused",
        ),
    ),
    DetectionRule(
        name="authentication_failure",
        category="Authentication Failure",
        priority=35,
        patterns=(
            r"authentication\s+(?:failed|error|denied|rejected)",
            r"(?<!payment\s)authorization\s+(?:failed|error|denied|rejected)",
            r"\bauth\s+(?:failed|error|denied|rejected)",
            r"invalid\s+(?:credentials?|token|jwt|api\s*key|password|signature|session)",
            r"(?:expired|missing|revoked)\s+(?:token|jwt|credentials?|session)",
            r"unauthorized\s+access|access\s+denied|permission\s+denied",
            r"\blogin\s+failed\b",
            r"\bhttp(?:/\d(?:\.\d)?)?\s+40[13]\b|\bstatus(?:_code)?\s*[=:]\s*40[13]\b",
        ),
        keywords=(
            "authentication failed",
            "invalid credentials",
            "unauthorized",
            "login failed",
        ),
    ),
    DetectionRule(
        name="scheduler_batch_job_failure",
        category="Scheduler/Batch Job Failure",
        priority=40,
        patterns=(
            r"\b(?:job|batch(?:\s+job)?|cron(?:\s+job)?|scheduled\s+task|task)\s+[\w.-]+\s+failed\b",
            r"\b(?:scheduler|cron|batch)\s+(?:job\s+)?(?:failure|failed|error|aborted)\b",
            r"\baborting\s+job_[\w.-]+",
            r"\bjob\s+(?:run|execution)\s+failed\b",
            r"\bmissed\s+scheduled\s+(?:run|execution)\b",
        ),
        keywords=(
            "batch job failed",
            "scheduler failure",
            "cron failure",
        ),
    ),
    DetectionRule(
        name="request_timeout",
        category="Request Timeout",
        priority=45,
        patterns=(
            r"request\s+timed?\s*out",
            r"read\s+timed?\s*out",
            r"connect(?:ion)?\s+timed?\s*out",
            r"upstream\s+(?:request\s+)?timed?\s*out",
            r"api\s+(?:call|request)?\s*timed?\s*out",
            r"timed?\s*out\s+after\s+\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds?)",
            r"\btimeouterror\b",
            r"\breadtimeout\b|\bconnecttimeout\b",
        ),
        keywords=(
            "request timeout",
            "read timeout",
            "gateway timed out",
            "socket timeout",
        ),
    ),
    DetectionRule(
        name="python_exception",
        category="Python Exception",
        priority=50,
        patterns=(
            r"traceback\s+\(most\s+recent\s+call\s+last\):",
            r"\b[A-Za-z_][\w.]*(?:Error|Exception)\s*:",
        ),
        keywords=(
            "valueerror",
            "typeerror",
            "keyerror",
            "attributeerror",
            "indexerror",
            "runtimeerror",
            "zerodivisionerror",
            "importerror",
            "modulenotfounderror",
            "filenotfounderror",
        ),
    ),
)

_COMPILED_DETECTION_RULES: tuple[tuple[DetectionRule, tuple[re.Pattern[str], ...]], ...] = tuple(
    (rule, rule.compile())
    for rule in sorted(DETECTION_RULES, key=lambda r: r.priority)
)

# Categories whose specific normalized pattern is reliable enough to group
# across multiple components (e.g. "Unable to connect to database host=<HOST>").
# Generic / unknown categories include the component name to avoid false grouping.
CROSS_COMPONENT_CATEGORIES: frozenset[str] = frozenset(
    {
        "Connection Pool Exhaustion",
        "Critical Infrastructure Failure",
        "Application Crash",
        "HTTP 5xx Failure",
        "Database Connection Failure",
        "Authentication Failure",
        "Scheduler/Batch Job Failure",
        "Request Timeout",
        "Python Exception",
    }
)

# ---------------------------------------------------------------------------
# Separate, easily maintainable severity classification rules
# ---------------------------------------------------------------------------

SEVERITY_RULES: dict[str, dict[str, Any]] = {
    "Critical": {
        "categories": (
            "Connection Pool Exhaustion",
            "Application Crash",
            "Critical Infrastructure Failure",
        ),
        "levels": ("CRITICAL", "FATAL"),
        "patterns": (
            r"database\s+(?:is\s+)?unavailable",
            r"primary\s+(?:database|db)\s+(?:is\s+)?down",
            r"database\s+unreachable",
            r"connection\s+pool\s+exhausted",
            r"application\s+crash(?:ed)?",
            r"unhandled\s+exception",
            r"out\s+of\s+memory|oom[-\s]?killer",
            r"entering\s+read-only\s+protection\s+mode",
            r"no\s+space\s+left\s+on\s+device",
            r"missed\s+\d+\s+consecutive\s+heartbeats",
            r"circuit\s+breaker\s+opened",
        ),
    },
    "High": {
        "categories": (
            "HTTP 5xx Failure",
        ),
        "repeated_categories": (
            "Request Timeout",
            "Database Connection Failure",
        ),
        "repeat_threshold": DEFAULT_REPEAT_THRESHOLD,
        "important_job_patterns": (
            r"(?:^|[^A-Za-z0-9])(?:invoice|billing|payroll|settlement|ledger|reconciliation|payment|payout|backup|etl|compliance|audit)(?:$|[^A-Za-z0-9])",
        ),
        "patterns": (
            r"\bhttp(?:/\d(?:\.\d)?)?\s+50[0234]\b",
            r"\b50[0234]\s+(?:internal\s+server\s+error|bad\s+gateway|service\s+unavailable|gateway\s+time-?out)\b",
        ),
    },
    "Medium": {
        "categories": (
            "Authentication Failure",
            "Scheduler/Batch Job Failure",
            "Request Timeout",
            "Database Connection Failure",
            "Python Exception",
            "Other Application Error",
            "Unknown Error",
        ),
    },
    "Low": {
        "categories": (
            "Warning",
        ),
        "levels": ("WARNING", "WARN"),
        "isolated_non_critical_patterns": (
            r"\bnon[-\s]?critical\b",
            r"\brecoverable\b",
            r"\bminor\s+error\b",
            r"\btelemetry\b",
            r"\bdeprecated\b",
            r"\boptional\s+feature\b",
            r"\bcache\s+miss\b",
            r"\bretry\s+scheduled\b",
            r"\bcosmetic\b",
        ),
    },
}

_EXCEPTION_LINE_RE = re.compile(
    r"^\s*([A-Za-z_][\w.]*(?:Error|Exception|Fault|Failure))(?:\s*:\s*(.*))?$"
)
_HTTP_STATUS_PROTECT_RE = re.compile(
    r"\b(http(?:/\d(?:\.\d)?)?\s+|status(?:_code)?\s*[=:]\s*|response\s+(?:code\s+)?)(50[0234]|40[134])\b",
    re.IGNORECASE,
)
_HTTP_STATUS_PHRASE_PROTECT_RE = re.compile(
    r"\b(500\s+internal\s+server\s+error|502\s+bad\s+gateway|503\s+service\s+unavailable|504\s+gateway\s+time-?out)\b",
    re.IGNORECASE,
)

# Timestamp parsing helpers
_CLF_TS_RE = re.compile(r"^\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?$")
_SYSLOG_TS_RE = re.compile(r"^[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}$")

# Normalization regexes (applied in careful order)
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
_IPV6_RE = re.compile(r"\b(?:[0-9a-f]{1,4}:){2,7}[0-9a-f]{1,4}\b", re.IGNORECASE)
_KV_HOST_RE = re.compile(
    r"\b(host|hostname|server|node|replica|instance)\s*([=:])\s*([A-Za-z0-9][A-Za-z0-9._-]*)",
    re.IGNORECASE,
)
_PREP_HOST_RE = re.compile(
    r"\b(on\s+(?:host|node|server|replica))\s+([A-Za-z0-9][A-Za-z0-9._-]*)",
    re.IGNORECASE,
)
_KV_REQ_ID_RE = re.compile(
    r"\b(x-request-id|request[_-]?id|req[_-]?id|correlation[_-]?id|trace[_-]?id)\s*([=:])\s*([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_KV_TX_ID_RE = re.compile(
    r"\b(transaction[_-]?id|txn[_-]?id|tx[_-]?id)\s*([=:])\s*([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_KV_GENERIC_ID_RE = re.compile(
    r"\b(run[_-]?id|session[_-]?id|user[_-]?id|order[_-]?id|batch[_-]?id|account[_-]?id|acct[_-]?id|id|ref)\s*([=:]|\s+)\s*([A-Za-z0-9][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)",
    re.IGNORECASE,
)
_PREFIXED_REQ_ID_RE = re.compile(
    r"\breq[_-](?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b", re.IGNORECASE
)
_PREFIXED_TX_ID_RE = re.compile(
    r"\b(?:tx|txn)[_-](?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b", re.IGNORECASE
)
_PREFIXED_ENTITY_ID_RE = re.compile(
    r"\b(?:usr|ses|ord|acct|run|batch|notif|lk|nwp|evt|msg|inv|pay|reqsrc)[_-](?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b",
    re.IGNORECASE,
)
_NODE_HOSTNAME_RE = re.compile(
    r"\b(?:[a-z]+-)*(?:db|web|app|api|worker|cache|redis|kafka|broker|proxy|gateway|node|replica|pod|srv|host)[-_]?\d+(?:[a-z0-9.-]*)?\b",
    re.IGNORECASE,
)
_FQDN_RE = re.compile(
    r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)+\.(?:internal|local|lan|svc|cluster|com|net|org|io|dev|prod)\b",
    re.IGNORECASE,
)
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_WAL_POS_RE = re.compile(r"\b\d+/[0-9A-F]{4,}\b")
_URL_ID_SEGMENT_RE = re.compile(r"(/)(?:\d+|<UUID>)(?=/|$|\s|\?)", re.IGNORECASE)
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(ms|sec|seconds?|s|min|minutes?)\b", re.IGNORECASE)
_PORT_RE = re.compile(r"\b(port)\s*([=:]|\s+)\s*\d{2,5}\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _extract_headline_and_exception(message: str) -> tuple[str, str | None]:
    """Extract the primary message line and final exception line if multiline."""
    if not message:
        return "", None

    lines = [line.strip() for line in str(message).splitlines() if line.strip()]
    if not lines:
        return "", None

    headline = lines[0]
    exception_line: str | None = None
    if len(lines) > 1:
        for line in reversed(lines[1:]):
            if _EXCEPTION_LINE_RE.match(line):
                exception_line = line
                break
    return headline, exception_line


def _clean_representative_message(message: str) -> str:
    """Return a concise, human-readable representative error message."""
    headline, exception_line = _extract_headline_and_exception(message)
    if not headline:
        return "Unknown error"
    if exception_line and exception_line not in headline:
        return f"{headline} ({exception_line})"
    return headline


def normalize_error_message(message: str) -> str:
    """Normalize variable identifiers while preserving meaningful error details.

    Standardizes UUIDs, IP addresses, hostnames, request/transaction/entity IDs,
    durations, ports, and numeric identifiers, while preserving HTTP status codes
    (e.g., 500, 502, 503, 504, 401, 403), route paths, and exception types.
    """
    if not message:
        return ""

    headline, exception_line = _extract_headline_and_exception(message)
    text = headline
    if exception_line:
        exc_match = _EXCEPTION_LINE_RE.match(exception_line)
        exc_name = exc_match.group(1) if exc_match else exception_line
        if exc_name.lower() not in headline.lower():
            text = f"{headline} | {exc_name}"

    # Temporarily protect HTTP status codes so numeric normalization doesn't erase them.
    protected: dict[str, str] = {}

    def _protect(match: re.Match[str]) -> str:
        token = f"__HTTP_PROTECTED_{len(protected)}__"
        protected[token] = match.group(0).lower()
        return token

    text = _HTTP_STATUS_PHRASE_PROTECT_RE.sub(_protect, text)
    text = _HTTP_STATUS_PROTECT_RE.sub(_protect, text)

    # Replace UUIDs, IPs, and key-value / prefixed identifiers.
    text = _UUID_RE.sub("<UUID>", text)
    text = _IPV4_RE.sub("<IP>", text)
    text = _IPV6_RE.sub("<IP>", text)
    text = _KV_HOST_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<HOST>", text)
    text = _PREP_HOST_RE.sub(lambda m: f"{m.group(1)} <HOST>", text)
    text = _KV_REQ_ID_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<REQ_ID>", text)
    text = _KV_TX_ID_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<TX_ID>", text)
    text = _KV_GENERIC_ID_RE.sub(
        lambda m: f"{m.group(1)}{' ' if m.group(2).isspace() else m.group(2)}<ID>",
        text,
    )
    text = _PREFIXED_REQ_ID_RE.sub("<REQ_ID>", text)
    text = _PREFIXED_TX_ID_RE.sub("<TX_ID>", text)
    text = _PREFIXED_ENTITY_ID_RE.sub("<ID>", text)

    # Standardize standalone hostnames, FQDNs, hex pointers, WAL offsets, and URL numeric IDs.
    text = _FQDN_RE.sub("<HOST>", text)
    text = _NODE_HOSTNAME_RE.sub("<HOST>", text)
    text = _HEX_ADDR_RE.sub("<HEX>", text)
    text = _WAL_POS_RE.sub("<WAL_POS>", text)
    text = _URL_ID_SEGMENT_RE.sub(r"\1<NUM>", text)

    # Standardize ports, durations, and remaining numeric identifiers.
    text = _PORT_RE.sub(
        lambda m: f"{m.group(1)}{' ' if m.group(2).isspace() else m.group(2)}<NUM>",
        text,
    )
    text = _DURATION_RE.sub("<DURATION>", text)
    text = _NUMBER_RE.sub("<NUM>", text)

    # Restore protected HTTP status codes and normalize casing / whitespace.
    text = text.lower()
    for token, original in protected.items():
        text = text.replace(token.lower(), original)

    # Normalize placeholder casing consistently.
    for placeholder in (
        "<uuid>",
        "<ip>",
        "<host>",
        "<req_id>",
        "<tx_id>",
        "<id>",
        "<hex>",
        "<wal_pos>",
        "<num>",
        "<duration>",
    ):
        text = text.replace(placeholder, placeholder.upper())

    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _matches_rule(
    rule: DetectionRule,
    compiled_patterns: tuple[re.Pattern[str], ...],
    text: str,
    text_lower: str,
) -> bool:
    """Return True if any compiled regex or keyword in rule matches the text."""
    for pattern in compiled_patterns:
        if pattern.search(text):
            return True
    for keyword in rule.keywords:
        if keyword.lower() in text_lower:
            return True
    return False


def _match_specific_rule(headline: str, full_message: str) -> str | None:
    """Match the most specific detection rule against headline, then full message."""
    headline_lower = headline.lower()
    for rule, patterns in _COMPILED_DETECTION_RULES:
        if _matches_rule(rule, patterns, headline, headline_lower):
            return rule.category

    if full_message and full_message != headline:
        full_lower = full_message.lower()
        for rule, patterns in _COMPILED_DETECTION_RULES:
            if _matches_rule(rule, patterns, full_message, full_lower):
                return rule.category

    return None


def detect_error_category(
    level: str,
    message: str,
    component: str = "Unknown",
    *,
    include_warnings: bool = True,
    include_info_pattern_matches: bool = False,
) -> str | None:
    """Classify a parsed log entry into an error category, or None if not an error.

    - ``ERROR``, ``CRITICAL``, ``FATAL`` entries are always detected.
    - ``WARNING`` / ``WARN`` entries are detected when ``include_warnings`` is True.
    - ``Unknown`` entries are detected only if they match a specific error rule.
    - ``INFO`` / ``DEBUG`` entries are ignored by default to avoid false positives.
    """
    norm_level = (level or "Unknown").strip().upper()
    msg = str(message or "").strip()
    headline, exception_line = _extract_headline_and_exception(msg)
    search_text = headline if not exception_line else f"{headline} {exception_line}"

    # Ignore INFO and DEBUG by default so informational prose doesn't create false incidents.
    if norm_level in ("INFO", "DEBUG") and not include_info_pattern_matches:
        return None

    # Handle WARNING / WARN carefully: don't over-escalate routine threshold warnings.
    if norm_level in WARNING_LEVELS:
        if not include_warnings:
            return None
        return "Warning"

    matched_category = _match_specific_rule(search_text, msg)
    if matched_category is not None:
        return matched_category

    # Fall back for explicit ERROR / CRITICAL / FATAL entries without a specific rule match.
    if norm_level == "FATAL":
        return "Application Crash"
    if norm_level == "CRITICAL":
        return "Critical Infrastructure Failure"
    if norm_level == "ERROR":
        return "Other Application Error"

    # Unknown level with no specific error pattern match is not flagged as an error.
    return None


def classify_severity(
    level: str,
    category: str,
    message: str,
    occurrence_count: int = 1,
    severity_rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Classify incident severity using separate, configurable rules.

    Does NOT classify every ``ERROR`` as ``Critical``.
    """
    rules = severity_rules if severity_rules is not None else SEVERITY_RULES
    norm_level = (level or "Unknown").strip().upper()
    msg_text = str(message or "")

    # 1. Critical rules
    critical_cfg = rules.get("Critical", {})
    if category in critical_cfg.get("categories", ()):
        return "Critical"
    if norm_level in critical_cfg.get("levels", ()):
        return "Critical"
    for pattern in critical_cfg.get("patterns", ()):
        if re.search(pattern, msg_text, re.IGNORECASE):
            return "Critical"

    # 2. High rules
    high_cfg = rules.get("High", {})
    repeat_threshold = int(high_cfg.get("repeat_threshold", DEFAULT_REPEAT_THRESHOLD))
    if category in high_cfg.get("categories", ()):
        return "High"
    if category in high_cfg.get("repeated_categories", ()) and occurrence_count >= repeat_threshold:
        return "High"
    if category == "Scheduler/Batch Job Failure":
        for pattern in high_cfg.get("important_job_patterns", ()):
            if re.search(pattern, msg_text, re.IGNORECASE):
                return "High"
        if occurrence_count >= repeat_threshold:
            return "High"
    for pattern in high_cfg.get("patterns", ()):
        if re.search(pattern, msg_text, re.IGNORECASE):
            return "High"

    # 3. Low rules (warnings & isolated non-critical errors)
    low_cfg = rules.get("Low", {})
    if category in low_cfg.get("categories", ()) or norm_level in low_cfg.get("levels", ()):
        return "Low"
    if occurrence_count == 1 and category in ("Other Application Error", "Unknown Error"):
        for pattern in low_cfg.get("isolated_non_critical_patterns", ()):
            if re.search(pattern, msg_text, re.IGNORECASE):
                return "Low"

    # 4. Medium fallback (auth failures, individual jobs, isolated timeouts/DB errors, other errors)
    return "Medium"


def build_error_signature(
    category: str,
    message: str,
    component: str = "Unknown",
) -> str:
    """Build a stable, deterministic signature for grouping similar errors.

    Uses category + normalized message pattern, plus component context for
    generic/unknown/warning errors to prevent false grouping.
    """
    normalized = normalize_error_message(message)
    clean_component = (component or "Unknown").strip().lower() or "unknown"

    if category in CROSS_COMPONENT_CATEGORIES and normalized:
        scope = "*"
    else:
        scope = clean_component

    pattern = normalized if normalized else "<EMPTY>"
    return f"{category}|{scope}|{pattern}"


def generate_incident_id(signature: str) -> str:
    """Generate a deterministic incident ID from a normalized error signature."""
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:8].upper()
    return f"INC-{digest}"


def _parse_single_timestamp(raw_ts: Any) -> pd.Timestamp | None:
    """Parse common Phase 2 timestamp strings into a comparable UTC-naive Timestamp."""
    if raw_ts is None or (isinstance(raw_ts, float) and pd.isna(raw_ts)):
        return None
    text = str(raw_ts).strip()
    if not text or text.lower() in ("none", "nan", "nat"):
        return None

    # Python logging comma milliseconds: 2026-12-20 08:04:19,642
    normalized = re.sub(r",(\d{1,6})", r".\1", text)

    # Apache/Nginx CLF: 20/Dec/2026:10:15:30 +0000
    if _CLF_TS_RE.match(normalized):
        ts = pd.to_datetime(normalized, format="%d/%b/%Y:%H:%M:%S %z", errors="coerce")
        if pd.isna(ts):
            ts = pd.to_datetime(normalized, format="%d/%b/%Y:%H:%M:%S", errors="coerce")
    elif _SYSLOG_TS_RE.match(normalized):
        current_year = pd.Timestamp.now().year
        ts = pd.to_datetime(f"{current_year} {normalized}", format="%Y %b %d %H:%M:%S", errors="coerce")
    else:
        ts = pd.to_datetime(normalized, errors="coerce", utc=True)

    if pd.isna(ts):
        return None

    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _format_timestamp(ts: pd.Timestamp | None, fallback: str | None = None) -> str | None:
    """Format a parsed Timestamp consistently for display."""
    if ts is None or pd.isna(ts):
        return fallback
    if ts.microsecond:
        return ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _select_highest_level(levels: Sequence[str]) -> str:
    """Pick the highest-priority raw log level from a collection of levels."""
    priority = {
        "FATAL": 0,
        "CRITICAL": 1,
        "ERROR": 2,
        "WARNING": 3,
        "WARN": 3,
        "UNKNOWN": 4,
        "INFO": 5,
        "DEBUG": 6,
    }
    if not levels:
        return "Unknown"
    return min(levels, key=lambda lvl: priority.get(str(lvl).upper(), 99))


def detect_errors(
    df: pd.DataFrame | None,
    *,
    include_warnings: bool = True,
    include_info_pattern_matches: bool = False,
    severity_rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Detect error entries from a parsed log DataFrame without grouping.

    Returns a DataFrame containing only detected error rows annotated with
    ``error_category``, ``normalized_message``, ``signature``, ``incident_id``,
    ``severity``, and ``parsed_timestamp``.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=DETECTED_ERROR_COLUMNS)

    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        raw_ts = row.get("timestamp")
        level = str(row.get("level") if row.get("level") is not None else "Unknown").strip()
        component = str(row.get("component") if row.get("component") is not None else "Unknown").strip() or "Unknown"
        message = str(row.get("message") if row.get("message") is not None else "")
        raw_log = str(row.get("raw_log") if row.get("raw_log") is not None else message)

        category = detect_error_category(
            level=level,
            message=message,
            component=component,
            include_warnings=include_warnings,
            include_info_pattern_matches=include_info_pattern_matches,
        )
        if category is None:
            continue

        normalized = normalize_error_message(message)
        signature = build_error_signature(category, message, component)
        incident_id = generate_incident_id(signature)
        parsed_ts = _parse_single_timestamp(raw_ts)

        records.append(
            {
                "timestamp": None if raw_ts is None or (isinstance(raw_ts, float) and pd.isna(raw_ts)) else str(raw_ts),
                "parsed_timestamp": parsed_ts,
                "level": level.upper() if level.upper() in ERROR_LEVELS | WARNING_LEVELS | {"INFO", "DEBUG"} else "Unknown",
                "component": component,
                "message": message,
                "raw_log": raw_log,
                "error_category": category,
                "normalized_message": normalized,
                "signature": signature,
                "incident_id": incident_id,
                "severity": "",  # Finalized after computing group occurrence counts.
            }
        )

    if not records:
        return pd.DataFrame(columns=DETECTED_ERROR_COLUMNS)

    detected_df = pd.DataFrame(records, columns=DETECTED_ERROR_COLUMNS)

    # Finalize per-entry severity using the incident's total occurrence count.
    counts = detected_df["signature"].value_counts().to_dict()
    sig_levels = (
        detected_df.groupby("signature")["level"]
        .apply(lambda s: _select_highest_level(s.tolist()))
        .to_dict()
    )
    sig_severities: dict[str, str] = {}
    for sig, grp in detected_df.groupby("signature", sort=False):
        first_row = grp.iloc[0]
        sig_severities[sig] = classify_severity(
            level=sig_levels[sig],
            category=first_row["error_category"],
            message=first_row["message"],
            occurrence_count=int(counts[sig]),
            severity_rules=severity_rules,
        )

    detected_df["severity"] = detected_df["signature"].map(sig_severities)
    return detected_df


def _group_detected_errors(
    detected_df: pd.DataFrame,
    *,
    max_samples: int = DEFAULT_MAX_SAMPLE_LOGS,
) -> pd.DataFrame:
    """Group an already-detected error DataFrame into incident rows."""
    if detected_df is None or detected_df.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)

    incidents: list[dict[str, Any]] = []
    for signature, group in detected_df.groupby("signature", sort=False):
        occurrences = int(len(group))
        category = str(group.iloc[0]["error_category"])
        incident_id = generate_incident_id(str(signature))
        severity = str(group.iloc[0]["severity"])

        # Compute chronological first_seen and last_seen timestamps.
        valid_ts = group["parsed_timestamp"].dropna()
        if not valid_ts.empty:
            first_seen = _format_timestamp(valid_ts.min())
            last_seen = _format_timestamp(valid_ts.max())
        else:
            raw_ts_values = [t for t in group["timestamp"].tolist() if t]
            first_seen = raw_ts_values[0] if raw_ts_values else None
            last_seen = raw_ts_values[-1] if raw_ts_values else None

        affected_components = sorted(
            {str(c).strip() for c in group["component"].tolist() if str(c).strip()}
        )
        levels = sorted({str(lvl) for lvl in group["level"].tolist() if str(lvl)})

        rep_message = _clean_representative_message(str(group.iloc[0]["message"]))
        # Keep up to max_samples raw log entries, preferring distinct examples first.
        samples: list[str] = []
        seen_samples: set[str] = set()
        for raw in group["raw_log"].tolist():
            raw_str = str(raw)
            if raw_str not in seen_samples:
                samples.append(raw_str)
                seen_samples.add(raw_str)
            if len(samples) >= max_samples:
                break

        incidents.append(
            {
                "incident_id": incident_id,
                "signature": str(signature),
                "error_category": category,
                "severity": severity,
                "first_seen": first_seen,
                "last_seen": last_seen,
                "occurrences": occurrences,
                "representative_message": rep_message,
                "error_description": rep_message,
                "affected_components": affected_components,
                "sample_raw_logs": samples,
                "levels": levels,
            }
        )

    incidents_df = pd.DataFrame(incidents, columns=INCIDENT_COLUMNS)
    incidents_df["_sev_rank"] = incidents_df["severity"].map(lambda s: SEVERITY_RANK.get(s, 99))
    incidents_df = (
        incidents_df.sort_values(
            by=["_sev_rank", "occurrences", "incident_id"],
            ascending=[True, False, True],
        )
        .drop(columns=["_sev_rank"])
        .reset_index(drop=True)
    )
    return incidents_df


def detect_and_group_errors(
    df: pd.DataFrame | None,
    *,
    include_warnings: bool = True,
    include_info_pattern_matches: bool = False,
    max_samples: int = DEFAULT_MAX_SAMPLE_LOGS,
    severity_rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Detect errors in a parsed log DataFrame and group them into incidents."""
    detected_df = detect_errors(
        df,
        include_warnings=include_warnings,
        include_info_pattern_matches=include_info_pattern_matches,
        severity_rules=severity_rules,
    )
    return _group_detected_errors(detected_df, max_samples=max_samples)


def get_incident_summary(incidents_df: pd.DataFrame | None) -> dict[str, int]:
    """Compute incident summary metrics by severity."""
    if incidents_df is None or incidents_df.empty or "severity" not in incidents_df.columns:
        return {
            "total_incidents": 0,
            "critical": 0,
            "high": 0,
            "medium": 0,
            "low": 0,
            "total_occurrences": 0,
        }

    severities = incidents_df["severity"].fillna("").astype(str)
    total_occ = (
        int(incidents_df["occurrences"].sum())
        if "occurrences" in incidents_df.columns
        else int(len(incidents_df))
    )
    return {
        "total_incidents": int(len(incidents_df)),
        "critical": int((severities == "Critical").sum()),
        "high": int((severities == "High").sum()),
        "medium": int((severities == "Medium").sum()),
        "low": int((severities == "Low").sum()),
        "total_occurrences": total_occ,
    }


def analyze_errors(
    df: pd.DataFrame | None,
    *,
    include_warnings: bool = True,
    include_info_pattern_matches: bool = False,
    max_samples: int = DEFAULT_MAX_SAMPLE_LOGS,
    severity_rules: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience helper returning ``(incidents_df, detected_entries_df)``."""
    detected_df = detect_errors(
        df,
        include_warnings=include_warnings,
        include_info_pattern_matches=include_info_pattern_matches,
        severity_rules=severity_rules,
    )
    if detected_df.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS), detected_df

    incidents_df = _group_detected_errors(detected_df, max_samples=max_samples)
    return incidents_df, detected_df
