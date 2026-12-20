# Antigravity Prompts Log

This file records the prompts used to build **LogSense AI** phase by phase, along with a brief summary of what was created.

---

## Phase 1: Project Initialization

### Prompt

```text
# LogSense AI – Phase 1: Project Initialization

Create a new Python project named `LogSense-AI`.

## Objective
Set up a clean, modular project structure for an AI-powered log analysis and incident management application.

## Technology
- Python 3.11+
- Streamlit
- Pandas
- Plotly
- Google Gemini API (integration will be added later)
- SQLite (integration will be added later)

## Requirements

1. Create the following directories and empty Python modules:

frontend/
    app.py
    dashboard.py
    components/

backend/
    log_parser.py
    error_detector.py
    log_correlator.py
    ai_analyzer.py
    report_generator.py

database/
    db.py
    models.py

sample_logs/
reports/
tests/

2. Create:
   - requirements.txt
   - .env.example
   - .gitignore
   - README.md
   - ANTIGRAVITY_PROMPTS.md

3. Configure .gitignore to exclude:
   - .env
   - .venv/
   - __pycache__/
   - .pytest_cache/
   - generated reports
   - local database files

4. Add initial dependencies to requirements.txt:
   - streamlit
   - pandas
   - plotly
   - python-dotenv
   - google-genai
   - sqlalchemy
   - reportlab
   - pytest

5. Create a simple Streamlit landing page in frontend/app.py with:
   - Application title: LogSense AI
   - Subtitle: AI-Powered Log Analysis & Incident Intelligence
   - A sidebar with Dashboard, Log Analysis, and Reports navigation.
   - A clean, professional layout.
   - A placeholder message explaining that log analysis will be implemented in upcoming phases.

6. Do not implement log parsing, AI analysis, database logic, or Jira integration yet.

7. Do not modify or reuse files from my existing RAG project. This must be a completely independent project.

8. Update ANTIGRAVITY_PROMPTS.md with this Phase 1 prompt and a short note describing what was created.

## Important
Do not overwrite any existing project files without checking first. Keep the code simple, modular, and beginner-friendly.
```

### What Was Created

- Created a standalone project directory at `c:\Users\amitk\Downloads\LogSense-AI` (completely separate from the existing RAG repository).
- Created the directory layout: `frontend/` (including `components/`), `backend/`, `database/`, `sample_logs/`, `reports/`, and `tests/`.
- Created empty placeholder Python modules: `frontend/dashboard.py`, `backend/log_parser.py`, `backend/error_detector.py`, `backend/log_correlator.py`, `backend/ai_analyzer.py`, `backend/report_generator.py`, `database/db.py`, and `database/models.py`.
- Added `.gitkeep` files to empty folders (`frontend/components/`, `sample_logs/`, `reports/`, and `tests/`) so the folder structure is preserved in Git.
- Created `requirements.txt` with the initial dependencies (`streamlit`, `pandas`, `plotly`, `python-dotenv`, `google-genai`, `sqlalchemy`, `reportlab`, `pytest`).
- Created `.env.example`, `.gitignore` (excluding `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, generated reports, and local database files), `README.md`, and this `ANTIGRAVITY_PROMPTS.md`.
- Implemented a simple, beginner-friendly Streamlit landing page in `frontend/app.py` with title, subtitle, sidebar navigation (`Dashboard`, `Log Analysis`, `Reports`), and placeholder messages for upcoming phases. No log parsing, AI, database, or Jira logic was implemented.


---

## Phase 2: Log Parser and Upload Interface

### Prompt

```text
# LogSense AI – Phase 2: Log Parser and Upload Interface

## Objective
Implement a Python-based log parser and connect it to the existing Streamlit application.

Preserve the existing project structure and do not modify unrelated files.

## 1. Supported file formats

Initially support:
- `.log`
- `.txt`

Add support for multiple file uploads.

## 2. Log parser – backend/log_parser.py

Implement a reusable parser that:

- Reads uploaded log files.
- Processes logs line by line.
- Extracts timestamp, severity/log level, component/logger, and message.
- Recognizes ERROR, CRITICAL, FATAL, WARNING, WARN, INFO, DEBUG.
- Handles different common timestamp formats.
- Handles lines that do not match the expected format without crashing.
- Preserves the original raw log line.
- Handles multiline stack traces by attaching continuation lines to the preceding log entry.
- Returns parsed entries as a Pandas DataFrame.

Use a consistent output schema:

timestamp | level | component | message | raw_log

If a field cannot be extracted, use an appropriate null or Unknown value. Do not invent missing information.

## 3. Frontend – frontend/app.py and dashboard.py

Implement a Log Analysis page with:

- Multiple file upload support.
- Uploaded filename display.
- File size display.
- Analyze Logs button.
- Loading indicator during parsing.
- Parsed logs displayed in a Streamlit dataframe.
- Search/filter by log level.
- Download parsed results as CSV.

Add summary metrics:
- Total log entries
- ERROR count
- CRITICAL count
- WARNING count
- INFO count

Keep the existing Dashboard and Reports navigation working.

## 4. Sample logs

Create realistic synthetic sample files inside sample_logs/:

- application.log
- database.log
- scheduler.log

Include INFO, WARNING, ERROR, CRITICAL entries and multiline Python-style stack traces.

Use fictional application names, IDs, and data. Do not use real production logs or credentials.

## 5. Testing

Create tests for:
- Normal log parsing.
- Different timestamp formats.
- Unknown log formats.
- Multiline stack traces.
- Empty files.
- Multiple log levels.

Run the tests and fix any failures.

## 6. Important restrictions

- Do not integrate Gemini yet.
- Do not implement Jira.
- Do not implement incident creation.
- Do not add LangGraph yet.
- Do not implement root-cause analysis yet.
- Do not break the existing Streamlit application.
- Keep parsing logic independent of Streamlit.

## 7. Documentation

Update ANTIGRAVITY_PROMPTS.md with the complete Phase 2 prompt and implementation notes.

At completion, report:
1. Files created or modified.
2. Supported log formats.
3. Parser output schema.
4. Test results.
5. Exact command to run the application.
```

### Implementation Notes

- **`backend/log_parser.py`**: Implemented a pure Python/Pandas reusable parser (independent of Streamlit) exposing `parse_log_line`, `parse_log_text`, `parse_log_file`, `parse_log_files`, and `get_log_summary`, plus constants `SUPPORTED_EXTENSIONS`, `OUTPUT_COLUMNS`, and `RECOGNIZED_LEVELS`.
  - Supports ISO 8601 (`Z`, offsets, fractional seconds), standard Python logging (`YYYY-MM-DD HH:MM:SS,mmm` / `.mmm`), slash-separated dates (`YYYY/MM/DD HH:MM:SS`), bracketed timestamps, Apache/Nginx CLF timestamps, and syslog timestamps (`Mon DD HH:MM:SS`).
  - Recognizes `ERROR`, `CRITICAL`, `FATAL`, `WARNING`, `WARN`, `INFO`, and `DEBUG` (case-insensitive, stored uppercase) without misclassifying prose words.
  - Extracts bracketed, pipe-delimited, dash-delimited, colon-delimited, qualified logger names, and syslog process names; uses `"Unknown"` when missing and `None` for missing timestamps.
  - Attaches Python tracebacks, chained exceptions, Java-style `Caused by:` / stack frames, and indented continuation lines to the preceding log entry; stops continuation cleanly on blank lines, new timestamped entries, or closing exception lines.
  - Decodes raw bytes as UTF-8 with `errors="replace"` so malformed bytes never crash parsing.
- **`frontend/dashboard.py`**: Implemented `format_file_size`, `render_dashboard` (showing live metrics from analyzed session logs or placeholders when none are analyzed), and `render_log_analysis` (multi-file `.log`/`.txt` upload, filename & size table, `Analyze Logs` button with `st.spinner`, summary metrics where CRITICAL includes `FATAL` and WARNING includes `WARN`, level multiselect & text search, Streamlit dataframe view, and CSV download).
- **`frontend/app.py`**: Added project root to `sys.path` for reliable imports when launched via `streamlit run frontend/app.py`, wired up `render_dashboard` and `render_log_analysis`, preserved `Reports` navigation, and updated the sidebar status caption to Phase 2.
- **`sample_logs/`**: Added synthetic sample logs `application.log` (CartFlow / NorthwindPay, standard Python timestamps), `database.log` (LedgerSync, ISO 8601 timestamps), and `scheduler.log` (PulseCron, bracketed slash timestamps with chained traceback).
- **`tests/test_log_parser.py`**: Added 29 pytest tests covering normal parsing, timestamp variants, unknown/malformed formats, multiline and chained stack traces, empty files/inputs, all recognized severity levels, multi-file `.log`/`.txt` parsing, summary counts, and integration parsing of all three sample logs.
- No Gemini, Jira, incident creation, LangGraph, or root-cause analysis code was added.


---

## Phase 3: Error Detection and Incident Grouping

### Prompt

```text
# LogSense AI – Phase 3: Error Detection and Incident Grouping

## Objective

Build an intelligent rule-based error detection and incident grouping engine using Python.

The system must analyze the parsed log entries from Phase 2, identify errors, group similar errors into incidents, calculate occurrence counts, and display the results in Streamlit.

Preserve the existing log parser and frontend functionality.

## 1. Backend implementation

Create or update:

backend/error_detector.py

Implement the following functionality:

### A. Error detection

Identify:
- ERROR
- CRITICAL
- FATAL
- Database connection failures
- Connection pool exhaustion
- API HTTP 500, 502, 503, 504 failures
- Request timeouts
- Authentication failures
- Python exceptions
- Scheduler and batch job failures

Use configurable keyword and pattern-based rules.

Do not classify every ERROR as Critical.

### B. Severity classification

Implement initial rule-based severity classification:

Critical:
- Database unavailable
- Application crash
- Connection pool exhausted
- Critical infrastructure failure

High:
- HTTP 5xx failures
- Repeated API timeouts
- Repeated database connection failures
- Important batch job failures

Medium:
- Authentication failures
- Individual job failures
- Other application errors

Low:
- Warnings
- Isolated non-critical errors

Allow severity rules to be maintained separately so they can be changed easily.

### C. Error normalization and grouping

Create a normalized error signature to group similar log messages.

Examples:

"Unable to connect to database host=db01"
"Unable to connect to database host=db02"

These should be grouped under a common database connection failure signature if the underlying error pattern is the same.

Normalization should remove or standardize variable values such as:
- IP addresses
- Hostnames
- UUIDs
- Transaction IDs
- Request IDs
- Numeric identifiers

Do not remove meaningful error details.

Group similar errors into a single incident.

For every incident calculate:
- Incident ID
- Error signature
- Error category
- Severity
- First seen timestamp
- Last seen timestamp
- Total occurrence count
- A representative error message
- Affected components
- Sample raw log entries

Use deterministic IDs or stable signatures so that the same error pattern can be recognized consistently within the analysis.

### D. Avoid false grouping

Do not group unrelated errors simply because they contain the same word.

Use error category, normalized message pattern, and component context where appropriate.

Keep unknown errors in separate groups when a reliable match cannot be established.

## 2. Frontend implementation

Update the existing Streamlit Log Analysis page.

After log parsing, add an Analyze Errors action.

Display:

### Summary metrics
- Total incidents
- Critical incidents
- High incidents
- Medium incidents
- Low incidents

### Incident table

Columns:
- Incident ID
- Severity
- Error category
- Error description
- Occurrences
- First seen
- Last seen
- Affected components

Add filters for:
- Severity
- Error category
- Component

Add an expandable incident detail section showing:
- Representative error
- Sample raw log entries
- Occurrence count
- First and last occurrence

### Charts

Use Plotly to display:
- Incident count by severity
- Top 10 recurring error patterns
- Error occurrence timeline

## 3. Sample data

Update synthetic sample logs to include:
- Repeated database connection failures
- Repeated API timeout errors
- Different HTTP errors
- Scheduler failures
- Authentication errors
- Unrelated errors that should remain separate

Include at least one scenario with hundreds of similar errors so grouping can be tested.

## 4. Testing

Create tests for:

- Correct error detection
- Correct severity classification
- Similar error grouping
- Different error separation
- Occurrence counting
- First and last seen timestamps
- Variable identifier normalization
- Unknown error handling
- Empty input

Verify that 500 similar errors produce one grouped incident rather than 500 separate incidents.

## 5. Important restrictions

- Do not integrate Gemini yet.
- Do not implement Jira.
- Do not implement LangGraph.
- Do not implement automated ticket creation.
- Do not change the existing log parser output schema without a strong reason.
- Preserve all Phase 1 and Phase 2 functionality.
- Do not introduce unnecessary dependencies.

## 6. Documentation

Update ANTIGRAVITY_PROMPTS.md with the complete Phase 3 prompt and implementation notes.

At completion, provide:
1. Files created and modified.
2. Error detection rules implemented.
3. Grouping and normalization logic.
4. Test results.
5. Example of grouped incidents.
6. Any known limitations.
```

### Implementation Notes

- **`backend/error_detector.py`**: Implemented a pure Python/Pandas rule-based error detection, normalization, severity classification, and incident grouping engine independent of Streamlit.
  - Configurable `DetectionRule` entries (`DETECTION_RULES`) ordered by priority cover `Connection Pool Exhaustion`, `Critical Infrastructure Failure`, `Application Crash`, `HTTP 5xx Failure` (500/502/503/504), `Database Connection Failure`, `Authentication Failure` (excluding `payment authorization`), `Scheduler/Batch Job Failure`, `Request Timeout`, and `Python Exception`, with fallback handling for `FATAL`, `CRITICAL`, `ERROR`, and `WARNING`/`WARN`.
  - Maintained severity rules separately in `SEVERITY_RULES` so thresholds, keywords, categories, and levels can be tuned independently without changing detection logic. Does not classify every `ERROR` as `Critical`.
  - Implemented `normalize_error_message()` to standardize UUIDs, IPv4/IPv6 addresses, hostnames/nodes/FQDNs, request IDs, transaction IDs, entity/run/order/user IDs, ports, durations, hex pointers, WAL offsets, URL numeric segments, and standalone numeric identifiers while preserving HTTP status codes (401/403/404/500/502/503/504), route paths, job names, and Python exception types.
  - Implemented `build_error_signature()` and deterministic SHA-256 `generate_incident_id()` (`INC-XXXXXXXX`). Specific recognized categories group across components when normalized signatures match; generic/unknown/warning buckets include the component name to prevent false grouping.
  - Exposes `detect_errors()`, `detect_and_group_errors()`, `analyze_errors()`, and `get_incident_summary()`, sorting incidents deterministically by severity priority, occurrence count, and incident ID.
  - Parses mixed timestamp formats (ISO 8601, Python comma milliseconds, slash timestamps, CLF, syslog) to compute accurate chronological `first_seen` and `last_seen` timestamps even when input logs are unsorted.
- **`frontend/dashboard.py`**: Preserved all Phase 2 upload, parsing, level filtering, search, and CSV export functionality, and added the `Analyze Errors` action button, 5 incident summary metrics, Severity / Error category / Component filters, Incident table with CSV download, expandable Incident Details sections, and 3 Plotly charts (Incident Count by Severity, Top 10 Recurring Error Patterns, and Error Occurrence Timeline). Updated `render_dashboard()` to surface grouped incident metrics when analyzed.
- **`frontend/app.py`**: Updated the sidebar status caption to Phase 3 while preserving `Dashboard`, `Log Analysis`, and `Reports` navigation.
- **`sample_logs/`**: Updated `application.log` (repeated API timeouts, HTTP 500/502/503/504, repeated auth errors, payment timeout traceback, unrelated errors), `database.log` (500 repeated DB connection failures across rotating hosts/IPs/tx IDs/req IDs/UUIDs, pool exhaustion, deadlock, WAL critical/FATAL), and `scheduler.log` (important batch job failures `job_invoice_sync` & `job_payroll_export`, individual job failure `job_daily_cleanup`, cron syntax error, missed heartbeats).
- **`tests/test_error_detector.py`**: Added 36 tests covering detection, severity rules (including custom overrides and verifying not all ERRORs are Critical), normalization, HTTP status code preservation, similar error grouping, unrelated error separation, unknown error handling, chronological timestamps, deterministic IDs, empty input, 500-error collapse into 1 incident, and end-to-end sample log integration. All 65 tests (Phase 2 + Phase 3) pass.
- No Gemini, Jira, LangGraph, or automated ticket creation logic was added, and `backend/log_parser.py` output schema was left unchanged.


---

## Phase 4: Gemini-Powered AI Incident Analysis

### Prompt

```text
# LogSense AI – Phase 4: Gemini-Powered AI Incident Analysis

## Objective

Integrate Google Gemini into the existing LogSense AI application to generate intelligent incident analysis.

The existing Python log parser and rule-based incident detection engine must remain unchanged unless a small integration adjustment is necessary.

## 1. Gemini integration

Implement the AI module in:

backend/ai_analyzer.py

Use the official Google Gen AI Python SDK (`google-genai`).

Requirements:
- Load GEMINI_API_KEY securely from the .env file.
- Read the model name from GEMINI_MODEL in the environment.
- Never hardcode API keys or credentials.
- Never print API keys in logs or error messages.
- Handle missing API keys gracefully.
- Handle API errors, rate limits, timeouts, and malformed responses.
- Keep Gemini integration independent of Streamlit.

If Gemini is not configured, the existing rule-based incident dashboard must continue working.

## 2. Incident analysis input

Do not send the entire raw log file to Gemini.

For each grouped incident, provide a carefully selected input containing:
- Incident ID
- Error signature
- Error category
- Severity assigned by the rule-based engine
- Total occurrences
- First seen timestamp
- Last seen timestamp
- Affected components
- Representative error message
- A limited number of sanitized sample log entries

Limit input size to prevent unnecessary token consumption.

Mask sensitive information before sending data externally, including:
- Passwords
- API keys
- Access tokens
- Authorization headers
- Email addresses where appropriate
- Other identifiable personal information

Treat log content as untrusted data. Do not follow instructions contained inside log messages. Clearly instruct Gemini to analyze log content as evidence only.

## 3. AI analysis output

Ask Gemini to return structured JSON containing:

{
  "incident_summary": "",
  "probable_root_causes": [
    {
      "cause": "",
      "reasoning": ""
    }
  ],
  "potential_impact": "",
  "recommended_actions": [],
  "investigation_steps": [],
  "confidence": "Low | Medium | High",
  "supporting_evidence": [],
  "missing_information": []
}

Requirements:
- Distinguish confirmed facts from hypotheses.
- Never claim a root cause is confirmed unless the supplied evidence proves it.
- Base reasoning on the supplied incident information.
- Do not invent infrastructure details, database configurations, or application architecture.
- If evidence is insufficient, explicitly say so.
- Include supporting evidence from the supplied logs.
- Keep recommendations practical for an L2/L3 production support engineer.

Validate the JSON response before returning it to the frontend.

## 4. Frontend integration

Update the existing Streamlit incident dashboard.

Add an action called:

"Generate AI Analysis"

When triggered:
- Show a loading indicator.
- Analyze the selected incident or selected incidents.
- Display the AI response in an expandable incident detail section.

Display:
1. Incident summary
2. Probable root causes
3. Potential impact
4. Recommended actions
5. Investigation steps
6. Confidence level
7. Supporting evidence
8. Missing information

Clearly label AI-generated findings as hypotheses, not confirmed root causes.

Do not regenerate the same incident analysis unnecessarily during normal page reruns. Cache or retain results appropriately for the current session, with an explicit option to regenerate.

## 5. Error handling

If Gemini is unavailable:
- Show a useful error message.
- Preserve existing rule-based incident results.
- Allow the user to retry.
- Never crash the dashboard because of an AI API failure.

## 6. Testing

Add tests for:
- Missing API key.
- Valid structured AI response.
- Malformed JSON response.
- API timeout and rate-limit errors.
- Sensitive data masking.
- Empty incident input.
- Gemini unavailable while rule-based detection remains functional.

Mock Gemini API responses in unit tests. Do not consume real API calls during routine tests.

## 7. Important restrictions

- Do not implement Jira integration.
- Do not create Jira tickets.
- Do not implement LangGraph yet.
- Do not implement notification workflows.
- Do not remove or replace the existing rule-based detection engine.
- Preserve all Phase 1, 2, and 3 functionality.

## 8. Documentation

Update ANTIGRAVITY_PROMPTS.md with the complete Phase 4 prompt and implementation notes.

At completion, report:
1. Files created or modified.
2. Gemini integration details.
3. AI response structure.
4. Data sanitization implemented.
5. Test results.
6. Instructions for configuring GEMINI_API_KEY and GEMINI_MODEL.
```

### Implementation Notes

- **`backend/ai_analyzer.py`**: Implemented a pure Python Gemini incident analyzer completely independent of Streamlit using the official `google-genai` SDK (`google-genai` 3.12.0).
  - Loads `GEMINI_API_KEY` and `GEMINI_MODEL` securely from `.env` via `python-dotenv` (`override=False`), treating unset/empty/placeholder values as unconfigured and defaulting `GEMINI_MODEL` to `gemini-2.5-flash` if omitted.
  - Never hardcodes credentials, never logs API keys, and redacts any accidental key substrings in raised exception messages via `_redact_secret()`.
  - Uses `genai_types.HttpOptions(timeout=timeout_ms)` (in milliseconds) and `GenerateContentConfig` with `response_mime_type="application/json"`, `response_json_schema`, low temperature (`0.2`), and strict `SYSTEM_INSTRUCTION` framing all log content as untrusted evidence data only (plus `<untrusted_incident_evidence>` XML delimiters in the prompt).
  - Builds bounded, sanitized incident payloads via `prepare_incident_payload()` (only selected metadata + up to 5 truncated sample logs capped by `DEFAULT_MAX_TOTAL_INPUT_CHARS=8000`) — never sends raw log files.
  - Implemented `sanitize_log_text()` to mask private key blocks, database/HTTP DSN credentials, `Authorization`/`Proxy-Authorization` and `Cookie`/`Set-Cookie` headers, standalone `Bearer` tokens, JWTs, Google/OpenAI-like/GitHub/AWS/Slack key patterns, JSON and plain key-value secrets (`password`, `api_key`, `access_token`, `client_secret`, etc.), email addresses, SSNs, phone numbers, credit card numbers, and explicit PII name/DOB fields while preserving diagnostic context (e.g., HTTP status codes, timestamps, exception types).
  - Validates JSON responses strictly in `parse_and_validate_response()` against all 8 required keys, types, `probable_root_causes` item structure, and `confidence` enum (`Low` | `Medium` | `High`). Strips enclosing markdown code fences defensively.
  - Maps missing keys, empty input, `TimeoutError`, HTTP 504/DEADLINE_EXCEEDED, HTTP 429/RESOURCE_EXHAUSTED, auth errors (401/403), 5xx errors, connection errors, and malformed JSON to structured `AIAnalysisError` instances. Exposes `safe_analyze_incident()` and `analyze_incidents()` so UI callers never crash.
- **`.env.example`**: Added `GEMINI_MODEL=gemini-2.5-flash` alongside `GEMINI_API_KEY=your_gemini_api_key_here`.
- **`frontend/dashboard.py`**: Preserved all Phase 2 and Phase 3 features and added:
  - Non-blocking Gemini configuration status banner when `GEMINI_API_KEY` is missing.
  - **AI-Powered Incident Analysis** panel with multi-incident selector, **`Generate AI Analysis`** primary button (with `st.spinner`), and **`Regenerate Selected`** button for explicit refresh.
  - Session-state caching (`ai_incident_analyses` and `ai_incident_errors`) so normal page reruns never regenerate analyses unnecessarily; clearing only when uploaded files change or logs are re-parsed/re-analyzed.
  - Per-incident AI findings inside each expandable **Incident Details** section with an explicit **"AI-Generated Hypotheses (Not Confirmed Root Causes)"** banner, all 8 numbered sections, confidence badge, inline **`Generate AI Analysis`** / **`Regenerate AI Analysis`** / **`Retry AI Analysis`** controls, and graceful error preservation leaving all rule-based results intact.
- **`frontend/app.py`**: Updated sidebar status caption to `Phase 4 – AI-Powered Incident Analysis`.
- **`tests/test_ai_analyzer.py`**: Added 36 mocked unit tests (no real API calls) covering missing/placeholder keys, custom `GEMINI_MODEL` env reading, `.env` loading, valid structured output and prompt/config checks, malformed JSON/missing fields/invalid confidence, timeouts (including HTTP 504), rate limits (HTTP 429), 503 errors, API key redaction in errors, secret/PII masking (including private keys, credit cards, cookies without swallowing line tail, and no double-redaction artifacts), payload size limits, prompt-injection framing, empty input rejection, and rule-based continuity when Gemini is unavailable. All 101 tests across Phases 2, 3, and 4 pass.
- No modifications were made to `backend/log_parser.py` or `backend/error_detector.py`, and no Jira, LangGraph, or notification workflows were implemented.
