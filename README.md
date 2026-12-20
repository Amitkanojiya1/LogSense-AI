# LogSense AI

**AI-Powered Log Analysis & Incident Intelligence**

LogSense AI is a modular Python and Streamlit application that parses unstructured/semi-structured log files, automatically groups recurring errors into incidents, and generates structured, evidence-grounded root-cause hypotheses using Google Gemini.

> **Current Status:** Log parsing, rule-based error detection & grouping, Gemini AI modal analysis, duplicate-aware Jira Cloud integration, and 126 passing unit tests are implemented. Persistence, correlation, and report exports are planned next.

---

## Key Features

- **Multi-File Log Parsing** — Upload one or more `.log` or `.txt` files. Handles ISO, slash, CLF, and syslog timestamps, pipe/bracketed formats, component extraction, and multiline stack traces (`backend/log_parser.py`).
- **Expandable Parsed Log Preview** — Collapsed by default to keep the UI focused, defaults to `CRITICAL`/`FATAL` entries, shows the first 3 matching rows with a toggle to expand all, plus CSV export.
- **Automatic Error Detection & Grouping** — Runs deterministic rules to normalize dynamic values, classify severity (`Critical`, `High`, `Medium`, `Low`), categorize errors, and deduplicate repeated log lines into grouped incidents (`backend/error_detector.py`).
- **Per-Error AI Log Analysis (Modal Dialog)** — Click **Analyze with AI** on any unique error group to open an on-demand Gemini report inside a modal dialog (`st.dialog`), with session-level caching and one-click regeneration (`frontend/dashboard.py`, `backend/ai_analyzer.py`).
- **Structured, Evidence-Based AI Reports** — Validated JSON output containing:
  - **Timeline & Impact Snapshot:** Issue Start Time, Last Event Time, Incident Duration, Impacted Users (never fabricated — explicitly marks unknown when user data is absent), Affected Services, and Application Name (`Database`, `Application Logs`, `System / Infra`, `Scheduler`, or `Unknown`).
  - **Analysis Sections:** Incident Summary, Probable Root Causes (hypotheses + reasoning), Potential Impact, Recommended Actions, Investigation Steps, Confidence Level (`Low` / `Medium` / `High`), Supporting Evidence, and Missing Information.
- **Security & Guardrails** — Sanitizes secrets and sensitive tokens before calling Gemini or Jira, enforces bounded payload sizes, wraps log evidence in `<untrusted_incident_evidence>` tags against prompt injection, and validates every response against a strict JSON schema.
- **Duplicate-Aware Jira Cloud Integration** — Raise Jira tickets directly from the analysis modal using Jira Cloud REST API v3 (`backend/jira_client.py`):
  - **2-layer duplicate prevention:** Exact fingerprint label lookup (`logsense-sig-<hash>`) via JQL (`POST /rest/api/3/search/jql`) plus fuzzy similarity matching against open tickets to catch manually raised issues.
  - **Race-condition guard:** Re-checks Jira right before creating a ticket so concurrent users link to the same issue instead of duplicating.
  - **Occurrence comments & regression linking:** Appends updated occurrence details to existing open tickets instead of creating duplicates, and links recurring *Done* issues via `Relates`.
  - **Editable review form:** Pre-fills summary, priority, labels, and sanitized Atlassian Document Format (ADF) description before submission, with automatic retry if a board hides the Priority field.
- **Purely Rule-Based Summary & Export** — Filter grouped incidents by severity, category, or component and download results as CSV — works even without Gemini or Jira API keys.
- **Session Preservation** — Analysis results and cached AI reports remain intact across tab switches until you explicitly click **Clear Analysis** or upload and analyze new files.

---

## Technology Stack

- **Python** 3.11+
- **Streamlit** (Web UI & modal dialogs)
- **Pandas** (Log processing & incident grouping)
- **Google Gemini API** (`google-genai` SDK)
- **Jira Cloud REST API v3** (`requests`)
- **python-dotenv** (Environment configuration)
- **pytest** (Automated unit testing — 126 passing tests)
- **SQLAlchemy / SQLite** *(planned for persistent analysis history)*
- **ReportLab** *(planned for PDF incident reports)*

---

## Project Structure

```text
LogSense-AI/
├── frontend/
│   ├── app.py                   # Streamlit entry point & navigation
│   ├── dashboard.py             # Log Analysis UI, AI modal dialog, rule-based table
│   └── components/              # Reserved for reusable UI components
├── backend/
│   ├── log_parser.py            # Multi-format log parsing & summary metrics
│   ├── error_detector.py        # Rule-based detection, severity & incident grouping
│   ├── ai_analyzer.py           # Sanitization, Gemini integration & JSON validation
│   ├── jira_client.py           # Jira Cloud REST API v3 & 2-layer duplicate detection
│   ├── log_correlator.py        # Planned: cross-log correlation
│   └── report_generator.py      # Planned: PDF/structured report generation
├── database/
│   ├── db.py                    # Planned: SQLite connection setup
│   └── models.py                # Planned: SQLAlchemy models
├── sample_logs/                 # Ready-to-use sample application, DB & scheduler logs
├── reports/                     # Generated reports (excluded from Git)
├── tests/
│   ├── test_log_parser.py       # Log parser unit tests
│   ├── test_error_detector.py   # Error detector & grouping unit tests
│   ├── test_ai_analyzer.py      # Mocked Gemini, sanitization & schema tests
│   └── test_jira_client.py      # Mocked Jira duplicate detection & ticket tests
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── ANTIGRAVITY_PROMPTS.md       # Phase-by-phase build log
```

---

## Getting Started

1. **Clone the repository**

   ```powershell
   git clone https://github.com/Amitkanojiya1/LogSense-AI.git
   cd LogSense-AI
   ```

2. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   *(On macOS/Linux: `source .venv/bin/activate`)*

3. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Gemini API key (optional — rule-based parsing and incident grouping work without it):

   ```powershell
   Copy-Item .env.example .env
   ```

   ```env
   # Optional: Google Gemini AI analysis
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite

   # Optional: Jira Cloud integration (duplicate-aware ticket creation)
   JIRA_BASE_URL=https://your-site.atlassian.net
   JIRA_EMAIL=your-email@example.com
   JIRA_API_TOKEN=your_jira_api_token_here
   JIRA_PROJECT_KEY=YOUR_KEY
   JIRA_ISSUE_TYPE=Bug
   ```

5. **Run the Streamlit app**

   ```powershell
   streamlit run frontend/app.py
   ```

   Try uploading the sample files from `sample_logs/` (`application.log`, `database.log`, `scheduler.log`).

---

## Running Tests

All Gemini and Jira HTTP calls are mocked in tests, so no API keys or network access are required:

```powershell
pytest -q
```

---

## Safety Note

AI findings are **generated hypotheses**, not confirmed root causes. Always verify recommended actions against live system telemetry before making production changes.

## Roadmap

- Persistent SQLite history so past runs and AI reports survive refreshes and restarts
- Cross-service log correlation (`backend/log_correlator.py`)
- Downloadable PDF/Markdown incident reports (`backend/report_generator.py` & **Reports** tab)
