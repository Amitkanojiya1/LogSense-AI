# LogSense AI

**AI-Powered Log Analysis & Incident Intelligence**

LogSense AI is a modular Python application built to parse logs, detect errors, correlate incidents, generate AI-assisted insights using Google Gemini, and produce structured reports.

> **Status:** Phase 1 – Project Initialization (landing page and project scaffolding only). Log parsing, AI analysis, database persistence, and reporting features will be added in upcoming phases.

## Technology Stack

- **Python** 3.11+
- **Streamlit** (Web UI)
- **Pandas** (Data processing)
- **Plotly** (Interactive visualizations)
- **Google Gemini API** (`google-genai`, planned)
- **SQLite / SQLAlchemy** (Persistence, planned)
- **ReportLab** (PDF report generation, planned)
- **pytest** (Testing)

## Project Structure

```text
LogSense-AI/
├── frontend/
│   ├── app.py               # Streamlit landing page
│   ├── dashboard.py         # Placeholder for dashboard views
│   └── components/          # Reusable UI components
├── backend/
│   ├── log_parser.py        # Placeholder for log parsing logic
│   ├── error_detector.py    # Placeholder for error detection logic
│   ├── log_correlator.py    # Placeholder for log correlation logic
│   ├── ai_analyzer.py       # Placeholder for Gemini AI analysis
│   └── report_generator.py  # Placeholder for report generation
├── database/
│   ├── db.py                # Placeholder for SQLite connection setup
│   └── models.py            # Placeholder for SQLAlchemy models
├── sample_logs/             # Sample log files for testing
├── reports/                 # Generated reports (excluded from Git)
├── tests/                   # Automated tests
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── ANTIGRAVITY_PROMPTS.md
```

## Getting Started

1. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and fill in values when backend integrations are added:

   ```powershell
   Copy-Item .env.example .env
   ```

4. **Run the Streamlit application**

   ```powershell
   streamlit run frontend/app.py
   ```
