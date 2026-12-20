"""LogSense AI - Phase 2 Streamlit Application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is importable when launched via `streamlit run frontend/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.dashboard import render_log_analysis


def render_header() -> None:
    """Render the main application title and subtitle."""
    st.title("LogSense AI")
    st.caption("AI-Powered Log Analysis & Incident Intelligence")
    st.divider()


def render_sidebar() -> str:
    """Render sidebar navigation and return the selected page."""
    with st.sidebar:
        st.header("Navigation")
        selected_page = st.radio(
            label="Go to",
            options=["Log Analysis", "Reports"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Status: Phase 4 – AI-Powered Incident Analysis")
    return selected_page


def render_reports() -> None:
    """Render the Reports placeholder view."""
    st.subheader("Reports")
    st.info(
        "Incident report generation and downloads will be implemented in "
        "upcoming phases."
    )


def main() -> None:
    """Configure page layout and route to the selected view."""
    st.set_page_config(
        page_title="LogSense AI",
        page_icon="📊",
        layout="wide",
    )

    selected_page = render_sidebar()
    render_header()

    if selected_page == "Log Analysis":
        render_log_analysis()
    elif selected_page == "Reports":
        render_reports()


if __name__ == "__main__":
    main()
