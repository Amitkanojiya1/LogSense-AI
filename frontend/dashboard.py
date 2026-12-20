"""Dashboard and Log Analysis views for the LogSense AI Streamlit app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.ai_analyzer import (
    get_configuration_status,
    infer_application_name,
    safe_analyze_incident,
)
from backend.error_detector import (
    ERROR_LEVELS,
    SEVERITY_ORDER,
    analyze_errors,
    get_incident_summary,
)
from backend.log_parser import (
    OUTPUT_COLUMNS,
    SUPPORTED_EXTENSIONS,
    get_log_summary,
    parse_log_files,
)

_SESSION_DF_KEY = "parsed_logs_df"
_SESSION_SIGNATURE_KEY = "parsed_files_signature"
_SESSION_FILES_KEY = "parsed_files_meta"
_SESSION_INCIDENTS_KEY = "grouped_incidents_df"
_SESSION_DETECTED_KEY = "detected_errors_df"
_SESSION_AI_RESULTS_KEY = "ai_incident_analyses"
_SESSION_AI_ERRORS_KEY = "ai_incident_errors"
_SESSION_UPLOADER_VERSION_KEY = "log_uploader_version"

_CRITICAL_LEVELS: tuple[str, ...] = ("CRITICAL", "FATAL")

_CONFIDENCE_BADGE_COLORS: dict[str, str] = {
    "High": "green",
    "Medium": "orange",
    "Low": "red",
}

_SEVERITY_BADGE_COLORS: dict[str, str] = {
    "Critical": "red",
    "High": "orange",
    "Medium": "blue",
    "Low": "gray",
}


def format_file_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable file size string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _build_files_signature(uploaded_files: list) -> tuple[tuple[str, int], ...]:
    """Return a lightweight signature describing the current uploaded files."""
    return tuple((f.name, int(f.size)) for f in uploaded_files)


def _clear_ai_state() -> None:
    """Clear cached AI analysis results and error metadata from session state."""
    st.session_state.pop(_SESSION_AI_RESULTS_KEY, None)
    st.session_state.pop(_SESSION_AI_ERRORS_KEY, None)


def _clear_analysis_state() -> None:
    """Clear stored incident analysis and cached AI results from session state."""
    st.session_state.pop(_SESSION_INCIDENTS_KEY, None)
    st.session_state.pop(_SESSION_DETECTED_KEY, None)
    _clear_ai_state()


def _clear_all_log_state() -> None:
    """Clear uploaded file metadata, parsed logs, grouped incidents, and AI results."""
    st.session_state.pop(_SESSION_DF_KEY, None)
    st.session_state.pop(_SESSION_SIGNATURE_KEY, None)
    st.session_state.pop(_SESSION_FILES_KEY, None)
    _clear_analysis_state()
    st.session_state[_SESSION_UPLOADER_VERSION_KEY] = (
        int(st.session_state.get(_SESSION_UPLOADER_VERSION_KEY, 0)) + 1
    )


def _get_ai_results_store() -> dict[str, dict]:
    """Return the session dictionary caching successful AI analyses by incident ID."""
    if _SESSION_AI_RESULTS_KEY not in st.session_state:
        st.session_state[_SESSION_AI_RESULTS_KEY] = {}
    return st.session_state[_SESSION_AI_RESULTS_KEY]


def _get_ai_errors_store() -> dict[str, dict]:
    """Return the session dictionary storing latest AI error metadata by incident ID."""
    if _SESSION_AI_ERRORS_KEY not in st.session_state:
        st.session_state[_SESSION_AI_ERRORS_KEY] = {}
    return st.session_state[_SESSION_AI_ERRORS_KEY]


def _run_ai_analysis_for_incidents(
    incidents_to_analyze: list[dict],
    *,
    force_regenerate: bool = False,
) -> tuple[int, int, int]:
    """Run Gemini analysis for selected incidents, reusing cached results unless forced.

    Returns ``(analyzed_count, skipped_cached_count, failed_count)``.
    """
    results_store = _get_ai_results_store()
    errors_store = _get_ai_errors_store()

    analyzed_count = 0
    skipped_cached = 0
    failed_count = 0

    pending: list[dict] = []
    for row in incidents_to_analyze:
        inc_id = str(row["incident_id"])
        if not force_regenerate and inc_id in results_store:
            skipped_cached += 1
        else:
            pending.append(row)

    if not pending:
        return 0, skipped_cached, 0

    with st.spinner(
        f"Generating Gemini AI analysis for {len(pending)} incident"
        f"{'s' if len(pending) != 1 else ''}..."
    ):
        for row in pending:
            inc_id = str(row["incident_id"])
            outcome = safe_analyze_incident(row)
            if outcome["status"] == "ok":
                results_store[inc_id] = outcome
                errors_store.pop(inc_id, None)
                analyzed_count += 1
            else:
                errors_store[inc_id] = outcome
                failed_count += 1

    return analyzed_count, skipped_cached, failed_count


def _render_ai_analysis_content(row: dict) -> None:
    """Render structured AI analysis findings or error/retry controls inside the modal."""
    inc_id = str(row["incident_id"])
    results_store = _get_ai_results_store()
    errors_store = _get_ai_errors_store()

    sev = str(row.get("severity", "Unknown"))
    sev_color = _SEVERITY_BADGE_COLORS.get(sev, "gray")
    occ = int(row.get("occurrences", 1))
    comps = ", ".join(row.get("affected_components") or []) or "Unknown"

    st.markdown(
        f"#### :{sev_color}[{sev}] {inc_id} — {row.get('error_category', 'Unknown')} "
        f"(`×{occ}`)"
    )
    st.caption(
        f"**Component(s):** {comps}  |  "
        f"**First seen:** {row.get('first_seen') or 'Unknown'}  |  "
        f"**Last seen:** {row.get('last_seen') or 'Unknown'}"
    )
    with st.expander("Representative Error Message", expanded=False):
        st.code(str(row.get("representative_message", "")), language="text")

    st.divider()

    if inc_id in results_store:
        result_entry = results_store[inc_id]
        analysis = result_entry["analysis"]
        model_name = result_entry.get("model", "Gemini")

        st.warning(
            "**AI-Generated Hypotheses (Not Confirmed Root Causes):** "
            "Findings below are generated from sanitized log evidence by Gemini "
            "and must be verified by an engineer before taking production action."
        )

        confidence = analysis.get("confidence", "Low")
        badge_color = _CONFIDENCE_BADGE_COLORS.get(confidence, "gray")
        header_col, action_col = st.columns([3, 1.3])
        with header_col:
            st.markdown(
                f"**Confidence Level:** :{badge_color}[**{confidence}**]  "
                f"&nbsp;|&nbsp; *Model: `{model_name}` (cached for this session)*"
            )
        with action_col:
            st.button(
                "Regenerate AI Analysis",
                key=f"dialog_regen_ai_{inc_id}",
                use_container_width=True,
            )

        # Incident timeline & impact snapshot
        issue_start = analysis.get("issue_start_time") or row.get("first_seen") or "Unknown"
        last_event = analysis.get("last_event_time") or row.get("last_seen") or "Unknown"
        duration = analysis.get("incident_duration") or "Unknown"
        impacted_users = (
            analysis.get("impacted_users")
            or "Unknown — no user identifiers found in supplied logs"
        )
        services_list = analysis.get("affected_services") or row.get("affected_components") or []
        affected_services = ", ".join(services_list) if services_list else "Unknown"
        raw_app_name = str(analysis.get("application_name") or "").strip()
        application_name = (
            raw_app_name
            if raw_app_name and raw_app_name.lower() != "unknown"
            else infer_application_name(row)
        )

        snap_col1, snap_col2, snap_col3 = st.columns(3)
        with snap_col1:
            st.markdown("**Issue Start Time**")
            st.write(issue_start)
        with snap_col2:
            st.markdown("**Last Event Time**")
            st.write(last_event)
        with snap_col3:
            st.markdown("**Incident Duration**")
            st.write(duration)

        imp_col1, imp_col2, imp_col3 = st.columns(3)
        with imp_col1:
            st.markdown("**Impacted Users**")
            st.write(impacted_users)
        with imp_col2:
            st.markdown("**Affected Services**")
            st.write(affected_services)
        with imp_col3:
            st.markdown("**Application Name**")
            st.write(application_name)

        st.divider()

        # 1. Incident Summary
        st.markdown("**1. Incident Summary**")
        st.write(analysis.get("incident_summary") or "No summary provided.")

        # 2. Probable Root Causes
        st.markdown("**2. Probable Root Causes (Hypotheses)**")
        root_causes = analysis.get("probable_root_causes") or []
        if root_causes:
            for idx, rc in enumerate(root_causes, start=1):
                cause = rc.get("cause", "Unspecified hypothesis")
                reasoning = rc.get("reasoning", "")
                st.markdown(f"- **Hypothesis {idx}:** {cause}")
                if reasoning:
                    st.caption(f"Reasoning: {reasoning}")
        else:
            st.write("No probable root causes identified from the available evidence.")

        # 3. Potential Impact
        st.markdown("**3. Potential Impact**")
        st.write(analysis.get("potential_impact") or "Insufficient evidence to assess impact.")

        # 4. Recommended Actions & 5. Investigation Steps
        act_col, inv_col = st.columns(2)
        with act_col:
            st.markdown("**4. Recommended Actions**")
            actions = analysis.get("recommended_actions") or []
            if actions:
                for action in actions:
                    st.markdown(f"- {action}")
            else:
                st.write("None specified.")
        with inv_col:
            st.markdown("**5. Investigation Steps**")
            steps = analysis.get("investigation_steps") or []
            if steps:
                for idx, step in enumerate(steps, start=1):
                    st.markdown(f"{idx}. {step}")
            else:
                st.write("None specified.")

        # 6. Confidence Level
        st.markdown(f"**6. Confidence Level:** :{badge_color}[**{confidence}**]")

        # 7. Supporting Evidence & 8. Missing Information
        ev_col, miss_col = st.columns(2)
        with ev_col:
            st.markdown("**7. Supporting Evidence**")
            evidence = analysis.get("supporting_evidence") or []
            if evidence:
                for item in evidence:
                    st.markdown(f"- {item}")
            else:
                st.write("No supporting evidence cited.")
        with miss_col:
            st.markdown("**8. Missing Information**")
            missing = analysis.get("missing_information") or []
            if missing:
                for item in missing:
                    st.markdown(f"- {item}")
            else:
                st.write("None reported.")

        # Surface any failed regeneration attempt without discarding the previous result.
        if inc_id in errors_store:
            err = errors_store[inc_id]
            st.error(f"Latest regeneration failed: {err.get('error', 'Unknown error.')}")

        return

    if inc_id in errors_store:
        err = errors_store[inc_id]
        st.error(f"AI analysis unavailable: {err.get('error', 'Unknown error.')}")
        st.button("Retry AI Analysis", key=f"dialog_retry_ai_{inc_id}")
        return

    st.info("No AI analysis available for this error group yet.")


@st.dialog("AI Log Analysis", width="large", on_dismiss="rerun")
def _show_ai_analysis_dialog(row: dict) -> None:
    """Open a modal dialog running or displaying cached AI analysis for a grouped error."""
    inc_id = str(row["incident_id"])
    results_store = _get_ai_results_store()
    errors_store = _get_ai_errors_store()

    regen_key = f"dialog_regen_ai_{inc_id}"
    retry_key = f"dialog_retry_ai_{inc_id}"

    if st.session_state.get(regen_key) or st.session_state.get(retry_key):
        _run_ai_analysis_for_incidents([row], force_regenerate=True)
    elif inc_id not in results_store and inc_id not in errors_store:
        _run_ai_analysis_for_incidents([row], force_regenerate=False)

    _render_ai_analysis_content(row)


def _render_summary_metrics(df: pd.DataFrame) -> None:
    """Render the five Phase 2 parsed-log summary metric cards."""
    summary = get_log_summary(df)
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(label="Total Log Entries", value=summary["total"])
    with col2:
        st.metric(label="ERROR Count", value=summary["error"])
    with col3:
        st.metric(
            label="CRITICAL Count",
            value=summary["critical"],
            help="Includes CRITICAL and FATAL entries.",
        )
    with col4:
        st.metric(
            label="WARNING Count",
            value=summary["warning"],
            help="Includes WARNING and WARN entries.",
        )
    with col5:
        st.metric(label="INFO Count", value=summary["info"])


def _render_incident_summary_metrics(incidents_df: pd.DataFrame) -> None:
    """Render the five Phase 3 incident summary metric cards."""
    summary = get_incident_summary(incidents_df)
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(label="Total Incidents", value=summary["total_incidents"])
    with col2:
        st.metric(label="Critical Incidents", value=summary["critical"])
    with col3:
        st.metric(label="High Incidents", value=summary["high"])
    with col4:
        st.metric(label="Medium Incidents", value=summary["medium"])
    with col5:
        st.metric(label="Low Incidents", value=summary["low"])


def _is_error_group(levels: object) -> bool:
    """Return True if a grouped incident contains at least one ERROR/CRITICAL/FATAL entry."""
    if not isinstance(levels, (list, tuple, set)):
        return False
    return any(str(lvl).upper() in ERROR_LEVELS for lvl in levels)


def _render_ai_error_list_section(incidents_df: pd.DataFrame) -> None:
    """Render auto-grouped unique errors with per-entry AI Log Analysis modal buttons."""
    st.divider()
    st.markdown("#### AI Log Analysis")

    gemini_status = get_configuration_status()
    if not gemini_status.configured:
        st.info(
            f"{gemini_status.reason} "
            "Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) in `.env`."
        )
    else:
        st.caption(
            f"Grouped unique errors from the parsed logs (Gemini model: `{gemini_status.model}`). "
            "Only sanitized, bounded summaries and sample logs are sent. "
            "Results are cached per unique error for this session."
        )

    if incidents_df.empty:
        st.info("No errors or warnings were detected in the parsed log entries.")
        return

    filter_col1, filter_col2 = st.columns([1.4, 2.6])
    with filter_col1:
        include_warnings = st.checkbox(
            "Include WARNING / WARN entries",
            value=False,
            key="ai_list_include_warnings",
        )
    with filter_col2:
        ai_search = st.text_input(
            label="Search detected errors",
            placeholder="Filter by category, message, component, or incident ID...",
            label_visibility="collapsed",
            key="ai_list_search",
        )

    ai_df = incidents_df.copy()
    if not include_warnings:
        ai_df = ai_df[ai_df["levels"].apply(_is_error_group)].reset_index(drop=True)

    if ai_search.strip():
        query = ai_search.strip()
        search_mask = (
            ai_df["incident_id"].fillna("").astype(str).str.contains(query, case=False, regex=False)
            | ai_df["error_category"].fillna("").astype(str).str.contains(query, case=False, regex=False)
            | ai_df["error_description"].fillna("").astype(str).str.contains(query, case=False, regex=False)
            | ai_df["affected_components"].apply(
                lambda comps: query.lower() in ", ".join(comps).lower()
            )
        )
        ai_df = ai_df[search_mask].reset_index(drop=True)

    if ai_df.empty:
        if not include_warnings:
            st.info(
                "No ERROR, CRITICAL, or FATAL groups matched. "
                "Enable **Include WARNING / WARN entries** to inspect warnings."
            )
        else:
            st.info("No grouped errors match the current search filter.")
        return

    st.caption(
        f"Showing {len(ai_df)} unique error group{'s' if len(ai_df) != 1 else ''} "
        f"({int(ai_df['occurrences'].sum())} total occurrences)."
    )

    results_store = _get_ai_results_store()
    errors_store = _get_ai_errors_store()

    h_sev, h_err, h_comp, h_status, h_action = st.columns([0.9, 3.8, 1.5, 1.0, 1.6])
    with h_sev:
        st.caption("**Severity**")
    with h_err:
        st.caption("**Unique Error (Occurrences)**")
    with h_comp:
        st.caption("**Component(s)**")
    with h_status:
        st.caption("**AI Status**")
    with h_action:
        st.caption("**Action**")

    for row in ai_df.to_dict(orient="records"):
        inc_id = str(row["incident_id"])
        sev = str(row.get("severity", "Unknown"))
        sev_color = _SEVERITY_BADGE_COLORS.get(sev, "gray")
        occ = int(row.get("occurrences", 1))
        desc = str(row.get("error_description") or row.get("representative_message") or "")
        short_desc = f"{desc[:110]}…" if len(desc) > 110 else desc
        comps = ", ".join(row.get("affected_components") or []) or "Unknown"

        c_sev, c_err, c_comp, c_status, c_action = st.columns(
            [0.9, 3.8, 1.5, 1.0, 1.6],
            vertical_alignment="center",
        )
        with c_sev:
            st.markdown(f":{sev_color}[**{sev}**]")
        with c_err:
            st.markdown(f"**{row['error_category']}** &nbsp; `×{occ}`")
            st.caption(f"{inc_id} · {short_desc}")
        with c_comp:
            st.caption(comps)
        with c_status:
            if inc_id in results_store:
                st.markdown(":green[Analyzed]")
            elif inc_id in errors_store:
                st.markdown(":red[AI Error]")
            else:
                st.caption("Pending")
        with c_action:
            if inc_id in results_store:
                btn_label = "View AI Analysis"
                btn_type = "secondary"
            elif inc_id in errors_store:
                btn_label = "Retry AI"
                btn_type = "secondary"
            else:
                btn_label = "Analyze with AI"
                btn_type = "primary"

            if st.button(
                btn_label,
                key=f"open_ai_modal_{inc_id}",
                type=btn_type,
                use_container_width=True,
            ):
                _show_ai_analysis_dialog(row)


def _render_rule_based_incident_section(incidents_df: pd.DataFrame) -> None:
    """Render purely rule-based incident metrics, filters, table, CSV export, and details."""
    st.divider()
    st.markdown("### Rule-Based Error Analysis")
    st.caption(
        "Deterministic error detection, severity classification, normalization, "
        "and incident grouping derived solely from parsed log entries."
    )

    _render_incident_summary_metrics(incidents_df)

    if incidents_df.empty:
        st.info("No errors or warnings were detected in the parsed log entries.")
        return

    # Filters for severity, error category, and component.
    available_severities = [
        sev for sev in SEVERITY_ORDER if sev in set(incidents_df["severity"].astype(str))
    ]
    available_categories = sorted(incidents_df["error_category"].astype(str).unique().tolist())
    available_components = sorted(
        {
            comp
            for comp_list in incidents_df["affected_components"].tolist()
            for comp in comp_list
        }
    )

    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        selected_severities = st.multiselect(
            label="Filter by severity",
            options=available_severities,
            default=available_severities,
        )
    with fcol2:
        selected_categories = st.multiselect(
            label="Filter by error category",
            options=available_categories,
            default=available_categories,
        )
    with fcol3:
        selected_components = st.multiselect(
            label="Filter by component",
            options=available_components,
            default=available_components,
        )

    component_set = set(selected_components)
    mask = (
        incidents_df["severity"].isin(selected_severities)
        & incidents_df["error_category"].isin(selected_categories)
        & incidents_df["affected_components"].apply(
            lambda comps: any(c in component_set for c in comps)
        )
    )
    filtered_incidents_df = incidents_df[mask].reset_index(drop=True)

    st.caption(
        f"Showing {len(filtered_incidents_df)} of {len(incidents_df)} grouped incidents "
        f"({int(filtered_incidents_df['occurrences'].sum()) if not filtered_incidents_df.empty else 0} "
        "total matching error occurrences)."
    )

    if filtered_incidents_df.empty:
        st.warning("No incidents match the selected filters.")
        return

    # Display Incident Table with requested columns.
    display_table = pd.DataFrame(
        {
            "Incident ID": filtered_incidents_df["incident_id"],
            "Severity": filtered_incidents_df["severity"],
            "Error category": filtered_incidents_df["error_category"],
            "Error description": filtered_incidents_df["error_description"],
            "Occurrences": filtered_incidents_df["occurrences"],
            "First seen": filtered_incidents_df["first_seen"].fillna("Unknown"),
            "Last seen": filtered_incidents_df["last_seen"].fillna("Unknown"),
            "Affected components": filtered_incidents_df["affected_components"].apply(
                lambda comps: ", ".join(comps) if comps else "Unknown"
            ),
        }
    )
    st.dataframe(display_table, width="stretch", hide_index=True)

    incident_csv = display_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Grouped Incidents as CSV",
        data=incident_csv,
        file_name="grouped_incidents.csv",
        mime="text/csv",
    )


def render_log_analysis() -> None:
    """Render the Log Analysis upload, parsing, error grouping, and export page."""
    st.subheader("Log Analysis")
    st.write(
        "Upload one or more `.log` or `.txt` files to parse structured entries, "
        "inspect multiline stack traces, detect and group errors into incidents, "
        "and export results as CSV."
    )

    uploader_version = int(st.session_state.get(_SESSION_UPLOADER_VERSION_KEY, 0))
    allowed_types = [ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS]
    uploaded_files = st.file_uploader(
        label="Upload log files",
        type=allowed_types,
        accept_multiple_files=True,
        key=f"log_file_uploader_{uploader_version}",
        help="Supported formats: .log and .txt. You can upload multiple files at once.",
    )

    parsed_df = st.session_state.get(_SESSION_DF_KEY)
    stored_files_meta = st.session_state.get(_SESSION_FILES_KEY, [])

    if uploaded_files:
        file_metadata = [
            {"Filename": file.name, "File Size": format_file_size(int(file.size))}
            for file in uploaded_files
        ]
        st.markdown("#### Uploaded Files")
        st.dataframe(pd.DataFrame(file_metadata), width="stretch", hide_index=True)

        current_signature = _build_files_signature(uploaded_files)
        stored_signature = st.session_state.get(_SESSION_SIGNATURE_KEY)
        if stored_signature is not None and stored_signature != current_signature:
            st.warning("Uploaded files changed. Click **Analyze Logs** to re-parse.")

        action_col1, action_col2, _ = st.columns([1.2, 1.3, 2.5])
        with action_col1:
            analyze_clicked = st.button("Analyze Logs", type="primary", use_container_width=True)
        with action_col2:
            clear_clicked = (
                st.button("Clear Analysis", use_container_width=True)
                if parsed_df is not None
                else False
            )

        if clear_clicked:
            _clear_all_log_state()
            st.rerun()

        if analyze_clicked:
            with st.spinner("Parsing uploaded log files and grouping errors..."):
                try:
                    parsed_df = parse_log_files(uploaded_files)
                except Exception as exc:
                    st.error(f"Failed to parse uploaded log files: {exc}")
                    return

                st.session_state[_SESSION_DF_KEY] = parsed_df
                st.session_state[_SESSION_SIGNATURE_KEY] = current_signature
                st.session_state[_SESSION_FILES_KEY] = file_metadata
                _clear_analysis_state()

                if not parsed_df.empty:
                    try:
                        incidents_df, detected_df = analyze_errors(parsed_df)
                        st.session_state[_SESSION_INCIDENTS_KEY] = incidents_df
                        st.session_state[_SESSION_DETECTED_KEY] = detected_df
                    except Exception as exc:
                        st.error(f"Logs parsed, but automatic error grouping failed: {exc}")
    elif parsed_df is not None:
        # Preserve session analysis across tab navigation until explicitly cleared.
        header_col, clear_col = st.columns([3.5, 1.2])
        with header_col:
            st.markdown("#### Analyzed Files (Saved in Session)")
        with clear_col:
            if st.button("Clear Analysis", use_container_width=True):
                _clear_all_log_state()
                st.rerun()
        if stored_files_meta:
            st.dataframe(pd.DataFrame(stored_files_meta), width="stretch", hide_index=True)
    else:
        st.info("Upload `.log` or `.txt` files above to get started.")
        return

    parsed_df = st.session_state.get(_SESSION_DF_KEY)
    if parsed_df is None:
        return

    st.divider()
    st.markdown("#### Summary Metrics")
    _render_summary_metrics(parsed_df)

    if parsed_df.empty:
        st.warning("No log entries were found in the uploaded file(s).")
        return

    st.divider()
    with st.expander(f"Parsed Logs ({len(parsed_df)} total entries)", expanded=False):
        available_levels = sorted(
            parsed_df["level"].fillna("Unknown").astype(str).unique().tolist()
        )
        default_levels = [
            lvl for lvl in available_levels if lvl.upper() in _CRITICAL_LEVELS
        ]

        filter_col1, filter_col2 = st.columns([1, 2])
        with filter_col1:
            selected_levels = st.multiselect(
                label="Filter by log level",
                options=available_levels,
                default=default_levels,
                key="parsed_logs_level_filter",
            )
        with filter_col2:
            search_query = st.text_input(
                label="Search logs",
                placeholder="Filter by component, message, or raw log text...",
                key="parsed_logs_search",
            )

        filtered_df = parsed_df[parsed_df["level"].isin(selected_levels)]
        if search_query.strip():
            query = search_query.strip()
            text_mask = (
                filtered_df["component"]
                .fillna("")
                .astype(str)
                .str.contains(query, case=False, regex=False)
                | filtered_df["message"]
                .fillna("")
                .astype(str)
                .str.contains(query, case=False, regex=False)
                | filtered_df["raw_log"]
                .fillna("")
                .astype(str)
                .str.contains(query, case=False, regex=False)
            )
            filtered_df = filtered_df[text_mask]

        filtered_df = filtered_df[OUTPUT_COLUMNS].reset_index(drop=True)

        if filtered_df.empty:
            if not selected_levels and not default_levels:
                st.info(
                    "No CRITICAL or FATAL entries were found. "
                    "Select additional log levels above to view other entries."
                )
            else:
                st.info("No parsed log entries match the current filters.")
        else:
            show_all_rows = st.checkbox(
                "Show all matching rows",
                value=False,
                key="parsed_logs_show_all",
                disabled=len(filtered_df) <= 3,
            )
            display_df = filtered_df if show_all_rows else filtered_df.head(3)
            st.caption(
                f"Showing {len(display_df)} of {len(filtered_df)} matching entries "
                f"({len(parsed_df)} total parsed)."
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Parsed Logs as CSV",
            data=csv_data,
            file_name="parsed_logs.csv",
            mime="text/csv",
            disabled=filtered_df.empty,
        )

    # Ensure grouped incidents exist if session state held parsed logs from an older run.
    incidents_df = st.session_state.get(_SESSION_INCIDENTS_KEY)
    if incidents_df is None:
        try:
            incidents_df, detected_df = analyze_errors(parsed_df)
            st.session_state[_SESSION_INCIDENTS_KEY] = incidents_df
            st.session_state[_SESSION_DETECTED_KEY] = detected_df
        except Exception as exc:
            st.error(f"Failed to group errors from parsed logs: {exc}")
            return

    _render_ai_error_list_section(incidents_df)
    _render_rule_based_incident_section(incidents_df)
