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
from backend.jira_client import (
    JiraClientError,
    add_occurrence_comment,
    build_issue_summary,
    build_jira_labels,
    build_plain_description,
    create_jira_issue,
    find_issues_by_fingerprints,
    find_similar_issues,
    get_jira_configuration_status,
    map_severity_to_priority,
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
_SESSION_JIRA_LINKS_KEY = "jira_linked_issues"
_SESSION_JIRA_SEARCH_KEY = "jira_duplicate_searches"
_SESSION_JIRA_ERRORS_KEY = "jira_action_errors"
_SESSION_JIRA_COMMENTS_KEY = "jira_occurrence_comments"
_SESSION_JIRA_SYNCED_KEY = "jira_links_synced"
_SESSION_JIRA_SYNC_WARNING_KEY = "jira_sync_warning"
_SESSION_UPLOADER_VERSION_KEY = "log_uploader_version"

_JIRA_ISSUE_TYPE_OPTIONS: tuple[str, ...] = ("Bug", "Task", "Incident", "Story")
_JIRA_PRIORITY_OPTIONS: tuple[str, ...] = ("Highest", "High", "Medium", "Low", "Lowest")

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


def _clear_jira_state() -> None:
    """Clear cached Jira links, duplicate lookup results, and errors."""
    st.session_state.pop(_SESSION_JIRA_LINKS_KEY, None)
    st.session_state.pop(_SESSION_JIRA_SEARCH_KEY, None)
    st.session_state.pop(_SESSION_JIRA_ERRORS_KEY, None)
    st.session_state.pop(_SESSION_JIRA_COMMENTS_KEY, None)
    st.session_state.pop(_SESSION_JIRA_SYNCED_KEY, None)
    st.session_state.pop(_SESSION_JIRA_SYNC_WARNING_KEY, None)


def _clear_analysis_state() -> None:
    """Clear stored incident analysis and cached AI/Jira results from session state."""
    st.session_state.pop(_SESSION_INCIDENTS_KEY, None)
    st.session_state.pop(_SESSION_DETECTED_KEY, None)
    _clear_ai_state()
    _clear_jira_state()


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


def _get_jira_links_store() -> dict[str, dict]:
    """Return session dictionary mapping incident ID to linked/created Jira ticket metadata."""
    if _SESSION_JIRA_LINKS_KEY not in st.session_state:
        st.session_state[_SESSION_JIRA_LINKS_KEY] = {}
    return st.session_state[_SESSION_JIRA_LINKS_KEY]


def _get_jira_search_store() -> dict[str, dict]:
    """Return session dictionary caching duplicate search results by incident ID."""
    if _SESSION_JIRA_SEARCH_KEY not in st.session_state:
        st.session_state[_SESSION_JIRA_SEARCH_KEY] = {}
    return st.session_state[_SESSION_JIRA_SEARCH_KEY]


def _get_jira_errors_store() -> dict[str, str]:
    """Return session dictionary storing latest Jira error message by incident ID."""
    if _SESSION_JIRA_ERRORS_KEY not in st.session_state:
        st.session_state[_SESSION_JIRA_ERRORS_KEY] = {}
    return st.session_state[_SESSION_JIRA_ERRORS_KEY]


def _get_jira_comments_store() -> dict[str, str]:
    """Return session dictionary tracking latest occurrence comment ID by incident ID."""
    if _SESSION_JIRA_COMMENTS_KEY not in st.session_state:
        st.session_state[_SESSION_JIRA_COMMENTS_KEY] = {}
    return st.session_state[_SESSION_JIRA_COMMENTS_KEY]


def _sync_existing_jira_links(incidents_df: pd.DataFrame) -> int:
    """Batch-sync existing Jira tickets matching grouped incident fingerprints.

    Open issues are auto-linked into ``jira_linked_issues`` so any user uploading
    the same log immediately sees the existing Jira ticket link. Closed/Done
    matches are cached as ``exact_closed_matches`` so the modal flags regressions.
    """
    jira_status = get_jira_configuration_status()
    if not jira_status.configured or incidents_df is None or incidents_df.empty:
        st.session_state[_SESSION_JIRA_SYNCED_KEY] = True
        st.session_state.pop(_SESSION_JIRA_SYNC_WARNING_KEY, None)
        return 0

    links_store = _get_jira_links_store()
    search_store = _get_jira_search_store()
    try:
        matches = find_issues_by_fingerprints(incidents_df.to_dict(orient="records"))
    except JiraClientError as exc:
        st.session_state[_SESSION_JIRA_SYNCED_KEY] = True
        st.session_state[_SESSION_JIRA_SYNC_WARNING_KEY] = exc.message
        return 0

    linked_count = 0
    for inc_id, issue in matches.items():
        if issue.get("status_category", "").lower() == "done":
            # Keep closed matches ready for regression linking without auto-commenting.
            existing_search = search_store.get(inc_id)
            if not existing_search:
                search_store[inc_id] = {
                    "fingerprint": "",
                    "exact_open_match": None,
                    "exact_closed_matches": [issue],
                    "similar_open_matches": [],
                }
        else:
            links_store[inc_id] = issue
            linked_count += 1

    st.session_state[_SESSION_JIRA_SYNCED_KEY] = True
    st.session_state.pop(_SESSION_JIRA_SYNC_WARNING_KEY, None)
    return linked_count


def _render_jira_create_form(
    row: dict,
    analysis: dict | None,
    *,
    jira_project_key: str,
    default_issue_type: str,
    key_suffix: str = "default",
    relates_to_key: str | None = None,
    force_create: bool = False,
) -> None:
    """Render an editable Jira ticket creation form with duplicate-safe submission."""
    inc_id = str(row["incident_id"])
    links_store = _get_jira_links_store()
    errors_store = _get_jira_errors_store()

    default_summary = build_issue_summary(row)
    default_desc = build_plain_description(row, analysis)
    default_priority = map_severity_to_priority(str(row.get("severity") or ""))
    app_name = (
        str(analysis.get("application_name")).strip()
        if analysis and analysis.get("application_name")
        else ""
    )
    if not app_name or app_name.lower() == "unknown":
        app_name = infer_application_name(row)
    labels_preview = build_jira_labels(row, application_name=app_name)

    type_options = list(_JIRA_ISSUE_TYPE_OPTIONS)
    if default_issue_type and default_issue_type not in type_options:
        type_options.insert(0, default_issue_type)
    type_index = type_options.index(default_issue_type) if default_issue_type in type_options else 0
    prio_index = (
        _JIRA_PRIORITY_OPTIONS.index(default_priority)
        if default_priority in _JIRA_PRIORITY_OPTIONS
        else 2
    )

    with st.form(key=f"jira_create_form_{inc_id}_{key_suffix}"):
        f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1.2])
        with f_col1:
            project_val = st.text_input(
                "Project Key",
                value=jira_project_key,
                disabled=True,
            )
        with f_col2:
            issue_type_val = st.selectbox(
                "Issue Type",
                options=type_options,
                index=type_index,
            )
        with f_col3:
            priority_val = st.selectbox(
                "Priority",
                options=list(_JIRA_PRIORITY_OPTIONS),
                index=prio_index,
            )

        summary_val = st.text_input("Summary", value=default_summary, max_chars=240)
        description_val = st.text_area(
            "Description (sanitized)",
            value=default_desc,
            height=200,
        )
        st.caption(f"**Labels to attach:** `{', '.join(labels_preview)}`")
        if relates_to_key:
            st.caption(f"Will link as **Relates to** `{relates_to_key}` (regression tracking).")

        submit_label = "Create Separate Jira Ticket" if force_create else "Create Jira Ticket"
        submitted = st.form_submit_button(submit_label, type="primary")

    if submitted:
        with st.spinner("Creating Jira ticket (with duplicate re-check)..."):
            try:
                outcome = create_jira_issue(
                    row,
                    analysis,
                    summary=summary_val,
                    description_text=description_val,
                    issue_type=issue_type_val,
                    priority=priority_val,
                    project_key=project_val,
                    relates_to_key=relates_to_key,
                    force_create=force_create,
                )
                links_store[inc_id] = {
                    **outcome["issue"],
                    "linked_via": "created" if outcome["created"] else "duplicate_guard",
                }
                errors_store.pop(inc_id, None)
                if outcome.get("duplicate_found"):
                    links_store[inc_id]["linked_via"] = "duplicate_guard"
                st.rerun(scope="fragment")
            except JiraClientError as exc:
                errors_store[inc_id] = exc.message


def _render_jira_ticket_section(row: dict, analysis: dict | None) -> None:
    """Render duplicate-aware Jira ticket lookup, auto-linking, commenting, and creation UI."""
    inc_id = str(row["incident_id"])
    st.divider()
    st.markdown("##### Jira Ticket Integration")

    jira_status = get_jira_configuration_status()
    if not jira_status.configured:
        st.info(
            f"{jira_status.reason} Set `JIRA_BASE_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN`, "
            "and `JIRA_PROJECT_KEY` in `.env` to enable Jira ticket creation and duplicate checks."
        )
        return

    links_store = _get_jira_links_store()
    search_store = _get_jira_search_store()
    errors_store = _get_jira_errors_store()
    comments_store = _get_jira_comments_store()

    st.caption(
        f"Connected project: `{jira_status.project_key}` (`{jira_status.base_url}`). "
        "Checks for exact & similar open tickets before creating to prevent duplicates."
    )

    # Case 1: Already linked/created in this session.
    if inc_id in links_store:
        linked = links_store[inc_id]
        issue_key = linked["key"]
        issue_url = linked["url"]
        via = linked.get("linked_via", "linked")
        verb = "Created" if via == "created" else "Linked"

        if via == "duplicate_guard":
            st.warning(
                f"**Duplicate prevented:** Another user already raised **`{issue_key}`** "
                f"for this error — linked automatically: {linked.get('summary', '')} "
                f"*({linked.get('status', 'Open')})*"
            )
        else:
            st.success(
                f"**{verb} Jira ticket:** `{issue_key}` — {linked.get('summary', '')} "
                f"*({linked.get('status', 'Open')})*"
            )
        if inc_id in comments_store:
            st.caption(f"Occurrence comment added to `{issue_key}` (ID: `{comments_store[inc_id]}`).")

        act1, act2, act3 = st.columns([1.4, 1.8, 1.2])
        with act1:
            st.link_button(f"Open {issue_key} ↗", url=issue_url, use_container_width=True)
        with act2:
            if st.button(
                f"Add Occurrence Comment",
                key=f"jira_comment_{inc_id}_{issue_key}",
                use_container_width=True,
            ):
                with st.spinner(f"Adding occurrence comment to {issue_key}..."):
                    try:
                        res = add_occurrence_comment(issue_key, row)
                        comments_store[inc_id] = res.get("comment_id") or "posted"
                        errors_store.pop(inc_id, None)
                        st.rerun(scope="fragment")
                    except JiraClientError as exc:
                        errors_store[inc_id] = exc.message
        with act3:
            if st.button(
                "Recheck Jira",
                key=f"jira_recheck_{inc_id}",
                use_container_width=True,
            ):
                links_store.pop(inc_id, None)
                search_store.pop(inc_id, None)
                errors_store.pop(inc_id, None)
                comments_store.pop(inc_id, None)
                with st.spinner("Rechecking Jira for duplicates..."):
                    try:
                        search_store[inc_id] = find_similar_issues(row)
                        st.rerun(scope="fragment")
                    except JiraClientError as exc:
                        errors_store[inc_id] = exc.message

        if inc_id in errors_store:
            st.error(errors_store[inc_id])
        return

    # Action trigger: check Jira for duplicates before creating.
    if inc_id not in search_store:
        if st.button(
            "Check & Raise Jira Ticket",
            key=f"jira_check_btn_{inc_id}",
            type="secondary",
        ):
            with st.spinner("Checking Jira for existing or similar tickets..."):
                try:
                    search_store[inc_id] = find_similar_issues(row)
                    errors_store.pop(inc_id, None)
                    st.rerun(scope="fragment")
                except JiraClientError as exc:
                    errors_store[inc_id] = exc.message

        if inc_id in errors_store:
            st.error(errors_store[inc_id])
        return

    matches = search_store[inc_id]
    exact_open = matches.get("exact_open_match")
    exact_closed = matches.get("exact_closed_matches") or []
    similar_open = matches.get("similar_open_matches") or []

    # Layer 1 hit: exact open duplicate found!
    if exact_open is not None:
        dup_key = exact_open["key"]
        st.warning(
            f"**Similar open Jira ticket already exists:** `{dup_key}` — "
            f"{exact_open['summary']} *({exact_open['status']})*"
        )
        b1, b2, b3 = st.columns([1.6, 1.4, 1.6])
        with b1:
            if st.button(
                f"Link {dup_key} to This Error",
                key=f"jira_link_exact_{inc_id}_{dup_key}",
                type="primary",
                use_container_width=True,
            ):
                links_store[inc_id] = {**exact_open, "linked_via": "linked"}
                errors_store.pop(inc_id, None)
                st.rerun(scope="fragment")
        with b2:
            st.link_button(
                f"Open {dup_key} ↗",
                url=exact_open["url"],
                use_container_width=True,
            )
        with b3:
            if st.button(
                "Comment & Link",
                key=f"jira_comment_link_{inc_id}_{dup_key}",
                use_container_width=True,
            ):
                with st.spinner(f"Posting occurrence update to {dup_key}..."):
                    try:
                        res = add_occurrence_comment(dup_key, row)
                        links_store[inc_id] = {**exact_open, "linked_via": "linked"}
                        comments_store[inc_id] = res.get("comment_id") or "posted"
                        errors_store.pop(inc_id, None)
                        st.rerun(scope="fragment")
                    except JiraClientError as exc:
                        errors_store[inc_id] = exc.message

        with st.expander("Create a separate ticket anyway", expanded=False):
            st.caption(
                "Only use this if this error is genuinely distinct from the existing open ticket."
            )
            _render_jira_create_form(
                row,
                analysis,
                jira_project_key=jira_status.project_key,
                default_issue_type=jira_status.issue_type,
                key_suffix="override",
                force_create=True,
            )

        if inc_id in errors_store:
            st.error(errors_store[inc_id])
        return

    # Layer 2 hits: possible similar open tickets (e.g. manually created tickets).
    if similar_open:
        st.info(
            f"Found **{len(similar_open)}** possibly similar open ticket"
            f"{'s' if len(similar_open) != 1 else ''} in `{jira_status.project_key}`. "
            "Link an existing ticket to avoid duplicates, or create a new one below."
        )
        for cand in similar_open:
            cand_key = cand["key"]
            pct = int(round(float(cand.get("similarity") or 0.0) * 100))
            sc1, sc2, sc3 = st.columns([3.0, 1.1, 1.3], vertical_alignment="center")
            with sc1:
                st.markdown(f"**`{cand_key}`** — {cand['summary']}")
                st.caption(f"Status: {cand['status']} · Similarity: ~{pct}%")
            with sc2:
                st.link_button("View ↗", url=cand["url"], use_container_width=True)
            with sc3:
                if st.button(
                    f"Link {cand_key}",
                    key=f"jira_link_sim_{inc_id}_{cand_key}",
                    use_container_width=True,
                ):
                    links_store[inc_id] = {**cand, "linked_via": "linked"}
                    errors_store.pop(inc_id, None)
                    st.rerun(scope="fragment")

    relates_to_key: str | None = None
    if exact_closed:
        closed = exact_closed[0]
        relates_to_key = closed["key"]
        st.warning(
            f"Previously resolved ticket matched this fingerprint: **`{relates_to_key}`** — "
            f"{closed['summary']} *({closed['status']})*. Creating a new ticket will link it as **Relates to** `{relates_to_key}`."
        )
    elif not similar_open:
        st.success(f"No duplicate Jira ticket found in `{jira_status.project_key}`.")

    _render_jira_create_form(
        row,
        analysis,
        jira_project_key=jira_status.project_key,
        default_issue_type=jira_status.issue_type,
        key_suffix="new",
        relates_to_key=relates_to_key,
        force_create=False,
    )

    if inc_id in errors_store:
        st.error(errors_store[inc_id])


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

        _render_jira_ticket_section(row, analysis)
        return

    if inc_id in errors_store:
        err = errors_store[inc_id]
        st.error(f"AI analysis unavailable: {err.get('error', 'Unknown error.')}")
        st.button("Retry AI Analysis", key=f"dialog_retry_ai_{inc_id}")
        _render_jira_ticket_section(row, None)
        return

    st.info("No AI analysis available for this error group yet.")
    _render_jira_ticket_section(row, None)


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

    jira_configured = get_jira_configuration_status().configured
    if jira_configured and not st.session_state.get(_SESSION_JIRA_SYNCED_KEY):
        with st.spinner("Checking Jira for existing linked tickets..."):
            _sync_existing_jira_links(incidents_df)

    filter_col1, filter_col2, filter_col3 = st.columns([1.4, 2.2, 0.9])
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
    with filter_col3:
        if jira_configured and st.button(
            "Sync Jira",
            key="sync_jira_links_btn",
            use_container_width=True,
            help="Re-check Jira Cloud for existing or newly created tickets matching these errors.",
        ):
            with st.spinner("Syncing Jira tickets..."):
                found = _sync_existing_jira_links(incidents_df)
            if not st.session_state.get(_SESSION_JIRA_SYNC_WARNING_KEY):
                st.toast(f"Synced Jira — {found} open linked ticket(s) found.")

    sync_warning = st.session_state.get(_SESSION_JIRA_SYNC_WARNING_KEY)
    if sync_warning:
        st.caption(f":orange[Jira auto-sync unavailable: {sync_warning}]")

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
    jira_links_store = _get_jira_links_store()
    jira_search_store = _get_jira_search_store()

    h_sev, h_err, h_comp, h_status, h_action = st.columns([0.85, 3.55, 1.4, 1.35, 1.55])
    with h_sev:
        st.caption("**Severity**")
    with h_err:
        st.caption("**Unique Error (Occurrences)**")
    with h_comp:
        st.caption("**Component(s)**")
    with h_status:
        st.caption("**AI / Jira Status**")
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
            [0.85, 3.55, 1.4, 1.35, 1.55],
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
            if inc_id in jira_links_store:
                linked_issue = jira_links_store[inc_id]
                issue_key = linked_issue["key"]
                issue_url = linked_issue["url"]
                issue_status = linked_issue.get("status", "Open")
                st.markdown(f"[`{issue_key}` ↗]({issue_url}) · *{issue_status}*")
            elif inc_id in jira_search_store and jira_search_store[inc_id].get("exact_closed_matches"):
                closed_issue = jira_search_store[inc_id]["exact_closed_matches"][0]
                st.markdown(f"[`{closed_issue['key']}` ↗]({closed_issue['url']}) · *Resolved*")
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
                        _sync_existing_jira_links(incidents_df)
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
