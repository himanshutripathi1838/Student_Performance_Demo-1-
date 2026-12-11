import html
import pandas as pd
import streamlit as st
from backend import repositories as repo
from ui.shared import dataframe_to_pdf_bytes, render_html, sanitize_df_for_spreadsheet


def _render_report_panel(
    panel_title: str,
    df: pd.DataFrame,
    meta: dict,
    file_slug: str,
    key_prefix: str,
    empty_msg: str,
):
    with st.container(border=True):
        st.markdown(f'<div class="card-heading">{html.escape(panel_title)}</div>', unsafe_allow_html=True)
        render_html(
            f"""
            <div style="font-size:12px; color:#64748B; margin-bottom:10px;">
                <strong>Session:</strong> {html.escape(str(meta['session']))} &bull;
                <strong>Class:</strong> {html.escape(str(meta['class_name']))} &bull;
                <strong>Subject:</strong> {html.escape(str(meta['subject']))} &bull;
                <strong>Model Version:</strong> <code>{html.escape(str(meta['model_version']))}</code> &bull;
                <strong>Generated:</strong> {html.escape(str(meta['generated_at']))}
            </div>
            """
        )

        if df.empty:
            st.info(empty_msg)
            return

        st.dataframe(df, use_container_width=True, hide_index=True, height=340)
        st.caption(f"Showing {len(df)} authorized record(s).")

        b1, b2, _ = st.columns([1.2, 1.2, 2.0])
        safe_df = sanitize_df_for_spreadsheet(df)
        csv_bytes = safe_df.to_csv(index=False).encode("utf-8")
        pdf_bytes = dataframe_to_pdf_bytes(panel_title, meta, safe_df)

        with b1:
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name=f"{file_slug}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{key_prefix}_csv",
            )
        with b2:
            st.download_button(
                "Export PDF Report",
                data=pdf_bytes,
                file_name=f"{file_slug}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"{key_prefix}_pdf",
            )


def render_faculty_reports_and_history(user: dict, auth_ctx):
    """Phase 8: Combined Faculty Reports & History (6 report views + CSV/PDF export with metadata)."""
    render_html(
        f"""
        <div class="page-title">Reports &amp; History</div>
        <div class="page-subtitle">Generate auditable prediction, upload, student, class, subject, and mentoring reports for {html.escape(str(user.get('college_name') or 'your college'))}.</div>
        """
    )

    f_sess = st.session_state.get("rep_f_sess", "All Sessions")
    f_crs = st.session_state.get("rep_f_crs", "All Courses")
    f_cls = st.session_state.get("rep_f_cls", "All Classes")
    f_sub = st.session_state.get("rep_f_sub", "All Subjects")
    f_cat = st.session_state.get("rep_f_cat", "All")

    rep_data = repo.get_faculty_reports_data(auth_ctx, f_sess, f_crs, f_cls, f_sub, f_cat)
    opts = rep_data["filter_options"]

    reset_needed = False
    if f_sess not in opts["sessions"]:
        f_sess = "All Sessions"
        st.session_state["rep_f_sess"] = f_sess
        reset_needed = True
    if f_crs not in opts["courses"]:
        f_crs = "All Courses"
        st.session_state["rep_f_crs"] = f_crs
        reset_needed = True
    if f_cls not in opts["classes"]:
        f_cls = "All Classes"
        st.session_state["rep_f_cls"] = f_cls
        reset_needed = True
    if f_sub not in opts["subjects"]:
        f_sub = "All Subjects"
        st.session_state["rep_f_sub"] = f_sub
        reset_needed = True
    if reset_needed:
        rep_data = repo.get_faculty_reports_data(auth_ctx, f_sess, f_crs, f_cls, f_sub, f_cat)
        opts = rep_data["filter_options"]

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.2, 1.1, 1.2, 0.9, 0.75])
        sel_sess = c1.selectbox("Session", opts["sessions"], key="rep_f_sess")
        sel_crs = c2.selectbox("Course", opts["courses"], key="rep_f_crs")
        sel_cls = c3.selectbox("Class", opts["classes"], key="rep_f_cls")
        sel_sub = c4.selectbox("Subject", opts["subjects"], key="rep_f_sub")
        sel_cat = c5.selectbox("Category", ["All", "Good", "Average", "At Risk"], key="rep_f_cat")
        with c6:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("Reset", key="rep_f_reset", use_container_width=True):
                st.session_state["rep_f_sess"] = "All Sessions"
                st.session_state["rep_f_crs"] = "All Courses"
                st.session_state["rep_f_cls"] = "All Classes"
                st.session_state["rep_f_sub"] = "All Subjects"
                st.session_state["rep_f_cat"] = "All"
                st.rerun()

    if (sel_sess, sel_crs, sel_cls, sel_sub, sel_cat) != (f_sess, f_crs, f_cls, f_sub, f_cat):
        rep_data = repo.get_faculty_reports_data(auth_ctx, sel_sess, sel_crs, sel_cls, sel_sub, sel_cat)

    meta = rep_data["metadata"]

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Prediction History",
        "Upload History",
        "Student-Wise Reports",
        "Class-Wise Reports",
        "Subject-Wise Reports",
        "Mentoring Reports",
    ])

    with t1:
        _render_report_panel(
            "Prediction Audit History",
            rep_data["prediction_history_df"],
            meta,
            f"prediction_history_{user.get('username', 'faculty')}",
            "rep_pred_hist",
            "No prediction history recorded for your selected scope yet.",
        )

    with t2:
        _render_report_panel(
            "Authorized Dataset Upload History",
            rep_data["upload_history_df"],
            meta,
            f"upload_history_{user.get('username', 'faculty')}",
            "rep_up_hist",
            "No upload attempts found for your selected scope yet.",
        )

    with t3:
        _render_report_panel(
            "Student-Wise Academic & Prediction Report (Anonymised)",
            rep_data["student_wise_df"],
            meta,
            f"student_wise_report_{user.get('username', 'faculty')}",
            "rep_stu_wise",
            "No evaluated student records match the current filters.",
        )

    with t4:
        _render_report_panel(
            "Class-Wise Cohort Summary Report",
            rep_data["class_wise_df"],
            meta,
            f"class_wise_report_{user.get('username', 'faculty')}",
            "rep_cls_wise",
            "No class cohort summaries available for the current filters.",
        )

    with t5:
        _render_report_panel(
            "Subject-Wise Performance Report",
            rep_data["subject_wise_df"],
            meta,
            f"subject_wise_report_{user.get('username', 'faculty')}",
            "rep_sub_wise",
            "No subject performance summaries available for the current filters.",
        )

    with t6:
        _render_report_panel(
            "Closed-Loop Mentoring & Intervention Report",
            rep_data["mentoring_reports_df"],
            meta,
            f"mentoring_report_{user.get('username', 'faculty')}",
            "rep_ment",
            "No mentoring plans recorded for your selected scope yet.",
        )

    render_html('<div class="footer-note">Student IDs are anonymised in all CSV and PDF exports. Predictions are estimates; final decisions remain with faculty.</div>')
