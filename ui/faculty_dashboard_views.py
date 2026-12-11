import html
from urllib.parse import quote
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from backend import repositories as repo
from ui.shared import clear_auth_query_params, dataframe_to_excel_bytes, render_html, status_pill_html


FACULTY_SECTIONS = [
    "Dashboard",
    "My Classes",
    "Data Management",
    "Model Training",
    "Performance Prediction",
    "Academic Analytics",
    "Mentoring & Interventions",
    "Reports & History",
    "My Profile & Settings",
]

_SECTION_META = {
    "Dashboard": {
        "slug": "dashboard",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>',
    },
    "My Classes": {
        "slug": "my_classes",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    },
    "Data Management": {
        "slug": "data_management",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    },
    "Model Training": {
        "slug": "model_training",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v4"/><path d="M12 18v4"/><path d="m4.93 4.93 2.83 2.83"/><path d="m16.24 16.24 2.83 2.83"/><path d="M2 12h4"/><path d="M18 12h4"/><path d="m4.93 19.07 2.83-2.83"/><path d="m16.24 7.76 2.83-2.83"/></svg>',
    },
    "Performance Prediction": {
        "slug": "performance_prediction",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    },
    "Academic Analytics": {
        "slug": "academic_analytics",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    },
    "Mentoring & Interventions": {
        "slug": "mentoring_interventions",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    },
    "Reports & History": {
        "slug": "reports_history",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    },
    "My Profile & Settings": {
        "slug": "my_profile_settings",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="4"/><path d="M20 21a8 8 0 1 0-16 0"/></svg>',
    },
}


def _svg_data_uri(svg_template: str, stroke_color: str) -> str:
    raw = svg_template.replace("CURRENT", stroke_color)
    return f"data:image/svg+xml;utf8,{quote(raw)}"


def _inject_faculty_nav_css(active_section: str):
    icon_rules = []
    for sec in FACULTY_SECTIONS:
        meta = _SECTION_META[sec]
        slug = meta["slug"]
        is_active = sec == active_section
        stroke = "#2DD4A0" if is_active else "#475569"
        uri = _svg_data_uri(meta["svg"], stroke)
        if is_active:
            icon_rules.append(
                f"""
                div[class*="st-key-faculty_nav_rail"] div[class*="st-key-fnav_{slug}"] button,
                div[class*="st-key-faculty_nav_rail"] div[class*="st-key-fnav_{slug}"] button:hover {{
                    background: #1B2340 !important;
                    background-color: #1B2340 !important;
                    color: #FFFFFF !important;
                    border: 1px solid #1B2340 !important;
                    border-left: 4px solid #2DD4A0 !important;
                    box-shadow: 0 3px 8px rgba(27, 35, 64, 0.14) !important;
                }}
                div[class*="st-key-faculty_nav_rail"] div[class*="st-key-fnav_{slug}"] button p {{
                    color: #FFFFFF !important;
                }}
                div[class*="st-key-faculty_nav_rail"] div[class*="st-key-fnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )
        else:
            icon_rules.append(
                f"""
                div[class*="st-key-fnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )

    css = f"""
    <style>
        div[class*="st-key-faculty_nav_rail"] {{
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 14px !important;
            padding: 16px 14px !important;
            box-shadow: 0 4px 14px rgba(27, 35, 64, 0.05) !important;
        }}
        div[class*="st-key-fnav_"] button {{
            justify-content: flex-start !important;
            text-align: left !important;
            background-color: #F8FAFC !important;
            color: #334155 !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 9px 12px 9px 36px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
            position: relative !important;
            min-height: 40px !important;
            margin-bottom: 2px !important;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
        }}
        div[class*="st-key-fnav_"] button p {{
            margin: 0 !important;
            white-space: normal !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
            line-height: 1.25 !important;
        }}
        div[class*="st-key-fnav_"] button:hover {{
            background-color: #EEF1FB !important;
            color: #1B2340 !important;
            border-color: #CBD5E1 !important;
        }}
        div[class*="st-key-fnav_"] button::before {{
            content: "" !important;
            position: absolute !important;
            left: 12px !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            width: 16px !important;
            height: 16px !important;
            background-repeat: no-repeat !important;
            background-size: contain !important;
            background-position: center !important;
        }}
        div[class*="st-key-fnav_signout"] button {{
            padding: 8px 12px !important;
            justify-content: center !important;
            background-color: #FFF1F2 !important;
            color: #9F1239 !important;
            border: 1px solid #FECDD3 !important;
        }}
        div[class*="st-key-fnav_signout"] button:hover {{
            background-color: #FFE4E6 !important;
            color: #881337 !important;
        }}
        .fac-kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 2px 10px rgba(27, 35, 64, 0.04);
            height: 100%;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}
        .fac-kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(27, 35, 64, 0.08);
        }}
        .fac-kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
        }}
        .fac-kpi-val {{
            font-size: clamp(21px, 2.1vw, 26px);
            font-weight: 700;
            color: #1B2340;
            line-height: 1.15;
        }}
        .fac-kpi-sub {{
            font-size: 12px;
            color: #64748B;
            margin-top: 6px;
        }}
        @media (max-width: 960px) {{
            div[class*="st-key-faculty_nav_rail"] {{
                padding: 12px !important;
            }}
            div[class*="st-key-fnav_"] button {{
                padding: 8px 10px 8px 34px !important;
                min-height: 36px !important;
                font-size: 12.5px !important;
            }}
        }}
        {"".join(icon_rules)}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_faculty_sidebar_nav(user: dict, active_section: str):
    """Render the clean 8-section Faculty Navigation Rail without altering Admin Portal chrome."""
    _inject_faculty_nav_css(active_section)
    full_name = html.escape(str(user.get("full_name") or user.get("name") or user.get("username") or "Faculty"))
    college_name = html.escape(str(user.get("college_name") or "Assigned College"))

    with st.container(border=True, key="faculty_nav_rail"):
        render_html(
            f"""
            <div style="padding-bottom:10px; border-bottom:1px solid #E2E8F0; margin-bottom:10px;">
                <div style="font-size:11px; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.06em;">
                    Faculty Workspace
                </div>
                <div style="font-size:16px; font-weight:700; color:#1B2340; margin-top:4px;">
                    {full_name}
                </div>
                <div style="display:inline-block; margin-top:6px; background:#EEF1FB; color:#1B2340; font-size:11.5px; font-weight:600; padding:3px 9px; border-radius:999px;">
                    {college_name}
                </div>
            </div>
            """
        )

        for sec in FACULTY_SECTIONS:
            slug = _SECTION_META[sec]["slug"]
            if st.button(sec, key=f"fnav_{slug}", use_container_width=True):
                st.session_state.active_tab = sec
                st.rerun()

        st.markdown("<hr style='margin: 12px 0 10px 0; border-color: #E2E8F0;'/>", unsafe_allow_html=True)
        if st.button("Sign out", key="fnav_signout", use_container_width=True):
            repo.record_logout_event(repo.auth_context_from_user_dict(user))
            st.session_state.user = None
            st.session_state.selected_role = None
            st.session_state.auth_mode = "login"
            st.session_state.pop("selected_class_ds_id", None)
            clear_auth_query_params()
            st.rerun()


def _kpi_card_html(label: str, value, subtext: str, accent: str = "#1B2340") -> str:
    return (
        f'<div class="fac-kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="fac-kpi-label">{html.escape(str(label))}</div>'
        f'<div class="fac-kpi-val" style="color:{accent};">{html.escape(str(value))}</div>'
        f'<div class="fac-kpi-sub">{html.escape(str(subtext))}</div>'
        f'</div>'
    )


def render_faculty_dashboard(user: dict, auth_ctx, college_id: int | None, thresholds: dict):
    """Phase 2 Real-Time Faculty Dashboard strictly scoped by authenticated college & assignments."""
    college_label = user.get("college_name") or "Assigned College"
    render_html(
        f"""
        <div class="page-title">Faculty Dashboard</div>
        <div class="page-subtitle">Real-time overview of your assigned classes, academic records, predictions, and mentoring tasks at {html.escape(str(college_label))}.</div>
        """
    )

    # Quick Actions Bar
    with st.container(border=True):
        st.markdown('<div class="card-heading" style="margin-bottom:10px;">Quick Actions</div>', unsafe_allow_html=True)
        qa_cols = st.columns(4)
        with qa_cols[0]:
            if st.button("Upload Dataset", key="qa_upload_dataset", type="primary", use_container_width=True):
                st.session_state.active_tab = "Data Management"
                st.rerun()
        with qa_cols[1]:
            if st.button("View My Classes", key="qa_view_classes", use_container_width=True):
                st.session_state.active_tab = "My Classes"
                st.rerun()
        with qa_cols[2]:
            if st.button("Generate Predictions", key="qa_gen_preds", use_container_width=True):
                st.session_state.active_tab = "Performance Prediction"
                st.rerun()
        with qa_cols[3]:
            if st.button("View Reports", key="qa_view_reports", use_container_width=True):
                st.session_state.active_tab = "Reports & History"
                st.rerun()

    # Read current filter selections and validate against authorized options
    sess_val = st.session_state.get("fac_dash_session", "All Sessions")
    course_val = st.session_state.get("fac_dash_course", "All Courses")
    class_val = st.session_state.get("fac_dash_class", "All Classes")

    dash = repo.get_faculty_dashboard_data(
        auth_ctx,
        session_filter=sess_val,
        course_filter=course_val,
        class_filter=class_val,
    )
    opts = dash["filter_options"]

    if sess_val not in opts["sessions"]:
        sess_val = "All Sessions"
        st.session_state["fac_dash_session"] = sess_val
        dash = repo.get_faculty_dashboard_data(auth_ctx, sess_val, "All Courses", "All Classes")
        opts = dash["filter_options"]
    if course_val not in opts["courses"]:
        course_val = "All Courses"
        st.session_state["fac_dash_course"] = course_val
        dash = repo.get_faculty_dashboard_data(auth_ctx, sess_val, course_val, "All Classes")
        opts = dash["filter_options"]
    if class_val not in opts["classes"]:
        class_val = "All Classes"
        st.session_state["fac_dash_class"] = class_val
        dash = repo.get_faculty_dashboard_data(auth_ctx, sess_val, course_val, class_val)
        opts = dash["filter_options"]

    # Scope Filters
    fcol1, fcol2, fcol3, fcol4 = st.columns([1.2, 1.3, 1.3, 0.8])
    with fcol1:
        sel_sess = st.selectbox("Academic Session", opts["sessions"], key="fac_dash_session")
    with fcol2:
        sel_course = st.selectbox("Course", opts["courses"], key="fac_dash_course")
    with fcol3:
        sel_class = st.selectbox("Class", opts["classes"], key="fac_dash_class")
    with fcol4:
        st.markdown("<div class='desktop-label-spacer'></div>", unsafe_allow_html=True)
        if st.button("Reset Filters", key="fac_dash_reset", use_container_width=True):
            st.session_state["fac_dash_session"] = "All Sessions"
            st.session_state["fac_dash_course"] = "All Courses"
            st.session_state["fac_dash_class"] = "All Classes"
            st.rerun()

    if (sel_sess, sel_course, sel_class) != (sess_val, course_val, class_val):
        dash = repo.get_faculty_dashboard_data(
            auth_ctx,
            session_filter=sel_sess,
            course_filter=sel_course,
            class_filter=sel_class,
        )

    metrics = dash["metrics"]
    pred_sum = dash["latest_prediction_summary"]
    assign_df = dash["assignments_df"]

    if assign_df.empty:
        st.info(
            "No classes or subjects are assigned to your faculty account yet (or none match the selected filter). "
            "Contact your College Admin to assign courses, classes, and subjects."
        )

    # Row 1: Academic Assignment & Upload Metrics
    r1 = st.columns(4)
    with r1[0]:
        render_html(_kpi_card_html("Assigned Classes", metrics["assigned_classes"], "Authorized class groups", "#1B2340"))
    with r1[1]:
        render_html(_kpi_card_html("Assigned Students", metrics["assigned_students"], "Active enrolled students", "#1B2340"))
    with r1[2]:
        render_html(_kpi_card_html("Assigned Subjects", metrics["assigned_subjects"], "Subjects taught by you", "#1B2340"))
    with r1[3]:
        render_html(_kpi_card_html("Recent Uploads", metrics["recent_uploads_count"], "Processed datasets in scope", "#2563EB"))

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Row 2: Performance Categories & Action Queue
    r2 = st.columns(4)
    with r2[0]:
        render_html(_kpi_card_html("Good Standing", metrics["good_count"], f"Overall >= {thresholds.get('good_score', 75):.0f}%", "#0D9488"))
    with r2[1]:
        render_html(_kpi_card_html("Average", metrics["avg_count"], f"Score {thresholds.get('risk_score', 50):.0f}% - {thresholds.get('good_score', 75):.0f}%", "#B45309"))
    with r2[2]:
        render_html(
            _kpi_card_html(
                "At Risk / Needs Review",
                f"{metrics['risk_count']} / {metrics['students_requiring_review']}",
                "At Risk predictions / review triggers",
                "#B91C1C",
            )
        )
    with r2[3]:
        render_html(_kpi_card_html("Pending Follow-Ups", metrics["pending_mentoring"], "Pending, Open, or In Progress plans", "#7C3AED"))

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Latest Prediction Summary + Recent Dataset Uploads
    mid_left, mid_right = st.columns([1.05, 1.25], gap="medium")

    with mid_left:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Latest Prediction Summary</div>', unsafe_allow_html=True)
            total_eval = pred_sum["total_evaluated"]
            if total_eval > 0:
                render_html(
                    f"""
                    <div style="font-size:13px; color:#475569; margin-bottom:10px;">
                        <strong>Source:</strong> {html.escape(str(pred_sum['source_label']))}<br/>
                        <strong>Model Version:</strong> {html.escape(str(pred_sum['model_name']))} ({html.escape(str(pred_sum['model_version']))})<br/>
                        <strong>Saved Individual/Batch Predictions:</strong> {int(pred_sum['saved_predictions_count'])}<br/>
                        <strong>Latest Activity Timestamp:</strong> {html.escape(str(pred_sum['latest_timestamp'] or 'N/A'))}
                    </div>
                    """
                )
                cat_df = pd.DataFrame(
                    [
                        {"Category": "Good", "Students": metrics["good_count"]},
                        {"Category": "Average", "Students": metrics["avg_count"]},
                        {"Category": "At Risk", "Students": metrics["risk_count"]},
                    ]
                )
                fig = px.bar(
                    cat_df,
                    x="Category",
                    y="Students",
                    color="Category",
                    text="Students",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                )
                fig.update_layout(
                    height=240,
                    margin=dict(l=10, r=10, t=10, b=10),
                    showlegend=False,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    yaxis_title="Students",
                    xaxis_title="",
                )
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Predictions are decision-support estimates and not final examination results.")
            else:
                st.info("No evaluated student records or saved predictions yet for the current filter. Upload academic records in Data Management to view category distributions.")

    with mid_right:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Recent Dataset Uploads</div>', unsafe_allow_html=True)
            uploads_df = dash["recent_uploads_df"]
            if uploads_df.empty:
                st.info("No processed dataset uploads found for your assigned classes/subjects yet.")
            else:
                disp_up = uploads_df[
                    ["dataset_name", "class_name", "subject", "row_count", "good_count", "avg_count", "risk_count", "uploaded_at"]
                ].rename(
                    columns={
                        "dataset_name": "Dataset",
                        "class_name": "Class",
                        "subject": "Subject",
                        "row_count": "Rows",
                        "good_count": "Good",
                        "avg_count": "Avg",
                        "risk_count": "At Risk",
                        "uploaded_at": "Uploaded At",
                    }
                )
                st.dataframe(disp_up, use_container_width=True, hide_index=True, height=295)

    # Action Queues: Students Requiring Review & Pending Mentoring Follow-ups
    q_left, q_right = st.columns([1.15, 1.0], gap="medium")

    with q_left:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Students Requiring Faculty Review</div>', unsafe_allow_html=True)
            rev_df = dash["students_review_df"]
            if rev_df.empty:
                st.success("No students currently trigger review thresholds in your selected scope.")
            else:
                disp_rev = rev_df[
                    ["student_id", "class_name", "subject", "attendance", "overall_score", "effective_category", "review_trigger"]
                ].rename(
                    columns={
                        "student_id": "Student ID",
                        "class_name": "Class",
                        "subject": "Subject",
                        "attendance": "Attendance %",
                        "overall_score": "Overall %",
                        "effective_category": "Status",
                        "review_trigger": "Trigger Reason",
                    }
                )
                st.dataframe(disp_rev, use_container_width=True, hide_index=True, height=250)

    with q_right:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Pending Mentoring Follow-Ups</div>', unsafe_allow_html=True)
            pend_df = dash["pending_mentoring_df"]
            if pend_df.empty:
                st.info("No Open or In Progress mentoring follow-ups in your current scope.")
            else:
                disp_pend = pend_df[
                    ["student_id", "subject", "status", "baseline_overall", "latest_overall", "action_plan", "updated_at"]
                ].rename(
                    columns={
                        "student_id": "Student ID",
                        "subject": "Subject",
                        "status": "Status",
                        "baseline_overall": "Baseline %",
                        "latest_overall": "Latest %",
                        "action_plan": "Action Plan",
                        "updated_at": "Updated",
                    }
                )
                st.dataframe(disp_pend, use_container_width=True, hide_index=True, height=215)
                if st.button("Open Mentoring & Interventions", key="dash_open_mentoring", use_container_width=True):
                    st.session_state.active_tab = "Mentoring & Interventions"
                    st.rerun()

    # Recent Activity Feed
    with st.container(border=True):
        st.markdown('<div class="card-heading">Recent Activities</div>', unsafe_allow_html=True)
        act_df = dash["recent_activities_df"]
        if act_df.empty:
            st.info("No recent activity logs recorded for your faculty account yet.")
        else:
            disp_act = act_df[["timestamp", "action", "details"]].rename(
                columns={"timestamp": "Timestamp", "action": "Activity", "details": "Details"}
            )
            st.dataframe(disp_act, use_container_width=True, hide_index=True, height=220)


def render_faculty_analytics_overview(user: dict, auth_ctx, thresholds: dict):
    """Section 5: Interactive Academic Analytics (assigned classes & subjects only)."""
    render_html(
        """
        <div class="page-title">Academic Analytics</div>
        <div class="page-subtitle">Interactive cohort analytics across your assigned classes, subjects, attendance, and assessment performance.</div>
        """
    )

    dash = repo.get_faculty_dashboard_data(auth_ctx)
    opts = dash["filter_options"]
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_sess = st.selectbox("Session", opts["sessions"], key="ana_sess")
    with f2:
        sel_course = st.selectbox("Course", opts["courses"], key="ana_course")
    with f3:
        sel_class = st.selectbox("Class", opts["classes"], key="ana_class")

    filtered = repo.get_faculty_dashboard_data(
        auth_ctx,
        session_filter=sel_sess if sel_sess in opts["sessions"] else "All Sessions",
        course_filter=sel_course if sel_course in opts["courses"] else "All Courses",
        class_filter=sel_class if sel_class in opts["classes"] else "All Classes",
    )
    rec_df = filtered["records_df"]
    with f4:
        subj_opts = ["All Subjects"] + (sorted(rec_df["subject"].dropna().unique().tolist()) if not rec_df.empty else [])
        sel_subj = st.selectbox("Subject", subj_opts, key="ana_subj")

    if rec_df.empty:
        st.info("No academic records uploaded yet for your assigned classes. Upload class data in Data Management to explore analytics.")
        return

    if sel_subj != "All Subjects":
        rec_df = rec_df[rec_df["subject"] == sel_subj]

    if rec_df.empty:
        st.info("No records match the selected filters.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(_kpi_card_html("Evaluated Records", len(rec_df), "Student-subject pairs", "#1B2340"))
    with k2:
        render_html(_kpi_card_html("Mean Attendance", f"{rec_df['attendance'].mean():.1f}%", "Across selected cohort", "#2563EB"))
    with k3:
        render_html(_kpi_card_html("Mean Overall Score", f"{rec_df['overall_score'].mean():.1f}%", "Weighted internal/assignment/practical", "#0D9488"))
    with k4:
        risk_n = int((rec_df["category"] == "At Risk").sum())
        render_html(_kpi_card_html("At Risk Records", risk_n, f"Attendance risk < {thresholds.get('attendance_risk', 65):.0f}%", "#B91C1C"))

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Performance Category Distribution</div>', unsafe_allow_html=True)
            counts = rec_df["category"].value_counts().reindex(["Good", "Average", "At Risk"], fill_value=0).reset_index()
            counts.columns = ["Category", "Count"]
            fig_pie = px.pie(
                counts,
                names="Category",
                values="Count",
                hole=0.45,
                color="Category",
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
            )
            fig_pie.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Subject-wise Average Marks Comparison</div>', unsafe_allow_html=True)
            subj_avg = (
                rec_df.groupby("subject", as_index=False)[["overall_score", "attendance"]]
                .mean()
                .round(1)
            )
            fig_subj = px.bar(
                subj_avg,
                x="subject",
                y="overall_score",
                text="overall_score",
                color="subject",
            )
            fig_subj.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
                xaxis_title="",
                yaxis_title="Average Overall Score (%)",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
            )
            fig_subj.update_traces(textposition="outside")
            st.plotly_chart(fig_subj, use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="card-heading">Attendance vs. Overall Score by Subject</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(
            rec_df,
            x="attendance",
            y="overall_score",
            color="category",
            symbol="subject",
            hover_data=["student_id", "class_name", "internal_marks", "assignment", "practical"],
            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
        )
        fig_sc.update_layout(
            height=340,
            margin=dict(l=15, r=15, t=15, b=15),
            xaxis_title="Attendance (%)",
            yaxis_title="Overall Score (%)",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
        )
        st.plotly_chart(fig_sc, use_container_width=True)


def render_faculty_profile_overview(user: dict, auth_ctx):
    """Section 8: Read-only Faculty Profile, College & Department Scope, and Assigned Classes/Subjects."""
    render_html(
        """
        <div class="page-title">My Profile & Settings</div>
        <div class="page-subtitle">View your faculty account details, college affiliation, and authorized class/subject assignments.</div>
        """
    )

    profile = repo.get_faculty_profile_info(auth_ctx)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Faculty Account Details</div>', unsafe_allow_html=True)
            pill = status_pill_html(profile["status"])
            render_html(
                f"""
                <div style="font-size:14px; line-height:1.9; color:#334155;">
                    <strong>Full Name:</strong> {html.escape(str(profile['name']))}<br/>
                    <strong>Username:</strong> <code>{html.escape(str(profile['username']))}</code><br/>
                    <strong>Email:</strong> {html.escape(str(profile['email'] or 'Not specified'))}<br/>
                    <strong>Role:</strong> {html.escape(str(profile['role']))}<br/>
                    <strong>Account Status:</strong> {pill}
                </div>
                """
            )
            st.caption("Role and college assignments are managed exclusively by your College Admin and cannot be modified here.")

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="card-heading">College & Department Scope</div>', unsafe_allow_html=True)
            depts = ", ".join(profile["departments"]) if profile["departments"] else "No department assignments yet"
            courses = ", ".join(profile["courses"]) if profile["courses"] else "No course assignments yet"
            addr = profile["college_address"] or "Address not set"
            c_email = profile["college_email"] or "Not specified"
            render_html(
                f"""
                <div style="font-size:14px; line-height:1.9; color:#334155;">
                    <strong>College:</strong> {html.escape(str(profile['college_name']))} (<code>{html.escape(str(profile['college_code']))}</code>)<br/>
                    <strong>College Email:</strong> {html.escape(str(c_email))}<br/>
                    <strong>Location / Address:</strong> {html.escape(str(addr))}<br/>
                    <strong>Departments:</strong> {html.escape(depts)}<br/>
                    <strong>Courses:</strong> {html.escape(courses)}<br/>
                    <strong>Assigned Scope:</strong> {profile['assigned_classes_count']} Classes, {profile['assigned_subjects_count']} Subjects, {profile['assigned_students_count']} Students
                </div>
                """
            )

    with st.container(border=True):
        st.markdown('<div class="card-heading">Assigned Classes & Subjects</div>', unsafe_allow_html=True)
        assign_df = profile["assignments_df"]
        if assign_df.empty:
            st.info("No classes or subjects have been assigned to your account yet.")
        else:
            disp = assign_df[
                ["session_name", "department_name", "course_name", "class_name", "semester", "section", "subject_code", "subject_name"]
            ].rename(
                columns={
                    "session_name": "Session",
                    "department_name": "Department",
                    "course_name": "Course",
                    "class_name": "Class",
                    "semester": "Semester",
                    "section": "Section",
                    "subject_code": "Subject Code",
                    "subject_name": "Subject",
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)

            csv_bytes = disp.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Assigned Scope (CSV)",
                data=csv_bytes,
                file_name=f"faculty_assignments_{profile['username']}.csv",
                mime="text/csv",
                key="dl_profile_assignments_csv",
            )


def render_reports_export_banner(auth_ctx, user: dict):
    """Lightweight CSV/Excel report export bar appended to Reports & History in Phase 2."""
    dash = repo.get_faculty_dashboard_data(auth_ctx)
    rec_df = dash["records_df"]
    if rec_df.empty:
        return
    with st.container(border=True):
        st.markdown('<div class="card-heading">Export Authorized Class Academic Summary</div>', unsafe_allow_html=True)
        export_df = rec_df[
            ["session_name", "course_name", "class_name", "semester", "subject", "student_id", "attendance", "internal_marks", "assignment", "practical", "overall_score", "category"]
        ].rename(
            columns={
                "session_name": "Session",
                "course_name": "Course",
                "class_name": "Class",
                "semester": "Semester",
                "subject": "Subject",
                "student_id": "Student ID",
                "attendance": "Attendance %",
                "internal_marks": "Internal %",
                "assignment": "Assignment %",
                "practical": "Practical %",
                "overall_score": "Overall %",
                "category": "Category",
            }
        )
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Export Authorized Records (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"faculty_academic_report_{user.get('username', 'faculty')}.csv",
                mime="text/csv",
                key="fac_rep_csv_btn",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Export Authorized Records (Excel)",
                data=dataframe_to_excel_bytes(export_df, sheet_name="Faculty Report"),
                file_name=f"faculty_academic_report_{user.get('username', 'faculty')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="fac_rep_xlsx_btn",
                use_container_width=True,
            )
