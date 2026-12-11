import html
import pandas as pd
import plotly.express as px
import streamlit as st
from backend import repositories as repo
from ui.shared import render_html


def _kpi_card_html(label: str, value, subtext: str = "", accent: str = "#1B2340") -> str:
    return (
        f'<div class="fac-kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="fac-kpi-label">{html.escape(str(label))}</div>'
        f'<div class="fac-kpi-val" style="color:{accent};">{html.escape(str(value))}</div>'
        f'<div class="fac-kpi-sub">{html.escape(str(subtext))}</div>'
        f'</div>'
    )


def render_faculty_academic_analytics(user: dict, auth_ctx, thresholds: dict):
    """Phase 6: Interactive Faculty Academic Analytics (8 Plotly visualizations & 5 cascading filters)."""
    college_lbl = user.get("college_name") or "Assigned College"
    render_html(
        f"""
        <div class="page-title">Academic Analytics</div>
        <div class="page-subtitle">Interactive cohort, marks, attendance, subject, and progress trends strictly across your assigned classes at {html.escape(str(college_lbl))}.</div>
        """
    )

    # Read and validate 5 cascading filter values against authorized assignments
    f_sess = st.session_state.get("ana_f_session", "All Sessions")
    f_crs = st.session_state.get("ana_f_course", "All Courses")
    f_sem = st.session_state.get("ana_f_sem", "All Semesters")
    f_cls = st.session_state.get("ana_f_class", "All Classes")
    f_sub = st.session_state.get("ana_f_subj", "All Subjects")

    data = repo.get_faculty_academic_analytics_data(auth_ctx, f_sess, f_crs, f_sem, f_cls, f_sub)
    opts = data["filter_options"]

    reset_needed = False
    if f_sess not in opts["sessions"]:
        f_sess = "All Sessions"
        st.session_state["ana_f_session"] = f_sess
        reset_needed = True
    if f_crs not in opts["courses"]:
        f_crs = "All Courses"
        st.session_state["ana_f_course"] = f_crs
        reset_needed = True
    if f_sem not in opts["semesters"]:
        f_sem = "All Semesters"
        st.session_state["ana_f_sem"] = f_sem
        reset_needed = True
    if f_cls not in opts["classes"]:
        f_cls = "All Classes"
        st.session_state["ana_f_class"] = f_cls
        reset_needed = True
    if f_sub not in opts["subjects"]:
        f_sub = "All Subjects"
        st.session_state["ana_f_subj"] = f_sub
        reset_needed = True
    if reset_needed:
        data = repo.get_faculty_academic_analytics_data(auth_ctx, f_sess, f_crs, f_sem, f_cls, f_sub)
        opts = data["filter_options"]

    with st.container(border=True):
        c1, c2, c3, c4, c5, c6 = st.columns([1.15, 1.25, 1.0, 1.1, 1.3, 0.75])
        sel_sess = c1.selectbox("Academic Session", opts["sessions"], key="ana_f_session")
        sel_crs = c2.selectbox("Course", opts["courses"], key="ana_f_course")
        sel_sem = c3.selectbox("Semester", opts["semesters"], key="ana_f_sem")
        sel_cls = c4.selectbox("Class", opts["classes"], key="ana_f_class")
        sel_sub = c5.selectbox("Subject", opts["subjects"], key="ana_f_subj")
        with c6:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("Reset", key="ana_f_reset", use_container_width=True):
                st.session_state["ana_f_session"] = "All Sessions"
                st.session_state["ana_f_course"] = "All Courses"
                st.session_state["ana_f_sem"] = "All Semesters"
                st.session_state["ana_f_class"] = "All Classes"
                st.session_state["ana_f_subj"] = "All Subjects"
                st.rerun()

    if (sel_sess, sel_crs, sel_sem, sel_cls, sel_sub) != (f_sess, f_crs, f_sem, f_cls, f_sub):
        data = repo.get_faculty_academic_analytics_data(auth_ctx, sel_sess, sel_crs, sel_sem, sel_cls, sel_sub)

    assign_df = data["assignments_df"]
    latest_df = data["latest_records_df"]
    hist_df = data["history_records_df"]
    s = data["summary"]

    if assign_df.empty:
        st.warning("No classes or subjects are assigned to your faculty account yet (or none match the selected filters).")
        return

    if latest_df.empty:
        st.info(
            "No uploaded academic records exist yet for the selected assigned scope. "
            "Upload pre-exam records in Data Management to explore analytics."
        )
        if st.button("Open Data Management", key="ana_empty_dm", type="primary"):
            st.session_state.active_tab = "Data Management"
            st.rerun()
        return

    # KPI Summary Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(_kpi_card_html("Evaluated Records", s["total_records"], f"{s['unique_students']} unique student IDs", "#1B2340"))
    with k2:
        render_html(_kpi_card_html("Mean Attendance", f"{s['mean_attendance']}%", f"{s['classes_count']} class(es)", "#2563EB"))
    with k3:
        render_html(_kpi_card_html("Mean Overall", f"{s['mean_overall']}%", f"{s['subjects_count']} subject(s)", "#0D9488"))
    with k4:
        render_html(_kpi_card_html("Mean Internals", f"{s['mean_internals']} / 70", f"Avg Assignment: {s['mean_assignment']} / 10", "#1B2340"))
    with k5:
        risk_pct = round(s["risk_count"] / s["total_records"] * 100.0, 1) if s["total_records"] else 0.0
        render_html(_kpi_card_html("At Risk Cohort", s["risk_count"], f"{risk_pct}% of selected records", "#B91C1C"))

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    tab_cohort, tab_subjects, tab_trends = st.tabs([
        "Cohort & Attendance Distributions",
        "Internals, Assignments & Subject Averages",
        "Semester & Academic Progress Trends",
    ])

    # ---------------------------------------------------------
    # TAB 1: Category Distribution, Class-wise Performance, Attendance Distribution
    # ---------------------------------------------------------
    with tab_cohort:
        r1_l, r1_r = st.columns([0.95, 1.35], gap="medium")
        with r1_l:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Good / Average / At Risk Distribution</div>', unsafe_allow_html=True)
                cat_df = pd.DataFrame([
                    {"Category": "Good", "Students": s["good_count"]},
                    {"Category": "Average", "Students": s["avg_count"]},
                    {"Category": "At Risk", "Students": s["risk_count"]},
                ])
                fig_cat = px.pie(
                    cat_df,
                    names="Category",
                    values="Students",
                    hole=0.48,
                    color="Category",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=300,
                )
                fig_cat.update_traces(textposition="inside", textinfo="value+percent")
                fig_cat.update_layout(margin=dict(l=8, r=8, t=10, b=10), legend_title="")
                st.plotly_chart(fig_cat, use_container_width=True, key="ana_cat_donut")

        with r1_r:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Class-wise Performance Distribution</div>', unsafe_allow_html=True)
                cls_grp = (
                    latest_df.groupby(["class_name", "effective_category"], as_index=False)["student_id"]
                    .count()
                    .rename(columns={"class_name": "Class", "effective_category": "Category", "student_id": "Students"})
                )
                fig_cls = px.bar(
                    cls_grp,
                    x="Class",
                    y="Students",
                    color="Category",
                    barmode="group",
                    text="Students",
                    category_orders={"Category": ["Good", "Average", "At Risk"]},
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=300,
                )
                fig_cls.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="",
                    legend_title="",
                )
                fig_cls.update_traces(textposition="outside")
                st.plotly_chart(fig_cls, use_container_width=True, key="ana_cls_dist")

        with st.container(border=True):
            st.markdown('<div class="card-heading">Attendance Distribution Across Cohort</div>', unsafe_allow_html=True)
            fig_att = px.histogram(
                latest_df,
                x="attendance",
                color="effective_category",
                nbins=10,
                barmode="stack",
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                labels={"attendance": "Attendance (%)", "effective_category": "Category"},
                height=290,
            )
            fig_att.add_vline(
                x=thresholds.get("risk_att", 60.0),
                line_dash="dash",
                line_color="#B91C1C",
                annotation_text=f"Risk Threshold ({thresholds.get('risk_att', 60.0):.0f}%)",
                annotation_position="top left",
            )
            fig_att.update_layout(
                margin=dict(l=10, r=10, t=15, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                yaxis_title="Student Count",
                legend_title="",
            )
            st.plotly_chart(fig_att, use_container_width=True, key="ana_att_hist")

    # ---------------------------------------------------------
    # TAB 2: Internal Marks Comparison, Assignment Performance, Subject-wise Averages
    # ---------------------------------------------------------
    with tab_subjects:
        r2_l, r2_r = st.columns(2, gap="medium")
        with r2_l:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Internal Marks Comparison (T1, T2 &amp; Total %)</div>', unsafe_allow_html=True)
                int_agg = latest_df.groupby("class_name", as_index=False)[["internal_1", "internal_2", "internal_marks"]].mean()
                int_rows = []
                for _, rr in int_agg.iterrows():
                    int_rows.extend([
                        {"Class": rr["class_name"], "Component": "Internal 1 (%)", "Average %": round(float(rr["internal_1"]) / 28.0 * 100, 1)},
                        {"Class": rr["class_name"], "Component": "Internal 2 (%)", "Average %": round(float(rr["internal_2"]) / 42.0 * 100, 1)},
                        {"Class": rr["class_name"], "Component": "Combined Internals (%)", "Average %": round(float(rr["internal_marks"]) / 70.0 * 100, 1)},
                    ])
                fig_int = px.bar(
                    pd.DataFrame(int_rows),
                    x="Class",
                    y="Average %",
                    color="Component",
                    barmode="group",
                    text="Average %",
                    color_discrete_sequence=["#64748B", "#2563EB", "#1B2340"],
                    height=300,
                )
                fig_int.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_range=[0, 112],
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="",
                    legend_title="",
                )
                fig_int.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
                st.plotly_chart(fig_int, use_container_width=True, key="ana_int_comp")

        with r2_r:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Assignment Performance by Subject</div>', unsafe_allow_html=True)
                fig_asgn = px.box(
                    latest_df,
                    x="subject",
                    y="assignment",
                    color="subject",
                    points="all",
                    hover_data=["student_id", "class_name"],
                    labels={"subject": "", "assignment": "Assignment Score (out of 10)"},
                    height=300,
                )
                fig_asgn.update_layout(
                    showlegend=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_range=[0, 11],
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                )
                st.plotly_chart(fig_asgn, use_container_width=True, key="ana_asgn_box")

        with st.container(border=True):
            st.markdown('<div class="card-heading">Subject-wise Average Marks &amp; Attendance Comparison</div>', unsafe_allow_html=True)
            subj_agg = (
                latest_df.groupby("subject", as_index=False)[["overall_score", "internal_pct", "practical_pct", "attendance"]]
                .mean()
                .round(1)
            )
            subj_melt = subj_agg.melt(
                id_vars=["subject"],
                value_vars=["overall_score", "internal_pct", "practical_pct", "attendance"],
                var_name="Metric",
                value_name="Average (%)",
            )
            subj_melt["Metric"] = subj_melt["Metric"].map({
                "overall_score": "Overall Score %",
                "internal_pct": "Internals %",
                "practical_pct": "Practical %",
                "attendance": "Attendance %",
            })
            fig_subj = px.bar(
                subj_melt,
                x="subject",
                y="Average (%)",
                color="Metric",
                barmode="group",
                text="Average (%)",
                color_discrete_sequence=["#1B2340", "#2563EB", "#2DD4A0", "#F5B731"],
                height=320,
            )
            fig_subj.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis_range=[0, 115],
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                xaxis_title="",
                legend_title="",
            )
            fig_subj.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            st.plotly_chart(fig_subj, use_container_width=True, key="ana_subj_avg")

    # ---------------------------------------------------------
    # TAB 3: Semester-wise Trends & Academic Progress Trends
    # ---------------------------------------------------------
    with tab_trends:
        r3_l, r3_r = st.columns(2, gap="medium")
        with r3_l:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Semester-wise Performance Trends</div>', unsafe_allow_html=True)
                sem_agg = (
                    latest_df.groupby("semester", as_index=False)[["overall_score", "attendance", "internal_pct"]]
                    .mean()
                    .round(1)
                )
                sem_melt = sem_agg.melt(
                    id_vars=["semester"],
                    value_vars=["overall_score", "attendance", "internal_pct"],
                    var_name="Indicator",
                    value_name="Mean (%)",
                )
                sem_melt["Indicator"] = sem_melt["Indicator"].map({
                    "overall_score": "Mean Overall %",
                    "attendance": "Mean Attendance %",
                    "internal_pct": "Mean Internals %",
                })
                fig_sem = px.line(
                    sem_melt,
                    x="semester",
                    y="Mean (%)",
                    color="Indicator",
                    markers=True,
                    text="Mean (%)",
                    color_discrete_sequence=["#1B2340", "#2DD4A0", "#2563EB"],
                    height=300,
                )
                fig_sem.update_layout(
                    margin=dict(l=10, r=10, t=15, b=10),
                    yaxis_range=[0, 110],
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="Semester",
                    legend_title="",
                )
                fig_sem.update_traces(textposition="top center")
                st.plotly_chart(fig_sem, use_container_width=True, key="ana_sem_trend")

        with r3_r:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Academic Progress Trends Across Uploads</div>', unsafe_allow_html=True)
                prog_agg = (
                    hist_df.groupby(["upload_id", "uploaded_at", "class_name", "subject"], as_index=False)[["overall_score", "attendance"]]
                    .mean()
                    .round(1)
                    .sort_values("upload_id")
                )
                prog_agg["Batch"] = prog_agg["uploaded_at"].astype(str).str.slice(0, 16) + " · " + prog_agg["class_name"]
                prog_melt = prog_agg.melt(
                    id_vars=["upload_id", "Batch", "subject"],
                    value_vars=["overall_score", "attendance"],
                    var_name="Metric",
                    value_name="Average (%)",
                )
                prog_melt["Metric"] = prog_melt["Metric"].map({
                    "overall_score": "Cohort Overall %",
                    "attendance": "Cohort Attendance %",
                })
                fig_prog = px.line(
                    prog_melt,
                    x="Batch",
                    y="Average (%)",
                    color="Metric",
                    markers=True,
                    hover_data=["subject"],
                    color_discrete_sequence=["#1B2340", "#2DD4A0"],
                    height=300,
                )
                fig_prog.update_layout(
                    margin=dict(l=10, r=10, t=15, b=10),
                    yaxis_range=[0, 110],
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="Chronological Academic Upload",
                    legend_title="",
                )
                st.plotly_chart(fig_prog, use_container_width=True, key="ana_prog_trend")

        with st.container(border=True):
            st.markdown('<div class="card-heading">Student-Level Attendance vs. Overall Score Scatter</div>', unsafe_allow_html=True)
            fig_sc = px.scatter(
                latest_df,
                x="attendance",
                y="overall_score",
                color="effective_category",
                symbol="subject",
                hover_data=["student_id", "class_name", "semester", "internal_marks", "assignment", "practical"],
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                height=320,
            )
            fig_sc.add_vline(x=thresholds.get("risk_att", 60.0), line_dash="dash", line_color="#B91C1C")
            fig_sc.add_hline(y=thresholds.get("risk_score", 50.0), line_dash="dash", line_color="#B91C1C")
            fig_sc.update_layout(
                margin=dict(l=10, r=10, t=12, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                xaxis_title="Attendance (%)",
                yaxis_title="Overall Score (%)",
                legend_title="",
            )
            st.plotly_chart(fig_sc, use_container_width=True, key="ana_scatter_cohort")

    # Export filtered analytics table
    export_df = latest_df[
        ["session_name", "course_name", "semester", "class_name", "subject", "student_id", "attendance", "internal_1", "internal_2", "internal_marks", "assignment", "practical", "overall_score", "effective_category"]
    ].rename(
        columns={
            "session_name": "Session",
            "course_name": "Course",
            "semester": "Semester",
            "class_name": "Class",
            "subject": "Subject",
            "student_id": "Student ID",
            "attendance": "Attendance %",
            "internal_1": "Internal 1",
            "internal_2": "Internal 2",
            "internal_marks": "Internals Total",
            "assignment": "Assignment",
            "practical": "Practical",
            "overall_score": "Overall %",
            "effective_category": "Category",
        }
    )
    st.download_button(
        "Export Filtered Cohort Analytics (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"academic_analytics_{user.get('username', 'faculty')}.csv",
        mime="text/csv",
        key="ana_dl_csv",
    )

    render_html('<div class="footer-note">Analytics reflect only your authorized classes and subjects. Student IDs are anonymised.</div>')
