import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from backend import repositories as repo
from ui.shared import chip_html, dataframe_to_excel_bytes, render_html, status_pill_html


def _kpi_card_html(label: str, value, subtext: str = "", accent: str = "#1B2340") -> str:
    sub_html = f'<div style="font-size:12px; color:#64748B; margin-top:4px;">{html.escape(str(subtext))}</div>' if subtext else ""
    return (
        f'<div class="kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="kpi-title">{html.escape(str(label))}</div>'
        f'<div class="kpi-number" style="color:{accent};">{html.escape(str(value))}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _format_prev(val, backlogs) -> str:
    bk = int(backlogs or 0)
    if val is not None and pd.notna(val):
        return f"{float(val):.1f}% / {bk} bk"
    return f"N/A / {bk} bk"


def _render_class_cards(cards: list[dict], selected_pair: tuple[int, int] | None):
    if not cards:
        st.warning(
            "No classes or subjects have been assigned to your account yet (or none match the selected filter). "
            "Contact your College Admin to assign courses, classes, and subjects."
        )
        return

    for idx in range(0, len(cards), 2):
        row_cards = cards[idx : idx + 2]
        cols = st.columns(2, gap="medium")
        for c_i, card in enumerate(row_cards):
            cls_id = int(card["class_id"])
            sub_id = int(card["subject_id"])
            is_selected = selected_pair == (cls_id, sub_id)
            with cols[c_i]:
                with st.container(border=True):
                    border_badge = (
                        '<span style="background:#D1FAE5; color:#065F46; font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px;">Selected</span>'
                        if is_selected
                        else f'<span style="background:#EEF1FB; color:#475569; font-size:11px; font-weight:600; padding:2px 8px; border-radius:999px;">{html.escape(str(card["session_name"]))}</span>'
                    )
                    avg_att = f"{card['avg_attendance']}%" if card["avg_attendance"] is not None else "—"
                    avg_ovr = f"{card['avg_overall_score']}%" if card["avg_overall_score"] is not None else "—"
                    up_info = (
                        f"Latest upload: {card['latest_upload_name']} ({card['latest_upload_at']})"
                        if card["latest_upload_name"]
                        else "No class dataset uploaded yet"
                    )
                    render_html(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-size:12px; font-weight:600; color:#64748B;">{html.escape(str(card['course_name']))}</span>
                            {border_badge}
                        </div>
                        <div style="font-size:17px; font-weight:700; color:#1B2340; margin-bottom:4px;">
                            {html.escape(str(card['class_name']))}
                            <span style="font-size:13px; font-weight:500; color:#64748B;">&bull; {html.escape(str(card['semester']))} &bull; Sec {html.escape(str(card['section']))}</span>
                        </div>
                        <div style="font-size:13.5px; font-weight:600; color:#2563EB; margin-bottom:10px;">
                            {html.escape(str(card['subject_name']))} (<code>{html.escape(str(card['subject_code']))}</code>)
                        </div>
                        <div style="display:flex; gap:14px; flex-wrap:wrap; font-size:12.5px; color:#334155; padding:8px 10px; background:#F8FAFC; border-radius:8px; margin-bottom:8px;">
                            <span><strong>Students:</strong> {int(card['total_students'])}</span>
                            <span><strong>Avg Att:</strong> {avg_att}</span>
                            <span><strong>Avg Score:</strong> {avg_ovr}</span>
                            <span><strong>G/A/R:</strong> {int(card['good_count'])} / {int(card['avg_count'])} / {int(card['risk_count'])}</span>
                        </div>
                        <div style="font-size:11.5px; color:#64748B; margin-bottom:10px;">{html.escape(up_info)}</div>
                        """
                    )
                    btn_label = "Viewing Class Roster" if is_selected else "Open Class Roster & Profiles"
                    if st.button(
                        btn_label,
                        key=f"mc_pick_{cls_id}_{sub_id}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["selected_mc_pair"] = (cls_id, sub_id)
                        st.session_state["mc_subview"] = "Class Roster"
                        st.session_state.pop("selected_mc_student", None)
                        st.rerun()


def _render_class_roster_view(roster_data: dict, thresholds: dict):
    info = roster_data["class_info"]
    roster_df = roster_data["roster_df"]

    if roster_df.empty:
        st.info(
            "No students are enrolled or uploaded for this class and subject yet. "
            "Upload your class academic sheet under 'Data Management' to populate the roster."
        )
        if st.button("Go to Data Management", key="mc_empty_go_dm", type="primary"):
            st.session_state.active_tab = "Data Management"
            st.rerun()
        return

    with_rec = roster_df[roster_df["has_record"] == True]
    eff_cats = with_rec.apply(
        lambda r: r["latest_prediction"] if pd.notna(r["latest_prediction"]) and r["latest_prediction"] else r["category"],
        axis=1,
    ) if not with_rec.empty else pd.Series([], dtype=str)

    g_n = int((eff_cats == "Good").sum())
    a_n = int((eff_cats == "Average").sum())
    r_n = int((eff_cats == "At Risk").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(_kpi_card_html("Total Students", len(roster_df), f"{len(with_rec)} with academic records", "#1B2340"))
    with k2:
        render_html(_kpi_card_html("Good Standing", g_n, "Latest record/prediction", "#0D9488"))
    with k3:
        render_html(_kpi_card_html("Average", a_n, "Moderate progress", "#B45309"))
    with k4:
        render_html(_kpi_card_html("At Risk", r_n, "Needs faculty review", "#B91C1C"))

    if not with_rec.empty:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Class Performance Distribution</div>', unsafe_allow_html=True)
                dist_df = pd.DataFrame({"Category": ["Good", "Average", "At Risk"], "Students": [g_n, a_n, r_n]})
                fig_bar = px.bar(
                    dist_df,
                    x="Category",
                    y="Students",
                    color="Category",
                    text="Students",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=240,
                )
                fig_bar.update_layout(
                    showlegend=False,
                    margin=dict(l=8, r=8, t=10, b=8),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="",
                )
                fig_bar.update_traces(textposition="outside")
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False}, key=f"mc_bar_{info['class_id']}_{info['subject_id']}")

        with c2:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Attendance vs. Overall Academic Score</div>', unsafe_allow_html=True)
                fig_sc = px.scatter(
                    with_rec,
                    x="attendance",
                    y="overall_score",
                    color="category",
                    hover_data=["student_id", "internal_marks", "assignment", "practical"],
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=240,
                )
                fig_sc.add_vline(x=thresholds.get("risk_att", 60.0), line_dash="dash", line_color="#B91C1C")
                fig_sc.add_hline(y=thresholds.get("risk_score", 50.0), line_dash="dash", line_color="#B91C1C")
                fig_sc.update_layout(
                    margin=dict(l=8, r=8, t=10, b=8),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    xaxis_title="Attendance (%)",
                    yaxis_title="Overall Score (%)",
                    legend_title="",
                )
                st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False}, key=f"mc_sc_{info['class_id']}_{info['subject_id']}")

    with st.container(border=True):
        st.markdown('<div class="card-heading">Student Roster & Latest Academic Summary</div>', unsafe_allow_html=True)
        fc1, fc2 = st.columns([1.2, 1.8])
        with fc1:
            cat_filter = st.selectbox("Filter by Status", ["All", "At Risk", "Average", "Good", "No Data"], key="mc_roster_cat")
        with fc2:
            search_q = st.text_input("Search by Anonymised Student ID", placeholder="e.g. CS2401", key="mc_roster_search").strip().upper()

        view_df = roster_df.copy()
        view_df["display_status"] = view_df.apply(
            lambda r: r["latest_prediction"] if pd.notna(r["latest_prediction"]) and r["latest_prediction"] else r["category"],
            axis=1,
        )
        if cat_filter != "All":
            view_df = view_df[view_df["display_status"] == cat_filter]
        if search_q:
            view_df = view_df[view_df["student_id"].str.upper().str.contains(search_q, na=False)]

        if view_df.empty:
            st.info("No students match the current roster filters.")
        else:
            rows_html = ""
            for _, sr in view_df.iterrows():
                if sr["has_record"]:
                    att_s = f"{sr['attendance']:.1f}%"
                    int_s = f"{sr['internal_marks']:.1f} / 70"
                    asgn_s = f"{sr['assignment']:.1f} / 10"
                    prac_s = f"{sr['practical']:.1f} / 50"
                    ovr_s = f"{sr['overall_score']:.1f}%"
                    status_html = chip_html(sr["display_status"], small=True)
                    conf_val = float(sr.get("confidence") or 0.0)
                    conf_lbl = f"{conf_val:.0f}% conf" if conf_val > 0.0 else "N/A — uncalibrated"
                    pred_txt = (
                        f"{sr['latest_prediction']} ({conf_lbl})"
                        if sr["latest_prediction"]
                        else f"Record Only ({sr['category']})"
                    )
                    mod_s = sr["model_version"]
                else:
                    att_s = int_s = asgn_s = prac_s = ovr_s = "—"
                    status_html = '<span style="font-size:11.5px; color:#64748B; font-weight:600;">No Data</span>'
                    pred_txt = "No prediction"
                    mod_s = "—"

                rows_html += (
                    f"<tr>"
                    f"<td style='font-weight:700;'>{html.escape(str(sr['student_id']))}</td>"
                    f"<td>{att_s}</td>"
                    f"<td>{int_s}</td>"
                    f"<td>{asgn_s}</td>"
                    f"<td>{prac_s}</td>"
                    f"<td>{ovr_s}</td>"
                    f"<td>{status_html}</td>"
                    f"<td style='font-size:12.5px;'>{html.escape(str(pred_txt))}</td>"
                    f"<td style='font-size:12px; color:#64748B;'>{html.escape(str(mod_s))}</td>"
                    f"</tr>"
                )

            render_html(
                f"""
                <div style="overflow-x:auto;">
                <table class="custom-table">
                    <thead>
                        <tr>
                            <th>Student ID (Anon)</th>
                            <th>Attendance</th>
                            <th>Internals</th>
                            <th>Assignment</th>
                            <th>Practical</th>
                            <th>Summary Score</th>
                            <th>Status</th>
                            <th>Latest Prediction</th>
                            <th>Model Version</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
                </div>
                """
            )

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            p1, p2 = st.columns([2.2, 1.0])
            stu_ids = view_df["student_id"].tolist()
            with p1:
                picked_sid = st.selectbox("Inspect Student Profile", stu_ids, key="mc_roster_pick_stu")
            with p2:
                st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
                if st.button("View Student Profile", key="mc_go_profile_btn", type="primary", use_container_width=True):
                    st.session_state["selected_mc_student"] = picked_sid
                    st.session_state["mc_subview"] = "Student Profile"
                    st.rerun()

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            safe_slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in f"{info['class_name']}_{info['subject_name']}")
            dl1, dl2, _ = st.columns([1.2, 1.2, 2.0])
            export_cols = [
                "student_id", "attendance", "internal_1", "internal_2", "internal_marks",
                "assignment", "practical", "previous_performance", "previous_backlogs",
                "overall_score", "category", "latest_prediction", "predicted_final_marks",
                "confidence", "model_version", "prediction_timestamp", "main_reason", "recovery_plan",
            ]
            exp_df = view_df[[c for c in export_cols if c in view_df.columns]]
            with dl1:
                st.download_button(
                    "Export Roster (CSV)",
                    data=exp_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{safe_slug}_roster.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="mc_dl_csv",
                )
            with dl2:
                st.download_button(
                    "Export Roster (Excel)",
                    data=dataframe_to_excel_bytes(exp_df, "Class_Roster"),
                    file_name=f"{safe_slug}_roster.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    key="mc_dl_xlsx",
                )


def _render_student_profile_view(auth_ctx, class_id: int, subject_id: int, roster_df: pd.DataFrame):
    if roster_df.empty:
        st.info("No students exist in this class yet.")
        return

    all_sids = roster_df["student_id"].tolist()
    saved_sid = st.session_state.get("selected_mc_student")
    default_idx = all_sids.index(saved_sid) if saved_sid in all_sids else 0

    top_c1, top_c2 = st.columns([2.5, 1.0])
    with top_c1:
        chosen_sid = st.selectbox("Select Student (Anonymised ID)", all_sids, index=default_idx, key="mc_profile_student_sel")
        st.session_state["selected_mc_student"] = chosen_sid
    with top_c2:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        if st.button("Back to Class Roster", key="mc_back_to_roster", use_container_width=True):
            st.session_state["mc_subview"] = "Class Roster"
            st.rerun()

    profile = repo.get_student_profile_detail(auth_ctx, class_id, subject_id, chosen_sid)
    ci = profile["class_info"]
    ov = profile["overview"]
    lp = profile["latest_prediction"]

    # Header card
    with st.container(border=True):
        st_pill = status_pill_html(profile["status"])
        cat_badge = chip_html(lp["predicted_category"] if lp else (ov["category"] if ov else "Average"), small=True)
        render_html(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:11.5px; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.06em;">
                        Individual Student Academic Profile (Anonymised)
                    </div>
                    <div style="font-size:22px; font-weight:700; color:#1B2340; margin-top:4px;">
                        {html.escape(str(profile['student_id']))}
                        <span style="margin-left:8px;">{st_pill}</span>
                    </div>
                    <div style="font-size:13.5px; color:#475569; margin-top:6px;">
                        <strong>{html.escape(str(ci['course_name']))}</strong> &bull;
                        {html.escape(str(ci['class_name']))} ({html.escape(str(ci['semester']))}, Sec {html.escape(str(ci['section']))}) &bull;
                        {html.escape(str(ci['session_name']))} &bull;
                        <strong>{html.escape(str(ci['subject_name']))}</strong> (<code>{html.escape(str(ci['subject_code']))}</code>)
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:11.5px; color:#64748B; margin-bottom:4px;">Current Standing</div>
                    {cat_badge}
                </div>
            </div>
            """
        )

    if ov is None:
        st.info("No academic records uploaded yet for this student in this subject.")
        return

    # Academic Performance Overview KPIs
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_html(_kpi_card_html("Attendance", f"{ov['attendance']:.1f}%", "Session attendance", "#2563EB"))
    with m2:
        render_html(_kpi_card_html("Internal Marks", f"{ov['internal_marks']:.1f} / 70", f"T1: {ov['internal_1']:.0f} | T2: {ov['internal_2']:.0f}", "#1B2340"))
    with m3:
        render_html(_kpi_card_html("Assignment", f"{ov['assignment']:.1f} / 10", "Continuous assessment", "#1B2340"))
    with m4:
        render_html(_kpi_card_html("Practical", f"{ov['practical']:.1f} / 50", "Lab / practical marks", "#1B2340"))
    with m5:
        render_html(_kpi_card_html("Overall Score", f"{ov['overall_score']:.1f}%", f"Prev: {_format_prev(ov['previous_performance'], ov['previous_backlogs'])}", "#0D9488"))

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Academic Overview + Latest Prediction & Model Version
    ov_col, pred_col = st.columns(2, gap="medium")
    with ov_col:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Academic Performance Overview</div>', unsafe_allow_html=True)
            render_html(
                f"""
                <div style="font-size:13.5px; line-height:1.8; color:#334155;">
                    <strong>Latest Dataset:</strong> {html.escape(str(ov['dataset_name']))}<br/>
                    <strong>Previous Academic Performance:</strong> {html.escape(_format_prev(ov['previous_performance'], ov['previous_backlogs']))}<br/>
                    <strong>Key Diagnostic Driver:</strong> {html.escape(str(ov['main_reason'] or 'On track across core metrics'))}<br/>
                    <strong>Suggested Academic Support:</strong> {html.escape(str(ov['recovery_plan'] or 'Maintain current study plan'))}<br/>
                    <strong>Last Updated:</strong> {html.escape(str(ov['updated_at']))}
                </div>
                """
            )

    with pred_col:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Latest Prediction & Model Version</div>', unsafe_allow_html=True)
            if lp:
                mod_name = lp.get("model_name") or "Trained Classifier"
                mod_ver = lp.get("model_version") or "Policy Baseline"
                est_marks = f"{float(lp['predicted_final_marks']):.1f}%" if lp.get("predicted_final_marks") else "Not estimated"
                conf_v = float(lp.get("confidence") or 0.0)
                conf_disp = f"{conf_v:.1f}%" if conf_v > 0.0 else "N/A (calibrated probabilities unavailable)"
                render_html(
                    f"""
                    <div style="font-size:13.5px; line-height:1.85; color:#334155;">
                        <strong>Predicted Category:</strong> {chip_html(lp['predicted_category'], small=True)}<br/>
                        <strong>Estimated Final Score:</strong> {html.escape(est_marks)} (Confidence: {html.escape(conf_disp)})<br/>
                        <strong>Model Used:</strong> {html.escape(str(mod_name))} (<code>{html.escape(str(mod_ver))}</code>)<br/>
                        <strong>Prediction Timestamp:</strong> {html.escape(str(lp['created_at']))}<br/>
                        <strong>Reason:</strong> {html.escape(str(lp['main_reason'] or 'Based on internal assessments and attendance'))}
                    </div>
                    """
                )
                st.caption("Predictions are decision-support estimates based on pre-exam academic indicators, not guaranteed final outcomes.")
            else:
                st.info("No saved ML prediction recorded yet for this student's latest academic record.")

    # Attendance History + Assessment History
    h_left, h_right = st.columns(2, gap="medium")
    with h_left:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Attendance History</div>', unsafe_allow_html=True)
            att_df = profile["attendance_logs_df"]
            snaps = profile["record_snapshots_df"]
            if not att_df.empty:
                disp_att = att_df[["attendance_date", "status", "marked_by", "created_at"]].rename(
                    columns={"attendance_date": "Session Date", "status": "Status", "marked_by": "Marked By", "created_at": "Logged At"}
                )
                st.dataframe(disp_att, use_container_width=True, hide_index=True, height=220)
            else:
                st.info(f"Current cumulative attendance is {ov['attendance']:.1f}%. No separate daily attendance sessions have been logged via Bulk Attendance yet.")

            if not snaps.empty and len(snaps) > 1:
                fig_att = px.line(
                    snaps.iloc[::-1],
                    x="updated_at",
                    y="attendance",
                    markers=True,
                    title="Upload Snapshot Attendance Trend",
                    height=190,
                )
                fig_att.update_layout(margin=dict(l=8, r=8, t=30, b=8), xaxis_title="", yaxis_title="Attendance %")
                st.plotly_chart(fig_att, use_container_width=True, config={"displayModeBar": False}, key=f"mc_stu_att_{chosen_sid}")

    with h_right:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Assessment & Marks History</div>', unsafe_allow_html=True)
            comp_df = pd.DataFrame(
                [
                    {"Component": "Internal 1 (28)", "Percent": round(float(ov["internal_1"]) / 28.0 * 100, 1)},
                    {"Component": "Internal 2 (42)", "Percent": round(float(ov["internal_2"]) / 42.0 * 100, 1)},
                    {"Component": "Assignment (10)", "Percent": round(float(ov["assignment"]) / 10.0 * 100, 1)},
                    {"Component": "Practical (50)", "Percent": round(float(ov["practical"]) / 50.0 * 100, 1)},
                ]
            )
            fig_comp = px.bar(
                comp_df,
                x="Component",
                y="Percent",
                text="Percent",
                color="Percent",
                color_continuous_scale=["#B91C1C", "#F5B731", "#2DD4A0"],
                range_color=[0, 100],
                height=210,
            )
            fig_comp.update_layout(
                margin=dict(l=8, r=8, t=10, b=8),
                coloraxis_showscale=False,
                yaxis_range=[0, 115],
                xaxis_title="",
                yaxis_title="Score %",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
            )
            fig_comp.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False}, key=f"mc_stu_comp_{chosen_sid}")

            mk_df = profile["marks_logs_df"]
            if not mk_df.empty:
                disp_mk = mk_df[["assessment_type", "score", "max_score", "updated_by", "created_at"]].rename(
                    columns={"assessment_type": "Assessment", "score": "Score", "max_score": "Max", "updated_by": "Updated By", "created_at": "Logged At"}
                )
                st.dataframe(disp_mk, use_container_width=True, hide_index=True, height=180)
            else:
                st.caption("Showing latest uploaded academic component scores. Subsequent manual marks edits will appear in this audit trail.")

    # Mentoring History
    with st.container(border=True):
        st.markdown('<div class="card-heading">Mentoring & Intervention History</div>', unsafe_allow_html=True)
        ment_df = profile["mentoring_history_df"]
        if ment_df.empty:
            st.info("No mentoring plans or interventions have been recorded for this student in this subject yet.")
        else:
            disp_ment = ment_df[
                ["subject", "faculty_name", "action_plan", "status", "baseline_overall", "latest_overall", "delta", "created_at", "updated_at"]
            ].rename(
                columns={
                    "subject": "Subject",
                    "faculty_name": "Mentor",
                    "action_plan": "Support Action Plan",
                    "status": "Status",
                    "baseline_overall": "Baseline %",
                    "latest_overall": "Latest %",
                    "delta": "Change",
                    "created_at": "Created",
                    "updated_at": "Updated",
                }
            )
            st.dataframe(disp_ment, use_container_width=True, hide_index=True, height=200)

        if st.button("Manage Interventions in Mentoring & Interventions", key="mc_stu_go_ment"):
            st.session_state.active_tab = "Mentoring & Interventions"
            st.rerun()


def _render_class_datasets_view(auth_ctx, roster_data: dict, thresholds: dict, database, render_class_prediction_fn):
    uploads_df = roster_data["uploads_df"]
    info = roster_data["class_info"]

    if uploads_df.empty:
        st.info("No uploaded class sheets yet for this class and subject.")
        if st.button("Upload Dataset Now", key="mc_ds_go_upload", type="primary"):
            st.session_state.active_tab = "Data Management"
            st.rerun()
        return

    ds_options = {
        f"{r['dataset_name']} ({r['uploaded_at']}) [{r['row_count']} rows]": int(r["id"])
        for _, r in uploads_df.iterrows()
    }
    labels = list(ds_options.keys())
    c1, c2 = st.columns([3.4, 1.1])
    with c1:
        picked = st.selectbox("Select Saved Upload Snapshot", labels, key=f"mc_ds_pick_{info['class_id']}_{info['subject_id']}")
    chosen_id = ds_options[picked]
    with c2:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        if st.button("Delete Selected Upload", key=f"del_my_cls_{chosen_id}", type="secondary", use_container_width=True):
            database.delete_dataset(chosen_id, auth_ctx=auth_ctx)
            st.session_state.pop("selected_class_ds_id", None)
            st.rerun()

    ds_students = database.get_students(dataset_id=chosen_id, auth_ctx=auth_ctx)
    ds_meta_row = uploads_df[uploads_df["id"] == chosen_id].iloc[0]
    ds_meta = {
        "class_name": info["class_name"],
        "subject": info["subject_name"],
        "semester": info["semester"],
        "uploaded_at": ds_meta_row["uploaded_at"],
    }
    render_class_prediction_fn(ds_students, ds_meta, thresholds, f"mycls_{chosen_id}")


def render_my_classes_portal(user: dict, auth_ctx, thresholds: dict, database, render_class_prediction_fn):
    """Phase 3: Assigned Class Cards, Backend-Scoped Roster, and Anonymised Student Profiles."""
    render_html(
        """
        <div class="page-title">My Classes & Student Profiles</div>
        <div class="page-subtitle">Manage your assigned classes and subjects, review class academic rosters, and inspect individual student profiles.</div>
        """
    )

    sess_f = st.session_state.get("mc_sess_filter", "All Sessions")
    course_f = st.session_state.get("mc_course_filter", "All Courses")
    cards_data = repo.get_faculty_class_cards(auth_ctx, session_filter=sess_f, course_filter=course_f)
    opts = cards_data["filter_options"]

    if sess_f not in opts["sessions"]:
        sess_f = "All Sessions"
        st.session_state["mc_sess_filter"] = sess_f
        cards_data = repo.get_faculty_class_cards(auth_ctx, sess_f, "All Courses")
        opts = cards_data["filter_options"]
    if course_f not in opts["courses"]:
        course_f = "All Courses"
        st.session_state["mc_course_filter"] = course_f
        cards_data = repo.get_faculty_class_cards(auth_ctx, sess_f, course_f)

    f1, f2, f3 = st.columns([1.3, 1.5, 0.8])
    with f1:
        sel_sess = st.selectbox("Academic Session", opts["sessions"], key="mc_sess_filter")
    with f2:
        sel_course = st.selectbox("Course", opts["courses"], key="mc_course_filter")
    with f3:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        if st.button("Reset Filters", key="mc_reset_filters", use_container_width=True):
            st.session_state["mc_sess_filter"] = "All Sessions"
            st.session_state["mc_course_filter"] = "All Courses"
            st.rerun()

    if (sel_sess, sel_course) != (sess_f, course_f):
        cards_data = repo.get_faculty_class_cards(auth_ctx, session_filter=sel_sess, course_filter=sel_course)

    cards = cards_data["cards"]
    valid_pairs = [(int(c["class_id"]), int(c["subject_id"])) for c in cards]
    selected_pair = st.session_state.get("selected_mc_pair")
    if selected_pair not in valid_pairs:
        selected_pair = valid_pairs[0] if valid_pairs else None
        st.session_state["selected_mc_pair"] = selected_pair

    _render_class_cards(cards, selected_pair)

    if not cards or selected_pair is None:
        render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')
        return

    # Multi-class comparison chart when >1 evaluated class-subject exists
    evaluated_cards = [c for c in cards if c["evaluated_count"] > 0]
    if len(evaluated_cards) > 1:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Assigned Classes & Subjects Performance Comparison</div>', unsafe_allow_html=True)
            comp_rows = []
            for c in evaluated_cards:
                lbl = f"{c['class_name']} - {c['subject_name']}"
                comp_rows.extend([
                    {"Label": lbl, "Category": "Good", "Students": c["good_count"]},
                    {"Label": lbl, "Category": "Average", "Students": c["avg_count"]},
                    {"Label": lbl, "Category": "At Risk", "Students": c["risk_count"]},
                ])
            fig_mc = px.bar(
                pd.DataFrame(comp_rows),
                x="Label",
                y="Students",
                color="Category",
                barmode="group",
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                height=230,
            )
            fig_mc.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=8, r=8, t=8, b=8),
                xaxis_title="",
                yaxis_title="Students",
                legend_title="",
            )
            st.plotly_chart(fig_mc, use_container_width=True, config={"displayModeBar": False}, key="mc_multi_cls_comp")

    # Selected Class Workspace
    cls_id, sub_id = selected_pair
    roster_data = repo.get_class_subject_roster(auth_ctx, cls_id, sub_id)
    info = roster_data["class_info"]

    render_html(
        f"""
        <div class="info-strip">
            Selected Class: <strong>{html.escape(str(info['class_name']))}</strong>
            ({html.escape(str(info['course_name']))}, {html.escape(str(info['semester']))}, Sec {html.escape(str(info['section']))}) &bull;
            Session: <strong>{html.escape(str(info['session_name']))}</strong> &bull;
            Subject: <strong>{html.escape(str(info['subject_name']))}</strong> (<code>{html.escape(str(info['subject_code']))}</code>)
        </div>
        """
    )

    subview = st.session_state.get("mc_subview", "Class Roster")
    sv_cols = st.columns(3)
    for idx, label in enumerate(["Class Roster", "Student Profile", "Manage Class Uploads"]):
        with sv_cols[idx]:
            if st.button(
                label,
                key=f"mc_sv_{label}",
                type="primary" if subview == label else "secondary",
                use_container_width=True,
            ):
                st.session_state["mc_subview"] = label
                st.rerun()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    if subview == "Student Profile":
        _render_student_profile_view(auth_ctx, cls_id, sub_id, roster_data["roster_df"])
    elif subview == "Manage Class Uploads":
        _render_class_datasets_view(auth_ctx, roster_data, thresholds, database, render_class_prediction_fn)
    else:
        _render_class_roster_view(roster_data, thresholds)

    render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')
