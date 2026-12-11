from datetime import date, timedelta
import html
import pandas as pd
import plotly.express as px
import streamlit as st
from backend import repositories as repo
from ui.shared import chip_html, render_html


def _kpi_card_html(label: str, value, subtext: str = "", accent: str = "#1B2340") -> str:
    return (
        f'<div class="fac-kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="fac-kpi-label">{html.escape(str(label))}</div>'
        f'<div class="fac-kpi-val" style="color:{accent};">{html.escape(str(value))}</div>'
        f'<div class="fac-kpi-sub">{html.escape(str(subtext))}</div>'
        f'</div>'
    )


def _status_badge_html(status: str) -> str:
    s = str(status or "Open")
    if s == "Completed":
        bg, fg = "#D1FAE5", "#065F46"
    elif s == "In Progress":
        bg, fg = "#DBEAFE", "#1E40AF"
    else:
        bg, fg = "#FEF3C7", "#92400E"
    return (
        f'<span style="display:inline-block; padding:2px 9px; border-radius:999px; '
        f'font-size:11.5px; font-weight:700; background-color:{bg}; color:{fg};">{html.escape(s)}</span>'
    )


def render_faculty_mentoring_portal(user: dict, auth_ctx, thresholds: dict):
    """Phase 7: Closed-Loop Faculty Mentoring & Interventions Workspace."""
    render_html(
        """
        <div class="page-title">Mentoring & Interventions</div>
        <div class="page-subtitle">Coordinate faculty support plans, record follow-up outcomes, and compare student academic progress after intervention.</div>
        <div class="info-strip">
            <strong>Supportive Decision-Support Policy:</strong> Predictions help identify students who may benefit from extra mentoring.
            Never use predictions to automatically punish, exclude, or permanently label a student.
        </div>
        """
    )

    dm_l, dm_r = st.columns([3.2, 1.1])
    dm_l.caption("Bulk Attendance and Assessment Marks updates are managed centrally under Data Management so academic inputs stay in one place.")
    if dm_r.button("Open Data Management", key="ment_top_go_dm", use_container_width=True):
        st.session_state.active_tab = "Data Management"
        st.rerun()

    # Load initial workspace options
    base_data = repo.get_mentoring_workspace_data(auth_ctx)
    assign_df = base_data["assignments_df"]

    if assign_df.empty:
        st.warning("No assigned classes or subjects found for your account yet. Contact your College Admin under 'Academic Setup'.")
        return

    pair_options = {"All Assigned Classes & Subjects": None}
    for _, r in assign_df.iterrows():
        lbl = f"{r['class_name']} (Sec {r['section']}, {r['semester']}) — {r['subject_name']}"
        pair_options[lbl] = (int(r["class_id"]), int(r["subject_id"]))

    f1, f2 = st.columns([1.8, 1.0])
    sel_pair_lbl = f1.selectbox("Filter by Assigned Class & Subject", list(pair_options.keys()), key="ment_pair_filter")
    sel_stat_f = f2.selectbox("Filter by Intervention Status", ["All", "Open", "In Progress", "Completed"], key="ment_status_filter")

    selected_pair = pair_options[sel_pair_lbl]
    ws = repo.get_mentoring_workspace_data(auth_ctx, class_filter_pair=selected_pair, status_filter=sel_stat_f)

    summary = ws["summary"]
    review_df = ws["review_queue_df"]
    roster_df = ws["roster_df"]
    iv_df = ws["interventions_df"]

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(_kpi_card_html("Requiring Review", summary["review_needed_count"], "Below risk / attendance threshold", "#B91C1C"))
    with k2:
        render_html(_kpi_card_html("Open Plans", summary["open_count"], "Awaiting initial faculty action", "#B45309"))
    with k3:
        render_html(_kpi_card_html("In Progress", summary["in_progress_count"], "Active mentoring follow-ups", "#2563EB"))
    with k4:
        render_html(_kpi_card_html("Completed", summary["completed_count"], "Closed with recorded outcome", "#0D9488"))
    with k5:
        render_html(_kpi_card_html("Improved Scores", summary["improved_count"], "Positive post-intervention gain", "#1B2340"))

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    t_rev, t_new, t_track, t_hist = st.tabs([
        "1. Students Requiring Review",
        "2. Create Mentoring Plan",
        "3. Track & Update Follow-Ups",
        "4. Student History & Progress Comparison",
    ])

    # ---------------------------------------------------------
    # TAB 1: Students Requiring Review
    # ---------------------------------------------------------
    with t_rev:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Students Flagged for Supportive Faculty Review</div>', unsafe_allow_html=True)
            if review_df.empty:
                st.success("No students currently trigger review thresholds in the selected class scope.")
            else:
                disp_rev = review_df[
                    ["student_id", "class_name", "subject_name", "attendance", "overall_score", "category", "main_reason", "recovery_plan", "has_active_plan"]
                ].copy()
                disp_rev["has_active_plan"] = disp_rev["has_active_plan"].map(lambda x: "Active Plan" if x else "Needs Plan")
                disp_rev = disp_rev.rename(
                    columns={
                        "student_id": "Student ID",
                        "class_name": "Class",
                        "subject_name": "Subject",
                        "attendance": "Attendance %",
                        "overall_score": "Overall %",
                        "category": "Category",
                        "main_reason": "Diagnostic Reason",
                        "recovery_plan": "Suggested Support",
                        "has_active_plan": "Mentoring Status",
                    }
                )
                st.dataframe(disp_rev, use_container_width=True, hide_index=True)

                q_opts = {
                    f"{r['student_id']} — {r['class_name']} ({r['subject_name']}) [Score: {r['overall_score']:.1f}% | Att: {r['attendance']:.1f}%]": (
                        str(r["student_id"]),
                        int(r["class_id"]),
                        int(r["subject_id"]),
                    )
                    for _, r in review_df.iterrows()
                }
                qc1, qc2 = st.columns([2.5, 1.0])
                q_pick = qc1.selectbox("Select Flagged Student to Prepare Mentoring Plan", list(q_opts.keys()), key="ment_rev_pick")
                qc2.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
                if qc2.button("Load into Create Plan", key="ment_rev_load_btn", type="primary", use_container_width=True):
                    st.session_state["ment_prefill_stu"] = q_opts[q_pick]
                    st.success(f"Loaded {q_opts[q_pick][0]} — open tab '2. Create Mentoring Plan' to finalize and save.")

    # ---------------------------------------------------------
    # TAB 2: Create Mentoring Plan
    # ---------------------------------------------------------
    with t_new:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Create Closed-Loop Mentoring Plan</div>', unsafe_allow_html=True)
            if roster_df.empty:
                st.info("No evaluated student records available yet. Upload class data under Data Management first.")
            else:
                stu_choices = {}
                for _, rr in roster_df.iterrows():
                    key_lbl = f"{rr['student_id']} — {rr['class_name']} | {rr['subject_name']} ({rr['category']}, {rr['overall_score']:.1f}%)"
                    stu_choices[key_lbl] = rr

                choice_keys = list(stu_choices.keys())
                prefill = st.session_state.get("ment_prefill_stu")
                def_idx = 0
                if prefill:
                    p_sid, p_cid, p_sub = prefill
                    for i, k in enumerate(choice_keys):
                        rr = stu_choices[k]
                        if str(rr["student_id"]) == p_sid and int(rr["class_id"]) == p_cid and int(rr["subject_id"]) == p_sub:
                            def_idx = i
                            break

                picked_lbl = st.selectbox("Select Student & Subject (Anonymised ID)", choice_keys, index=def_idx, key="ment_new_stu_sel")
                srow = stu_choices[picked_lbl]

                render_html(
                    f"""
                    <div class="info-strip">
                        Current Pre-Exam Baseline: {chip_html(srow['category'], small=True)}
                        <strong>Overall: {float(srow['overall_score']):.1f}%</strong> &bull;
                        <strong>Attendance: {float(srow['attendance']):.1f}%</strong> &bull;
                        Subject: <strong>{html.escape(str(srow['subject_name']))}</strong>
                    </div>
                    """
                )

                default_reason = str(srow.get("main_reason") or "Targeted academic mentoring support")
                default_support = str(srow.get("recovery_plan") or "Guided revision and attendance monitoring")

                reason_val = st.text_input("Reason for Intervention *", value=default_reason, key=f"ment_reason_{srow['student_id']}_{srow['subject_id']}")
                support_val = st.text_input("Suggested Support Actions", value=default_support, key=f"ment_support_{srow['student_id']}_{srow['subject_id']}")
                plan_val = st.text_area(
                    "Mentoring Action Plan *",
                    placeholder="e.g., Weekly 30-min doubt clearing on linked lists + parent/attendance check-in before Internal 2...",
                    key="ment_new_plan_txt",
                )
                c_a, c_b, c_c = st.columns([1.6, 1.0, 1.0])
                taken_val = c_a.text_input("Initial Action Taken by Faculty (optional)", placeholder="e.g., Shared remedial problem set #1", key="ment_new_taken")
                fdate_val = c_b.date_input("Follow-Up Date", value=date.today() + timedelta(days=7), key="ment_new_fdate")
                stat_val = c_c.selectbox("Status", ["Open", "In Progress", "Completed"], index=0, key="ment_new_stat")
                outcome_val = st.text_input("Initial Follow-Up Notes / Outcome (optional)", placeholder="Recorded if action already taken...", key="ment_new_outcome")

                if st.button("Create Mentoring Plan", type="primary", key="ment_create_submit"):
                    try:
                        new_id = repo.create_mentoring_plan(
                            auth_ctx=auth_ctx,
                            student_code=str(srow["student_id"]),
                            class_id=int(srow["class_id"]),
                            subject_id=int(srow["subject_id"]),
                            action_plan=plan_val,
                            reason_for_intervention=reason_val,
                            suggested_support=support_val,
                            action_taken=taken_val,
                            follow_up_date=str(fdate_val),
                            follow_up_outcome=outcome_val,
                            status=stat_val,
                            upload_id=int(srow["upload_id"]),
                        )
                        st.session_state.pop("ment_prefill_stu", None)
                        st.success(f"Created mentoring plan #{new_id} for {srow['student_id']} ({stat_val}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not create mentoring plan: {exc}")

    # ---------------------------------------------------------
    # TAB 3: Track & Update Follow-Ups
    # ---------------------------------------------------------
    with t_track:
        if iv_df.empty:
            st.info("No mentoring plans match the active filter. Create a plan under '2. Create Mentoring Plan'.")
        else:
            for _, ir in iv_df.iterrows():
                iv_id = int(ir["id"])
                delta_ovr = float(ir["overall_delta"])
                delta_sign = "+" if delta_ovr > 0 else ""
                delta_col = "#0D9488" if delta_ovr > 0 else ("#B91C1C" if delta_ovr < 0 else "#64748B")
                att_d = float(ir["attendance_delta"])
                att_sign = "+" if att_d > 0 else ""

                with st.container(border=True):
                    top_l, top_r = st.columns([2.6, 1.0])
                    with top_l:
                        render_html(
                            f"""
                            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:6px;">
                                <span style="font-size:15.5px; font-weight:700; color:#1B2340;">{html.escape(str(ir['student_id']))}</span>
                                <span style="font-size:12.5px; color:#475569; font-weight:600;">{html.escape(str(ir['class_name']))} &bull; {html.escape(str(ir['subject']))}</span>
                                {_status_badge_html(ir['status'])}
                            </div>
                            <div style="font-size:13px; color:#334155; line-height:1.6;">
                                <strong>Support Goal:</strong> {html.escape(str(ir.get('support_goal') or 'Academic readiness support'))}
                                {(' &bull; <strong>What-If Scenario:</strong> #' + str(int(ir['scenario_id']))) if pd.notna(ir.get('scenario_id')) else ''}<br/>
                                <strong>Reason:</strong> {html.escape(str(ir['reason_for_intervention'] or 'Faculty support'))}<br/>
                                <strong>Suggested Support:</strong> {html.escape(str(ir['suggested_support'] or 'N/A'))}<br/>
                                <strong>Plan:</strong> {html.escape(str(ir['action_plan']))}<br/>
                                <strong>Action Taken:</strong> {html.escape(str(ir['action_taken'] or 'Pending faculty log'))} &bull;
                                <strong>Follow-Up Date:</strong> {html.escape(str(ir['follow_up_date'] or 'Not set'))}<br/>
                                <strong>Follow-Up Outcome:</strong> {html.escape(str(ir['follow_up_outcome'] or 'Pending review'))}
                            </div>
                            """
                        )
                    with top_r:
                        render_html(
                            f"""
                            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:10px 12px; font-size:12.5px; color:#1B2340;">
                                <div style="font-size:11px; font-weight:700; color:#64748B; text-transform:uppercase; margin-bottom:4px;">Academic Progress</div>
                                <div>Score: <strong>{ir['baseline_overall']:.1f}% &rarr; {ir['latest_overall']:.1f}%</strong></div>
                                <div style="color:{delta_col}; font-weight:700; margin-bottom:6px;">Score Change: {delta_sign}{delta_ovr:.1f}%</div>
                                <div>Attendance: <strong>{ir['baseline_attendance']:.1f}% &rarr; {ir['latest_attendance']:.1f}%</strong> ({att_sign}{att_d:.1f}%)</div>
                            </div>
                            """
                        )

                    with st.expander(f"Update Action, Follow-Up & Status (#{iv_id})", expanded=False):
                        u1, u2 = st.columns([1.0, 1.0])
                        stat_opts = ["Open", "In Progress", "Completed"]
                        cur_stat_idx = stat_opts.index(ir["status"]) if ir["status"] in stat_opts else 0
                        new_stat = u1.selectbox("Status", stat_opts, index=cur_stat_idx, key=f"up_iv_stat_{iv_id}")
                        try:
                            init_dt = date.fromisoformat(str(ir["follow_up_date"])) if ir["follow_up_date"] else date.today() + timedelta(days=7)
                        except ValueError:
                            init_dt = date.today() + timedelta(days=7)
                        new_fdate = u2.date_input("Follow-Up Date", value=init_dt, key=f"up_iv_fdate_{iv_id}")
                        new_taken = st.text_input("Action Taken by Faculty", value=str(ir["action_taken"] or ""), key=f"up_iv_taken_{iv_id}")
                        new_out = st.text_area("Follow-Up Outcome", value=str(ir["follow_up_outcome"] or ""), key=f"up_iv_out_{iv_id}", height=70)

                        if st.button("Save Follow-Up Update", key=f"up_iv_btn_{iv_id}", type="primary"):
                            res_up = repo.update_mentoring_plan(
                                auth_ctx=auth_ctx,
                                intervention_id=iv_id,
                                status=new_stat,
                                action_taken=new_taken,
                                follow_up_date=str(new_fdate),
                                follow_up_outcome=new_out,
                            )
                            st.success(f"Updated plan #{iv_id} ({res_up['status']}) — latest score {res_up['latest_overall']:.1f}%.")
                            st.rerun()

    # ---------------------------------------------------------
    # TAB 4: Student-Wise Mentoring History & Academic Comparison
    # ---------------------------------------------------------
    with t_hist:
        all_ws = repo.get_mentoring_workspace_data(auth_ctx, class_filter_pair=selected_pair, status_filter="All")
        all_iv = all_ws["interventions_df"]
        if all_iv.empty:
            st.info("No mentoring records exist yet for student-wise progress comparison.")
        else:
            stu_list = sorted(all_iv["student_id"].unique().tolist())
            picked_stu = st.selectbox("Select Anonymised Student ID", stu_list, key="ment_hist_stu_pick")
            s_iv = all_iv[all_iv["student_id"] == picked_stu].copy()

            st.markdown(f"**Academic Progress Comparison After Intervention ({html.escape(picked_stu)})**")
            comp_rows = []
            for _, rr in s_iv.iterrows():
                tag = f"#{int(rr['id'])} ({rr['subject']})"
                comp_rows.extend([
                    {"Intervention": tag, "Stage": "Baseline Score %", "Percent": float(rr["baseline_overall"])},
                    {"Intervention": tag, "Stage": "Latest Score %", "Percent": float(rr["latest_overall"])},
                ])
            fig_comp = px.bar(
                pd.DataFrame(comp_rows),
                x="Intervention",
                y="Percent",
                color="Stage",
                barmode="group",
                text="Percent",
                color_discrete_map={"Baseline Score %": "#64748B", "Latest Score %": "#2DD4A0"},
                height=280,
            )
            fig_comp.update_layout(
                margin=dict(l=10, r=10, t=12, b=10),
                yaxis_range=[0, 110],
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                xaxis_title="",
                legend_title="",
            )
            fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(fig_comp, use_container_width=True, key="ment_stu_prog_chart")

            disp_h = s_iv[
                [c for c in ["id", "class_name", "subject", "status", "support_goal", "scenario_id", "reason_for_intervention", "suggested_support", "action_plan", "action_taken", "follow_up_date", "follow_up_outcome", "baseline_overall", "latest_overall", "overall_delta", "updated_at"] if c in s_iv.columns]
            ].rename(
                columns={
                    "id": "Plan #",
                    "class_name": "Class",
                    "subject": "Subject",
                    "status": "Status",
                    "support_goal": "Support Goal",
                    "scenario_id": "What-If #",
                    "reason_for_intervention": "Reason",
                    "suggested_support": "Suggested Support",
                    "action_plan": "Plan",
                    "action_taken": "Action Taken",
                    "follow_up_date": "Follow-Up Date",
                    "follow_up_outcome": "Outcome",
                    "baseline_overall": "Baseline %",
                    "latest_overall": "Latest %",
                    "overall_delta": "Change %",
                    "updated_at": "Updated",
                }
            )
            st.dataframe(disp_h, use_container_width=True, hide_index=True)
            st.caption("Notice: Baseline-to-latest score changes track observed monitoring progress during mentoring and do not prove standalone causal impact.")

    render_html('<div class="footer-note">Student IDs are anonymised. Predictions and mentoring plans support student growth, never punitive exclusion.</div>')
