import pandas as pd
import plotly.express as px
import streamlit as st
from backend import repositories as repo
from ui.shared import chip_html, dataframe_to_excel_bytes, render_html, status_pill_html


def render_faculty_class_summary_card(ds_df: pd.DataFrame):
    """Show faculty-wise and class-wise prediction summary inside College Admin's Department Hub."""
    if ds_df.empty:
        return
    with st.container(border=True):
        render_html('<div class="card-heading">Faculty-Wise & Class-Wise Prediction Summary</div>')
        rows_html = ""
        for _, ds in ds_df.iterrows():
            rows_html += f"""
            <tr>
                <td style="font-weight:600;">{ds['uploaded_by']}</td>
                <td>{ds['class_name']}</td>
                <td>{ds['subject']}</td>
                <td>{ds['semester']}</td>
                <td>{int(ds['row_count'])}</td>
                <td>{int(ds['good_count'])}</td>
                <td>{int(ds['avg_count'])}</td>
                <td>{int(ds['risk_count'])}</td>
            </tr>
            """
        render_html(
            f"""
            <div style="overflow-x:auto;">
            <table class="custom-table">
                <thead>
                    <tr><th>Faculty</th><th>Class</th><th>Subject</th><th>Semester</th><th>Total</th><th>Good</th><th>Average</th><th>At Risk</th></tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
            </div>
            """
        )


def render_college_and_faculty_tab(user: dict, auth_ctx, database):
    """College Admin tab for College Profile, Faculty Accounts Lifecycle, Prediction Audit & Activity Logs."""
    st.markdown('<div class="page-title">College profile, faculty accounts & audit</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Manage your college profile, create or deactivate faculty accounts, reset passwords, and inspect college-scoped audit logs.</div>',
        unsafe_allow_html=True,
    )

    profile = repo.get_college_profile(auth_ctx)
    with st.container(border=True):
        render_html(
            f'<div class="card-heading">College Profile &mdash; <code>{profile["college_code"]}</code> {status_pill_html(profile["status"])}</div>'
        )
        pc1, pc2, pc3 = st.columns(3)
        p_name = pc1.text_input("College Name", value=profile["college_name"], key="ca_col_name")
        p_email = pc2.text_input("Official Email", value=profile["email"], key="ca_col_email")
        p_addr = pc3.text_input("Address / Campus", value=profile["address"], key="ca_col_addr")
        if st.button("Update College Profile", key="btn_ca_save_col", type="primary"):
            try:
                upd = repo.update_own_college_profile(auth_ctx, p_name, p_email, p_addr)
                st.session_state.user["college_name"] = upd["college_name"]
                st.success(f"College profile updated for '{upd['college_name']}'.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    fa_c1, fa_c2 = st.columns([1.05, 1.45], gap="large")
    depts_df = repo.list_departments_df(auth_ctx)
    dept_map = {r["department_name"]: int(r["department_id"]) for _, r in depts_df.iterrows()} if not depts_df.empty else {}

    with fa_c1:
        with st.container(border=True):
            render_html('<div class="card-heading">Create HOD / Faculty Account</div>')
            render_html('<div class="card-subtext">Provision department-scoped HOD accounts and Faculty accounts for SISTec-R. Usernames remain fixed after creation.</div>')
            new_name = st.text_input("Full Name", key="hod_new_name", placeholder="e.g., Dr. Rajesh Sharma / Prof. Anjali")
            new_uname = st.text_input("Fixed Username", key="hod_new_uname", placeholder="e.g., hod_cse / fac_anjali")
            new_email = st.text_input("Email (optional)", key="hod_new_email", placeholder="name@sistecr.ac.in")
            new_pwd = st.text_input("Initial Password", type="password", key="hod_new_pwd", placeholder="Minimum 6 characters")
            new_role = st.selectbox("Portal Role", ["hod", "faculty"], format_func=lambda r: "HOD (Department Administration)" if r == "hod" else "Faculty (Academic Management)", key="hod_new_role")

            sel_dept_id = None
            if dept_map:
                dept_choices = list(dept_map.keys()) if new_role == "hod" else ["Unassigned (Optional)"] + list(dept_map.keys())
                sel_dept_lbl = st.selectbox("Assigned Department", dept_choices, key="hod_new_dept")
                if sel_dept_lbl != "Unassigned (Optional)":
                    sel_dept_id = dept_map[sel_dept_lbl]
            elif new_role == "hod":
                st.warning("Create a Department under 'Academic Setup' first before provisioning an HOD account.")

            if st.button("Create Account", key="btn_hod_create_user", type="primary", use_container_width=True):
                created_u, create_err = database.create_user(
                    new_uname, new_pwd, new_role, new_name, email=new_email, auth_ctx=auth_ctx, department_id=sel_dept_id
                )
                if create_err:
                    st.error(create_err)
                else:
                    st.success(f"Created {created_u['db_role'].upper()} account `{created_u['username']}`.")
                    st.rerun()

    with fa_c2:
        with st.container(border=True):
            render_html('<div class="card-heading">SISTec-R Account Directory</div>')
            render_html('<div class="card-subtext">Manage Principal, HOD, and Faculty access, department assignments, and password resets.</div>')
            users_df = database.get_all_users(auth_ctx=auth_ctx)
            for _, ur in users_df.iterrows():
                uid = int(ur["id"])
                uc1, uc2, uc3, uc4 = st.columns([2.0, 1.3, 0.9, 0.9])
                dept_badge = f" [{ur['department_name']}]" if ur.get("department_name") and ur.get("department_name") != "—" else ""
                role_lbl = "Principal" if ur["role"] == "admin" else ("HOD" if ur["role"] == "hod" else "Faculty")
                uc1.markdown(f"**{ur['full_name']}** (`{ur['username']}`)")
                uc2.markdown(f"{role_lbl}{dept_badge} &bull; {int(ur['uploaded_classes'])} uploads")
                uc3.markdown(status_pill_html(ur["status"]), unsafe_allow_html=True)

                if ur["username"] not in (user["username"], "admin"):
                    tog_lbl = "Deactivate" if ur["status"] == "active" else "Activate"
                    next_st = "inactive" if ur["status"] == "active" else "active"
                    if uc4.button(tog_lbl, key=f"tog_usr_{uid}", type="secondary", use_container_width=True):
                        ok, msg = database.update_user_status(uid, next_st, auth_ctx=auth_ctx)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                else:
                    uc4.caption("Protected")

                with st.expander(f"Manage — {ur['username']}", expanded=False):
                    ep1, ep2 = st.columns(2)
                    ed_fn = ep1.text_input("Full Name", value=ur["full_name"], key=f"ed_fn_{uid}")
                    ed_em = ep2.text_input("Email", value=ur["email"] or "", key=f"ed_em_{uid}")
                    if st.button("Save Name & Email", key=f"btn_ed_prof_{uid}", type="secondary"):
                        ok, msg = repo.update_college_user_profile(auth_ctx, uid, ed_fn, ed_em)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

                    if ur["role"] in ("hod", "faculty") and dept_map:
                        d_opts = (list(dept_map.keys()) if ur["role"] == "hod" else ["None"] + list(dept_map.keys()))
                        cur_d = ur.get("department_name") if ur.get("department_name") in dept_map else ("None" if ur["role"] == "faculty" else d_opts[0])
                        dc1, dc2 = st.columns([2.5, 1])
                        new_d_lbl = dc1.selectbox("Department", d_opts, index=d_opts.index(cur_d) if cur_d in d_opts else 0, key=f"ed_dept_{uid}")
                        if dc2.button("Assign Dept", key=f"btn_ed_dept_{uid}", type="secondary", use_container_width=True):
                            new_did = None if new_d_lbl == "None" else dept_map[new_d_lbl]
                            ok, msg = repo.update_user_department(auth_ctx, uid, new_did)
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

                    rp_c1, rp_c2 = st.columns([2.5, 1])
                    reset_pwd = rp_c1.text_input(
                        "New Password",
                        type="password",
                        key=f"reset_pwd_in_{uid}",
                        placeholder="Reset password (min 6 chars)",
                        label_visibility="collapsed",
                    )
                    if rp_c2.button("Reset Password", key=f"btn_reset_pwd_{uid}", type="primary", use_container_width=True):
                        ok, msg = database.update_user_password(uid, reset_pwd, auth_ctx=auth_ctx)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

                    if ur["username"] not in (user["username"], "admin"):
                        if st.button("Permanently Remove Account", key=f"del_usr_{uid}", type="secondary"):
                            database.delete_user_by_id(uid, user["username"], auth_ctx=auth_ctx)
                            st.rerun()

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
    at1, at2 = st.tabs(["College Prediction History", "College Activity Audit Log"])

    with at1:
        with st.container(border=True):
            cat_filter = st.selectbox("Filter by category", ["All", "Good", "Average", "At Risk"], key="ca_pred_cat_filter")
            hist_df = database.get_predictions(category=cat_filter, created_by=None, auth_ctx=auth_ctx)
            if hist_df.empty:
                st.markdown('<p class="card-subtext">No predictions recorded for this college yet.</p>', unsafe_allow_html=True)
            else:
                rows_html = ""
                for _, r in hist_df.iterrows():
                    rows_html += f"""
                    <tr>
                        <td style="font-size:12px; color:#64748B;">{r['created_at']}</td>
                        <td style="font-weight:600;">{r['student_id']}</td>
                        <td>{r['attendance']}%</td>
                        <td>{int(r['internal_1'] + r['internal_2'])} / 70</td>
                        <td>{r['assignment']} / 10</td>
                        <td>{r['practical']} / 50</td>
                        <td>{r['overall_score']}%</td>
                        <td>{chip_html(r['category'], small=True)}</td>
                        <td style="color:#475569;">{r['main_reason']}</td>
                    </tr>
                    """
                render_html(
                    f"""
                    <div style="overflow-x:auto;">
                    <table class="custom-table">
                        <thead>
                            <tr><th>Timestamp</th><th>Student ID</th><th>Attendance</th><th>Internals</th><th>Assn</th><th>Practical</th><th>Overall</th><th>Category</th><th>Main reason</th></tr>
                        </thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                    </div>
                    """
                )
                st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "Export College Prediction CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="college_prediction_history.csv",
                    mime="text/csv",
                )

    with at2:
        with st.container(border=True):
            logs_df = repo.get_audit_logs_df(auth_ctx, limit=200)
            if logs_df.empty:
                st.markdown('<p class="card-subtext">No college audit events recorded yet.</p>', unsafe_allow_html=True)
            else:
                rows_html = ""
                for _, lr in logs_df.iterrows():
                    rows_html += f"""
                    <tr>
                        <td style="font-size:12px; color:#64748B;">{lr['timestamp']}</td>
                        <td style="font-weight:600;">{lr['actor_username']}</td>
                        <td><code>{lr['action']}</code></td>
                        <td style="color:#475569; font-size:12.5px;">{lr['details']}</td>
                    </tr>
                    """
                render_html(
                    f"""
                    <div style="overflow-x:auto;">
                    <table class="custom-table">
                        <thead><tr><th>Timestamp</th><th>Actor</th><th>Action</th><th>Details</th></tr></thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                    </div>
                    """
                )
                st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "Export College Audit Log (CSV)",
                    data=logs_df.to_csv(index=False).encode("utf-8"),
                    file_name="college_audit_logs.csv",
                    mime="text/csv",
                )

    render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')


def render_college_analytics_hub(
    user: dict,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    read_only: bool = False,
):
    """Unified College Admin Analytics Dashboard with multi-filter breakdowns, upload activity & exports."""
    st.markdown('<div class="page-title">College analytics & department overview</div>', unsafe_allow_html=True)
    college_hdr = f"{user.get('college_name')} — " if user.get("college_name") else ""
    st.markdown(
        f'<div class="page-subtitle">{college_hdr}College-scoped analytics across sessions, departments, courses, semesters, classes, and subjects. Estimates only; not guaranteed final results.</div>',
        unsafe_allow_html=True,
    )

    ds_df = database.get_datasets(auth_ctx=auth_ctx)
    all_students_df = database.get_students(auth_ctx=auth_ctx)
    col_users_df = database.get_all_users(auth_ctx=auth_ctx)
    fac_n = int((col_users_df["role"] == "faculty").sum()) if not col_users_df.empty else 0

    if ds_df.empty or all_students_df.empty:
        k1, k2 = st.columns(2)
        with k1:
            render_html('<div class="kpi-card"><div class="kpi-title">Total students in college</div><div class="kpi-number">0</div></div>')
        with k2:
            render_html(f'<div class="kpi-card"><div class="kpi-title">Faculty accounts</div><div class="kpi-number">{fac_n}</div></div>')
        st.info("No class predictions uploaded yet for this college. Open 'Upload Class Data' or assign Faculty under 'Academic Setup'.")
        render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')
        return

    with st.container(border=True):
        render_html('<div class="card-heading">Filter Analytics Scope</div>')
        r1_c1, r1_c2, r1_c3 = st.columns(3)
        sess_opts = ["All Sessions"] + sorted(all_students_df["session_name"].fillna("Default").unique().tolist())
        dept_opts = ["All Departments"] + sorted(all_students_df["department_name"].fillna("General").unique().tolist())
        crs_opts = ["All Courses"] + sorted(all_students_df["course_name"].fillna("General").unique().tolist())
        sel_sess = r1_c1.selectbox("Academic Session", sess_opts, key="hub_f_sess")
        sel_dept = r1_c2.selectbox("Department", dept_opts, key="hub_f_dept")
        sel_crs = r1_c3.selectbox("Course", crs_opts, key="hub_f_crs")

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
        sem_opts = ["All Semesters"] + sorted(all_students_df["semester"].unique().tolist())
        cls_opts = ["All Classes"] + sorted(all_students_df["class_name"].fillna("General Class").unique().tolist())
        sub_opts = ["All Subjects"] + sorted(all_students_df["subject"].unique().tolist())
        fac_opts = ["All Faculty"] + sorted(all_students_df["uploaded_by"].unique().tolist())
        sel_sem = r2_c1.selectbox("Semester", sem_opts, key="hub_f_sem")
        sel_cls = r2_c2.selectbox("Class", cls_opts, key="hub_f_cls")
        sel_subj = r2_c3.selectbox("Subject", sub_opts, key="hub_f_subj")
        sel_fac = r2_c4.selectbox("Faculty", fac_opts, key="hub_f_fac")

    filtered_df = all_students_df.copy()
    if sel_sess != "All Sessions":
        filtered_df = filtered_df[filtered_df["session_name"] == sel_sess]
    if sel_dept != "All Departments":
        filtered_df = filtered_df[filtered_df["department_name"] == sel_dept]
    if sel_crs != "All Courses":
        filtered_df = filtered_df[filtered_df["course_name"] == sel_crs]
    if sel_sem != "All Semesters":
        filtered_df = filtered_df[filtered_df["semester"] == sel_sem]
    if sel_cls != "All Classes":
        filtered_df = filtered_df[filtered_df["class_name"].fillna("General Class") == sel_cls]
    if sel_subj != "All Subjects":
        filtered_df = filtered_df[filtered_df["subject"] == sel_subj]
    if sel_fac != "All Faculty":
        filtered_df = filtered_df[filtered_df["uploaded_by"] == sel_fac]

    total_n = len(filtered_df)
    good_n = int((filtered_df["category"] == "Good").sum())
    avg_n = int((filtered_df["category"] == "Average").sum())
    risk_n = int((filtered_df["category"] == "At Risk").sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(f'<div class="kpi-card"><div class="kpi-title">Students (filtered)</div><div class="kpi-number">{total_n}</div></div>')
    with k2:
        render_html(f'<div class="kpi-card"><div class="kpi-title">Faculty accounts</div><div class="kpi-number">{fac_n}</div></div>')
    with k3:
        render_html(f'<div class="kpi-card"><div>{chip_html("Good", small=True)}</div><div class="kpi-number">{good_n}</div></div>')
    with k4:
        render_html(f'<div class="kpi-card"><div>{chip_html("Average", small=True)}</div><div class="kpi-number">{avg_n}</div></div>')
    with k5:
        render_html(f'<div class="kpi-card"><div>{chip_html("At Risk", small=True)}</div><div class="kpi-number">{risk_n}</div></div>')

    st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)

    if filtered_df.empty:
        st.warning("No student records match the selected filters.")
    else:
        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            with st.container(border=True):
                render_html('<div class="card-heading">Department-Wise & Class-Wise Predictions</div>')
                dept_grp = filtered_df.groupby(["department_name", "category"]).size().reset_index(name="count")
                fig_dept = px.bar(
                    dept_grp,
                    x="department_name",
                    y="count",
                    color="category",
                    barmode="group",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=240,
                )
                fig_dept.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Department", yaxis_title="Students", legend_title="")
                st.plotly_chart(fig_dept, use_container_width=True, config={"displayModeBar": False}, key="hub_dept_bar")

        with c_right:
            with st.container(border=True):
                render_html('<div class="card-heading">Subject-Wise Performance Distribution</div>')
                subj_grp = filtered_df.groupby(["subject", "category"]).size().reset_index(name="count")
                fig_subj = px.bar(
                    subj_grp,
                    x="subject",
                    y="count",
                    color="category",
                    barmode="group",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=240,
                )
                fig_subj.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Subject", yaxis_title="Students", legend_title="")
                st.plotly_chart(fig_subj, use_container_width=True, config={"displayModeBar": False}, key="hub_subj_bar")

        c2_l, c2_r = st.columns(2, gap="large")
        with c2_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Class-Wise Standing Breakdown</div>')
                cls_grp = filtered_df.groupby(["class_name", "category"]).size().reset_index(name="count")
                fig_cls = px.bar(
                    cls_grp,
                    x="class_name",
                    y="count",
                    color="category",
                    barmode="stack",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    height=240,
                )
                fig_cls.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Class", yaxis_title="Students", legend_title="")
                st.plotly_chart(fig_cls, use_container_width=True, config={"displayModeBar": False}, key="hub_cls_bar")

        with c2_r:
            with st.container(border=True):
                render_html('<div class="card-heading">Attendance vs Estimated Score Matrix</div>')
                fig_scat = px.scatter(
                    filtered_df,
                    x="attendance",
                    y="overall_score",
                    color="category",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    hover_data=["student_id", "class_name", "subject", "uploaded_by"],
                    labels={"attendance": "Attendance (%)", "overall_score": "Est. Score (%)"},
                    height=240,
                )
                fig_scat.add_vline(x=thresholds["risk_att"], line_dash="dash", line_color="#B91C1C")
                fig_scat.add_hline(y=thresholds["risk_score"], line_dash="dash", line_color="#B91C1C")
                fig_scat.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), legend_title="")
                st.plotly_chart(fig_scat, use_container_width=True, config={"displayModeBar": False}, key="hub_scat_mat")

    st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
    t_sum, t_up, t_360, t_ds = st.tabs([
        "Faculty Summary & Reports",
        "Upload History & Faculty Activity",
        "Student 360 Drift",
        "Datasets & Interventions",
    ])

    with t_sum:
        render_faculty_class_summary_card(ds_df)
        if not filtered_df.empty:
            with st.container(border=True):
                render_html('<div class="card-heading">Download Filtered College Analytics Report</div>')
                export_cols = [
                    c for c in [
                        "student_id", "session_name", "department_name", "course_name",
                        "semester", "class_name", "subject", "uploaded_by",
                        "attendance", "internal_1", "internal_2", "assignment", "practical",
                        "previous_performance", "previous_backlogs", "overall_score", "category",
                        "confidence", "model_version", "recovery_plan",
                    ] if c in filtered_df.columns
                ]
                exp_df = filtered_df[export_cols]
                ec1, ec2, _ = st.columns([1.2, 1.2, 2.4])
                ec1.download_button(
                    "Export Report (CSV)",
                    data=exp_df.to_csv(index=False).encode("utf-8"),
                    file_name="college_analytics_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="btn_ca_rep_csv",
                )
                ec2.download_button(
                    "Export Report (Excel .xlsx)",
                    data=dataframe_to_excel_bytes(exp_df, "College_Analytics"),
                    file_name="college_analytics_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    key="btn_ca_rep_xlsx",
                )

    with t_up:
        with st.container(border=True):
            render_html('<div class="card-heading">College Upload History & Validation Status</div>')
            uh_df = repo.get_college_upload_history_df(auth_ctx)
            if uh_df.empty:
                st.markdown('<p class="card-subtext">No upload events logged yet.</p>', unsafe_allow_html=True)
            else:
                urows = ""
                for _, ur in uh_df.iterrows():
                    st_lbl = "active" if ur["upload_status"] == "processed" else "inactive"
                    urows += f"""
                    <tr>
                        <td style="font-size:12px; color:#64748B;">{ur['uploaded_at']}</td>
                        <td style="font-weight:600;">{ur['faculty_name']} ({ur['faculty_username']})</td>
                        <td>{ur['class_name'] or '—'} / {ur['subject_name'] or '—'}</td>
                        <td><code>{ur['file_name']}</code></td>
                        <td>{status_pill_html(st_lbl)} <span style="font-size:11.5px; color:#64748B;">({ur['upload_status']})</span></td>
                        <td>{int(ur['row_count'])} (G:{int(ur['good_count'])}, A:{int(ur['avg_count'])}, R:{int(ur['risk_count'])})</td>
                    </tr>
                    """
                render_html(
                    f"""
                    <div style="overflow-x:auto;">
                    <table class="custom-table">
                        <thead><tr><th>Timestamp</th><th>Faculty</th><th>Class / Subject</th><th>File</th><th>Status</th><th>Counts</th></tr></thead>
                        <tbody>{urows}</tbody>
                    </table>
                    </div>
                    """
                )
                st.download_button(
                    "Export Upload History (CSV)",
                    data=uh_df.to_csv(index=False).encode("utf-8"),
                    file_name="college_upload_history.csv",
                    mime="text/csv",
                    key="btn_ca_up_hist_csv",
                )

    with t_360:
        with st.container(border=True):
            render_html('<div class="card-heading">Student 360 Longitudinal Drift View</div>')
            unique_sids = sorted(all_students_df["student_id"].unique().tolist())
            sel_360 = st.selectbox("Inspect Anonymised Student ID across subjects & semesters", unique_sids, key="hub_s360")
            s360_df = all_students_df[all_students_df["student_id"] == sel_360].sort_values(["semester", "subject"])

            rows_360 = ""
            for _, r in s360_df.iterrows():
                rows_360 += f"""
                <tr>
                    <td>{r['class_name']}</td>
                    <td><strong>{r['subject']}</strong></td>
                    <td>{r['semester']}</td>
                    <td>{r['attendance']}%</td>
                    <td>{r['overall_score']}%</td>
                    <td>{chip_html(r['category'], small=True)}</td>
                    <td style="color:#475569; font-size:12.5px;">{r['recovery_plan']}</td>
                </tr>
                """
            render_html(
                f"""
                <div class="table-responsive">
                <table class="custom-table">
                    <thead><tr><th>Class</th><th>Subject</th><th>Semester</th><th>Attendance</th><th>Est. Score</th><th>Category</th><th>Suggested Support Action</th></tr></thead>
                    <tbody>{rows_360}</tbody>
                </table>
                </div>
                """
            )

    with t_ds:
        hub_c1, hub_c2 = st.columns(2, gap="large")
        with hub_c1:
            with st.container(border=True):
                render_html('<div class="card-heading">Uploaded Faculty Datasets</div>')
                for _, ds in ds_df.iterrows():
                    if read_only:
                        st.markdown(
                            f"**{ds['class_name']}** — {ds['subject']} ({ds['semester']}) &bull; `{ds['dataset_name']}`<br/>"
                            f"<span style='font-size:12px; color:#64748B;'>By {ds['uploaded_by']} &bull; {ds['row_count']} rows (Good: {ds['good_count']}, Avg: {ds['avg_count']}, Risk: {ds['risk_count']})</span>",
                            unsafe_allow_html=True,
                        )
                    else:
                        dc1, dc2 = st.columns([3.5, 1])
                        dc1.markdown(
                            f"**{ds['class_name']}** — {ds['subject']} ({ds['semester']}) &bull; `{ds['dataset_name']}`<br/>"
                            f"<span style='font-size:12px; color:#64748B;'>By {ds['uploaded_by']} &bull; {ds['row_count']} rows (Good: {ds['good_count']}, Avg: {ds['avg_count']}, Risk: {ds['risk_count']})</span>",
                            unsafe_allow_html=True,
                        )
                        if dc2.button("Delete", key=f"del_ds_{ds['id']}", type="secondary"):
                            database.delete_dataset(int(ds["id"]), auth_ctx=auth_ctx)
                            st.rerun()

        with hub_c2:
            with st.container(border=True):
                render_html('<div class="card-heading">Department Intervention Tracker</div>')
                int_df = database.get_interventions(auth_ctx=auth_ctx)
                if int_df.empty:
                    st.markdown('<p class="card-subtext">No mentoring interventions logged yet.</p>', unsafe_allow_html=True)
                else:
                    int_rows = ""
                    for _, ir in int_df.head(8).iterrows():
                        delta = round(float(ir["latest_overall"]) - float(ir["baseline_overall"]), 1)
                        d_str = f"+{delta}%" if delta > 0 else f"{delta}%"
                        int_rows += f"""
                        <tr>
                            <td style="font-weight:600;">{ir['student_id']}</td>
                            <td>{ir['subject']}</td>
                            <td>{ir['status']}</td>
                            <td>{ir['baseline_overall']}% &rarr; {ir['latest_overall']}% ({d_str})</td>
                        </tr>
                        """
                    render_html(
                        f'<div class="table-responsive"><table class="custom-table"><thead><tr><th>Student ID</th><th>Subject</th><th>Status</th><th>Score Progress</th></tr></thead><tbody>{int_rows}</tbody></table></div>'
                    )

    render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; not guaranteed final exam outcomes.</div>')



def _render_departments_card(auth_ctx):
    """Render Create & Manage Departments card."""
    with st.container(border=True):
        render_html('<div class="card-heading">Create &amp; Manage Departments</div>')
        d_c1, d_c2 = st.columns([2.2, 1.0])
        d_name = d_c1.text_input("Department Name", key="acad_dept_name", placeholder="e.g., Artificial Intelligence & Machine Learning")
        d_code = d_c2.text_input("Code (Required)", key="acad_dept_code", placeholder="e.g., AIML")
        if st.button("Add Department", key="btn_acad_add_dept", type="primary", use_container_width=True):
            try:
                repo.create_department(auth_ctx, d_name, department_code=d_code)
                st.success(f"Department '{d_name.strip()}' saved.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        depts_df = repo.list_departments_df(auth_ctx)
        if not depts_df.empty:
            for _, r in depts_df.iterrows():
                did = int(r["department_id"])
                st_lbl = r.get("status", "active")
                code_txt = f" (`{r['department_code']}`)" if r.get("department_code") else ""
                st.markdown(f"**{r['department_name']}**{code_txt} &bull; {status_pill_html(st_lbl)}", unsafe_allow_html=True)
                with st.expander(f"Edit — {r['department_name']}", expanded=False):
                    ed1, ed2, ed3 = st.columns([2.0, 1.0, 1.0])
                    n_dn = ed1.text_input("Name", value=r["department_name"], key=f"ed_dn_{did}")
                    n_dc = ed2.text_input("Code", value=r.get("department_code", ""), key=f"ed_dc_{did}")
                    n_ds = ed3.selectbox("Status", ["active", "inactive"], index=0 if st_lbl == "active" else 1, key=f"ed_ds_{did}")
                    if st.button("Save Department", key=f"btn_ed_d_{did}", type="secondary"):
                        ok, msg = repo.update_department(auth_ctx, did, n_dn, department_code=n_dc, status=n_ds)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
        else:
            st.markdown('<p class="card-subtext">No departments configured yet.</p>', unsafe_allow_html=True)


def _render_courses_card(auth_ctx):
    """Render Create & Manage Courses card with program duration & total semesters."""
    with st.container(border=True):
        render_html('<div class="card-heading">Create &amp; Manage Courses &amp; Programs</div>')
        depts_df = repo.list_departments_df(auth_ctx)
        active_depts = depts_df[depts_df["status"] == "active"] if not depts_df.empty else pd.DataFrame()
        if active_depts.empty:
            st.info("Create an active Department under 'Department Management' first.")
        else:
            dept_opts = {r["department_name"]: int(r["department_id"]) for _, r in active_depts.iterrows()}
            sel_dept = st.selectbox("Department", list(dept_opts.keys()), key="acad_course_dept")
            c_name = st.text_input("Program / Course Name", key="acad_course_name", placeholder="e.g., B.Tech CSE-AIML")
            d_c1, d_c2 = st.columns(2)
            dur_y = d_c1.number_input("Duration (Years)", min_value=1, max_value=8, value=4, step=1, key="acad_course_dur")
            tot_s = d_c2.number_input("Total Semesters", min_value=1, max_value=16, value=8, step=1, key="acad_course_sems")
            if st.button("Add Course / Program", key="btn_acad_add_course", type="primary", use_container_width=True):
                try:
                    repo.create_course(auth_ctx, dept_opts[sel_dept], c_name, duration_years=int(dur_y), total_semesters=int(tot_s))
                    st.success(f"Course '{c_name.strip()}' ({int(dur_y)} yrs / {int(tot_s)} sems) saved under {sel_dept}.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        courses_df = repo.list_courses_df(auth_ctx)
        if not courses_df.empty:
            st.markdown("---")
            for _, r in courses_df.iterrows():
                cid = int(r["course_id"])
                c_st = r.get("status", "active")
                dur_val = int(r.get("duration_years", 4) or 4)
                sem_val = int(r.get("total_semesters", 8) or 8)
                st.markdown(
                    f"**{r['course_name']}** ({r['department_name']}) &bull; {dur_val} Yr(s) / {sem_val} Sem(s) &bull; {status_pill_html(c_st)}",
                    unsafe_allow_html=True,
                )
                with st.expander(f"Edit — {r['course_name']}", expanded=False):
                    ec1, ec2, ec3, ec4 = st.columns([1.8, 0.9, 0.9, 1.0])
                    n_cn = ec1.text_input("Course Name", value=r["course_name"], key=f"ed_cn_{cid}")
                    n_cd = ec2.number_input("Years", min_value=1, max_value=8, value=dur_val, step=1, key=f"ed_cd_{cid}")
                    n_ct = ec3.number_input("Sems", min_value=1, max_value=16, value=sem_val, step=1, key=f"ed_ct_{cid}")
                    n_cs = ec4.selectbox("Status", ["active", "inactive"], index=0 if c_st == "active" else 1, key=f"ed_cs_{cid}")
                    if st.button("Save Course", key=f"btn_ed_c_{cid}", type="secondary"):
                        ok, msg = repo.update_course(
                            auth_ctx, cid, n_cn, duration_years=int(n_cd), total_semesters=int(n_ct), status=n_cs
                        )
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)


def _render_sessions_management(auth_ctx):
    """Render Academic Year & Sessions management with single designated Current Active Session."""
    sc1, sc2 = st.columns([1.0, 1.4], gap="large")
    with sc1:
        with st.container(border=True):
            render_html('<div class="card-heading">Create Academic Year &amp; Session</div>')
            s_ay = st.text_input("Academic Year", key="acad_sess_ay", placeholder="e.g., 2026-27")
            s_name = st.text_input("Session Label", key="acad_sess_name", placeholder="e.g., 2026-27")
            s_start = st.text_input("Start Date (YYYY-MM-DD, optional)", key="acad_sess_start", placeholder="2026-07-01")
            s_end = st.text_input("End Date (YYYY-MM-DD, optional)", key="acad_sess_end", placeholder="2027-06-30")
            s_cur = st.checkbox("Designate as Current Active Academic Session", value=False, key="acad_sess_is_cur")
            if st.button("Add Academic Session", key="btn_acad_add_sess", type="primary", use_container_width=True):
                try:
                    repo.create_academic_session(
                        auth_ctx,
                        s_name,
                        start_date=s_start or None,
                        end_date=s_end or None,
                        academic_year=s_ay or s_name,
                        is_current=s_cur,
                    )
                    st.success(f"Academic session '{s_name.strip()}' saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with sc2:
        with st.container(border=True):
            render_html('<div class="card-heading">Registered Academic Sessions</div>')
            sess_df = repo.list_academic_sessions_df(auth_ctx)
            if sess_df.empty:
                st.markdown('<p class="card-subtext">No academic sessions created yet.</p>', unsafe_allow_html=True)
            else:
                for _, r in sess_df.iterrows():
                    sid = int(r["session_id"])
                    s_st = r.get("status", "active")
                    is_cur = bool(r.get("is_current", False))
                    ay_lbl = str(r.get("academic_year") or r["session_name"])
                    dates = f" ({r['start_date']} to {r['end_date']})" if r["start_date"] or r["end_date"] else ""
                    cur_badge = ' &bull; <span class="chip-sm chip-good">Current Active</span>' if is_cur else ""
                    sr1, sr2 = st.columns([3.0, 1.1])
                    sr1.markdown(
                        f"**{r['session_name']}** <span style='color:#64748B; font-size:12px;'>[AY: {ay_lbl}]{dates}</span> &bull; {status_pill_html(s_st)}{cur_badge}",
                        unsafe_allow_html=True,
                    )
                    if not is_cur:
                        if sr2.button("Set Current", key=f"btn_cur_s_{sid}", type="secondary", use_container_width=True):
                            ok_c, msg_c = repo.set_current_academic_session(auth_ctx, sid)
                            if ok_c:
                                st.success(msg_c)
                                st.rerun()
                            else:
                                st.error(msg_c)
                    else:
                        sr2.caption("Active Primary")

                    with st.expander(f"Edit — {r['session_name']}", expanded=False):
                        es1, es2, es3, es4, es5 = st.columns([1.2, 1.1, 1.0, 1.0, 0.9])
                        n_sn = es1.text_input("Session", value=r["session_name"], key=f"ed_sn_{sid}")
                        n_ay = es2.text_input("Academic Year", value=ay_lbl, key=f"ed_say_{sid}")
                        n_st = es3.text_input("Start", value=r["start_date"], key=f"ed_sst_{sid}")
                        n_en = es4.text_input("End", value=r["end_date"], key=f"ed_sen_{sid}")
                        n_ss = es5.selectbox("Status", ["active", "inactive"], index=0 if s_st == "active" else 1, key=f"ed_ss_{sid}")
                        if st.button("Save Session", key=f"btn_ed_s_{sid}", type="secondary"):
                            ok, msg = repo.update_academic_session(
                                auth_ctx,
                                sid,
                                n_sn,
                                start_date=n_st or None,
                                end_date=n_en or None,
                                status=n_ss,
                                academic_year=n_ay,
                            )
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)


def _render_semester_configuration_tab(auth_ctx):
    """Render Semester Configuration tab (session-scoped semester numbers, term types, start/end dates & status)."""
    sess_df = repo.list_academic_sessions_df(auth_ctx)
    courses_df = repo.list_courses_df(auth_ctx)
    if sess_df.empty:
        st.info("Create at least one Academic Session under 'Academic Year & Sessions' first.")
        return

    sess_opts = {r["session_name"]: int(r["session_id"]) for _, r in sess_df.iterrows()}
    crs_opts = {"All Programs (College-Wide)": None}
    if not courses_df.empty:
        for _, cr in courses_df.iterrows():
            crs_opts[f"{cr['course_name']} ({cr['department_name']})"] = int(cr["course_id"])

    c_l, c_r = st.columns([1.0, 1.4], gap="large")
    with c_l:
        with st.container(border=True):
            render_html('<div class="card-heading">Configure Semester</div>')
            sel_s = st.selectbox("Academic Session", list(sess_opts.keys()), key="sem_cfg_sess")
            sel_c = st.selectbox("Program Scope", list(crs_opts.keys()), key="sem_cfg_crs")
            s1, s2, s3 = st.columns([0.9, 1.2, 0.9])
            sem_num = s1.number_input("Sem #", min_value=1, max_value=16, value=5, step=1, key="sem_cfg_num")
            sem_nm = s2.text_input("Semester Label", key="sem_cfg_nm", placeholder="e.g., 5th / Sem V")
            term_t = s3.selectbox("Term", ["Odd", "Even", "Summer", "Annual"], key="sem_cfg_term")
            d1, d2, d3 = st.columns(3)
            st_dt = d1.text_input("Start (YYYY-MM-DD)", key="sem_cfg_start", placeholder="2026-07-15")
            en_dt = d2.text_input("End (YYYY-MM-DD)", key="sem_cfg_end", placeholder="2026-12-15")
            sem_st = d3.selectbox("Status", ["active", "upcoming", "completed", "inactive"], key="sem_cfg_st")
            if st.button("Save Semester Config", key="btn_save_sem_cfg", type="primary", use_container_width=True):
                try:
                    repo.create_semester_config(
                        auth_ctx,
                        sess_opts[sel_s],
                        int(sem_num),
                        sem_nm,
                        term_type=term_t,
                        course_id=crs_opts[sel_c],
                        start_date=st_dt or None,
                        end_date=en_dt or None,
                        status=sem_st,
                    )
                    st.success(f"Semester '{sem_nm.strip()}' configured.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with c_r:
        with st.container(border=True):
            render_html('<div class="card-heading">Configured Semesters</div>')
            f_sess = st.selectbox("Filter by Session", ["All Sessions"] + list(sess_opts.keys()), key="sem_cfg_f_sess")
            sid_f = None if f_sess == "All Sessions" else sess_opts[f_sess]
            sem_df = repo.list_semester_configs_df(auth_ctx, session_id=sid_f)
            if sem_df.empty:
                st.info("No semester schedules configured yet for the selected session.")
            else:
                for _, sr in sem_df.iterrows():
                    scid = int(sr["semester_config_id"])
                    dates_txt = f" | {sr['start_date']} to {sr['end_date']}" if sr["start_date"] or sr["end_date"] else ""
                    st.markdown(
                        f"**{sr['semester_name']}** (#{int(sr['semester_number'])} &middot; {sr['term_type']}) — {sr['session_name']} [{sr['course_name']}]{dates_txt} &bull; {status_pill_html(sr['status'])}",
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"Edit — {sr['semester_name']} ({sr['session_name']})", expanded=False):
                        e1, e2, e3 = st.columns(3)
                        ed_nm = e1.text_input("Label", value=sr["semester_name"], key=f"ed_sm_nm_{scid}")
                        ed_no = e2.number_input("Sem #", min_value=1, max_value=16, value=int(sr["semester_number"]), key=f"ed_sm_no_{scid}")
                        ed_tt = e3.selectbox("Term", ["Odd", "Even", "Summer", "Annual"], index=["Odd", "Even", "Summer", "Annual"].index(sr["term_type"]) if sr["term_type"] in ("Odd", "Even", "Summer", "Annual") else 0, key=f"ed_sm_tt_{scid}")
                        e4, e5, e6 = st.columns(3)
                        ed_sd = e4.text_input("Start", value=sr["start_date"], key=f"ed_sm_sd_{scid}")
                        ed_ed = e5.text_input("End", value=sr["end_date"], key=f"ed_sm_ed_{scid}")
                        st_opts = ["active", "upcoming", "completed", "inactive"]
                        ed_st = e6.selectbox("Status", st_opts, index=st_opts.index(sr["status"]) if sr["status"] in st_opts else 0, key=f"ed_sm_st_{scid}")
                        if st.button("Update Semester", key=f"btn_ed_sm_{scid}", type="secondary"):
                            ok_sm, msg_sm = repo.update_semester_config(
                                auth_ctx,
                                scid,
                                ed_nm,
                                semester_number=int(ed_no),
                                term_type=ed_tt,
                                start_date=ed_sd or None,
                                end_date=ed_ed or None,
                                status=ed_st,
                            )
                            if ok_sm:
                                st.success(msg_sm)
                                st.rerun()
                            else:
                                st.error(msg_sm)


def _render_examination_configuration_tab(auth_ctx):
    """Render Principal-defined Examination & Assessment Policy Configuration (non-retroactive)."""
    sess_df = repo.list_academic_sessions_df(auth_ctx)
    courses_df = repo.list_courses_df(auth_ctx)
    if sess_df.empty:
        st.info("Create at least one Academic Session under 'Academic Year & Sessions' first.")
        return

    render_html(
        '<div class="info-strip">Policies configured here govern active and upcoming sessions without modifying historical saved student scores, evaluations, or prior prediction logs.</div>'
    )
    sess_opts = {r["session_name"]: int(r["session_id"]) for _, r in sess_df.iterrows()}
    crs_opts = {"All Programs (College-Wide)": None}
    if not courses_df.empty:
        for _, cr in courses_df.iterrows():
            crs_opts[f"{cr['course_name']} ({cr['department_name']})"] = int(cr["course_id"])

    c_l, c_r = st.columns([1.0, 1.45], gap="large")
    with c_l:
        with st.container(border=True):
            render_html('<div class="card-heading">Define Examination Policy</div>')
            sel_s = st.selectbox("Academic Session", list(sess_opts.keys()), key="ex_pol_sess")
            sel_c = st.selectbox("Program Scope", list(crs_opts.keys()), key="ex_pol_crs")
            ex_type = st.text_input("Examination Type", key="ex_pol_type", placeholder="e.g., Mid-Semester I / Internal Assessment / End-Sem Theory")
            ex_struct = st.text_input("Internal Assessment Structure", key="ex_pol_struct", placeholder="e.g., Written Test + Assignment + Attendance")
            m1, m2, m3 = st.columns(3)
            max_m = m1.number_input("Max Marks", min_value=1.0, max_value=500.0, value=100.0, step=5.0, key="ex_pol_max")
            pass_m = m2.number_input("Passing Marks", min_value=0.0, max_value=500.0, value=35.0, step=1.0, key="ex_pol_pass")
            wt_p = m3.number_input("Weightage (%)", min_value=0.0, max_value=100.0, value=20.0, step=5.0, key="ex_pol_wt")
            eff_dt = st.text_input("Effective From (YYYY-MM-DD, optional)", key="ex_pol_eff", placeholder="2026-08-01")
            ex_notes = st.text_area("Academic Assessment Policy Rules", key="ex_pol_notes", height=72, placeholder="Attendance eligibility, best-of-two rules, or grading policy notes")
            if st.button("Save Examination Policy", key="btn_save_ex_pol", type="primary", use_container_width=True):
                try:
                    repo.create_exam_policy(
                        auth_ctx,
                        sess_opts[sel_s],
                        ex_type,
                        max_marks=float(max_m),
                        passing_marks=float(pass_m),
                        weightage_pct=float(wt_p),
                        assessment_structure=ex_struct,
                        policy_notes=ex_notes,
                        effective_from=eff_dt or None,
                        course_id=crs_opts[sel_c],
                    )
                    st.success(f"Examination policy '{ex_type.strip()}' saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with c_r:
        with st.container(border=True):
            render_html('<div class="card-heading">Institutional Examination Policies</div>')
            f_sess = st.selectbox("Filter by Session", ["All Sessions"] + list(sess_opts.keys()), key="ex_pol_f_sess")
            sid_f = None if f_sess == "All Sessions" else sess_opts[f_sess]
            pol_df = repo.list_exam_policies_df(auth_ctx, session_id=sid_f)
            if pol_df.empty:
                st.info("No examination policies configured yet. Add an examination type and passing criteria on the left.")
            else:
                for _, pr in pol_df.iterrows():
                    pid = int(pr["exam_policy_id"])
                    st.markdown(
                        f"**{pr['exam_type']}** ({pr['session_name']} &middot; {pr['course_name']}) &bull; "
                        f"Max `{pr['max_marks']:.0f}` / Pass `{pr['passing_marks']:.0f}` / Weight `{pr['weightage_pct']:.0f}%` &bull; {status_pill_html(pr['status'])}",
                        unsafe_allow_html=True,
                    )
                    if pr["assessment_structure"] or pr["policy_notes"]:
                        st.caption(f"Structure: {pr['assessment_structure'] or '—'} | Policy: {pr['policy_notes'] or '—'}")
                    with st.expander(f"Edit — {pr['exam_type']} ({pr['session_name']})", expanded=False):
                        ep1, ep2, ep3 = st.columns([1.6, 1.0, 1.0])
                        ed_tp = ep1.text_input("Exam Type", value=pr["exam_type"], key=f"ed_ep_tp_{pid}")
                        ed_st = ep2.selectbox("Status", ["active", "inactive"], index=0 if pr["status"] == "active" else 1, key=f"ed_ep_st_{pid}")
                        ed_ef = ep3.text_input("Effective From", value=pr["effective_from"], key=f"ed_ep_ef_{pid}")
                        em1, em2, em3 = st.columns(3)
                        ed_mx = em1.number_input("Max Marks", min_value=1.0, max_value=500.0, value=float(pr["max_marks"]), step=5.0, key=f"ed_ep_mx_{pid}")
                        ed_pm = em2.number_input("Passing Marks", min_value=0.0, max_value=500.0, value=float(pr["passing_marks"]), step=1.0, key=f"ed_ep_pm_{pid}")
                        ed_wt = em3.number_input("Weightage %", min_value=0.0, max_value=100.0, value=float(pr["weightage_pct"]), step=5.0, key=f"ed_ep_wt_{pid}")
                        ed_as = st.text_input("Assessment Structure", value=pr["assessment_structure"], key=f"ed_ep_as_{pid}")
                        ed_nt = st.text_area("Policy Notes", value=pr["policy_notes"], key=f"ed_ep_nt_{pid}", height=60)
                        if st.button("Update Policy", key=f"btn_ed_ep_{pid}", type="secondary"):
                            ok_p, msg_p = repo.update_exam_policy(
                                auth_ctx,
                                pid,
                                ed_tp,
                                max_marks=float(ed_mx),
                                passing_marks=float(ed_pm),
                                weightage_pct=float(ed_wt),
                                assessment_structure=ed_as,
                                policy_notes=ed_nt,
                                effective_from=ed_ef or None,
                                status=ed_st,
                            )
                            if ok_p:
                                st.success(msg_p)
                                st.rerun()
                            else:
                                st.error(msg_p)


def _render_academic_calendar_tab(auth_ctx):
    """Render Academic Calendar & Examination Schedule tab."""
    sess_df = repo.list_academic_sessions_df(auth_ctx)
    courses_df = repo.list_courses_df(auth_ctx)
    if sess_df.empty:
        st.info("Create at least one Academic Session under 'Academic Year & Sessions' first.")
        return

    sess_opts = {r["session_name"]: int(r["session_id"]) for _, r in sess_df.iterrows()}
    crs_opts = {"All Courses (College-Wide)": None}
    if not courses_df.empty:
        for _, cr in courses_df.iterrows():
            crs_opts[f"{cr['course_name']} ({cr['department_name']})"] = int(cr["course_id"])
    cats = ["Exam Schedule", "Academic Event", "Submission Deadline", "Term Milestone", "Holiday"]

    c_l, c_r = st.columns([1.0, 1.45], gap="large")
    with c_l:
        with st.container(border=True):
            render_html('<div class="card-heading">Add Calendar Event / Exam Schedule</div>')
            sel_s = st.selectbox("Academic Session", list(sess_opts.keys()), key="cal_ev_sess")
            sel_c = st.selectbox("Course Scope", list(crs_opts.keys()), key="cal_ev_crs")
            ev_cat = st.selectbox("Category", cats, key="cal_ev_cat")
            ev_title = st.text_input("Event Title", key="cal_ev_title", placeholder="e.g., Mid-Semester I Examination Window")
            ev_sem = st.text_input("Semester (optional)", key="cal_ev_sem", placeholder="e.g., 5th or All Semesters")
            d1, d2 = st.columns(2)
            ev_sd = d1.text_input("Start Date (YYYY-MM-DD)", key="cal_ev_start", placeholder="2026-09-15")
            ev_ed = d2.text_input("End Date (YYYY-MM-DD, optional)", key="cal_ev_end", placeholder="2026-09-22")
            ev_desc = st.text_area("Details / Deadlines", key="cal_ev_desc", height=70, placeholder="Exam guidelines, room notice, or submission deadline details")
            if st.button("Add to Academic Calendar", key="btn_save_cal_ev", type="primary", use_container_width=True):
                try:
                    repo.create_calendar_event(
                        auth_ctx,
                        sess_opts[sel_s],
                        ev_title,
                        ev_cat,
                        start_date=ev_sd,
                        end_date=ev_ed or None,
                        course_id=crs_opts[sel_c],
                        semester_name=ev_sem or None,
                        description=ev_desc,
                    )
                    st.success(f"Added calendar event '{ev_title.strip()}'.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with c_r:
        with st.container(border=True):
            render_html('<div class="card-heading">Academic Calendar &amp; Exam Schedules</div>')
            fc1, fc2 = st.columns(2)
            f_sess = fc1.selectbox("Filter Session", ["All Sessions"] + list(sess_opts.keys()), key="cal_f_sess")
            f_cat = fc2.selectbox("Filter Category", ["All Categories"] + cats, key="cal_f_cat")
            sid_f = None if f_sess == "All Sessions" else sess_opts[f_sess]
            cal_df = repo.list_calendar_events_df(auth_ctx, session_id=sid_f)
            if not cal_df.empty and f_cat != "All Categories":
                cal_df = cal_df[cal_df["event_category"] == f_cat]

            if cal_df.empty:
                st.info("No calendar events or exam schedules recorded yet.")
            else:
                for _, er in cal_df.iterrows():
                    evid = int(er["event_id"])
                    dt_span = f"{er['start_date']}" if not er["end_date"] or er["end_date"] == er["start_date"] else f"{er['start_date']} to {er['end_date']}"
                    st.markdown(
                        f"**{er['event_title']}** (`{er['event_category']}`) &bull; {dt_span} &bull; {er['session_name']} [{er['course_name']} / {er['semester_name']}] &bull; {status_pill_html(er['status'])}",
                        unsafe_allow_html=True,
                    )
                    if er["description"]:
                        st.caption(er["description"])
                    with st.expander(f"Edit — {er['event_title']} ({er['start_date']})", expanded=False):
                        ee1, ee2, ee3 = st.columns([1.8, 1.1, 0.9])
                        ed_t = ee1.text_input("Title", value=er["event_title"], key=f"ed_ev_t_{evid}")
                        ed_c = ee2.selectbox("Category", cats, index=cats.index(er["event_category"]) if er["event_category"] in cats else 0, key=f"ed_ev_c_{evid}")
                        ev_st_opts = ["scheduled", "completed", "cancelled"]
                        ed_st = ee3.selectbox("Status", ev_st_opts, index=ev_st_opts.index(er["status"]) if er["status"] in ev_st_opts else 0, key=f"ed_ev_st_{evid}")
                        ed1, ed2 = st.columns(2)
                        ed_sd = ed1.text_input("Start Date", value=er["start_date"], key=f"ed_ev_sd_{evid}")
                        ed_ed = ed2.text_input("End Date", value=er["end_date"], key=f"ed_ev_ed_{evid}")
                        ed_ds = st.text_area("Details", value=er["description"], key=f"ed_ev_ds_{evid}", height=60)
                        if st.button("Update Event", key=f"btn_ed_ev_{evid}", type="secondary"):
                            ok_e, msg_e = repo.update_calendar_event(
                                auth_ctx,
                                evid,
                                ed_t,
                                ed_c,
                                start_date=ed_sd,
                                end_date=ed_ed or None,
                                description=ed_ds,
                                status=ed_st,
                            )
                            if ok_e:
                                st.success(msg_e)
                                st.rerun()
                            else:
                                st.error(msg_e)


def render_academic_setup_tab(user: dict, auth_ctx, database, focused_mode: bool = False):
    """Principal UI for Academic Configuration. When focused_mode=True, renders the 5 approved Academic Configuration tabs."""
    if focused_mode:
        st.markdown('<div class="page-title">Academic Configuration</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Configure SISTec-R academic years, active sessions, courses &amp; durations, semesters, examination policies, and academic calendar schedules.</div>',
            unsafe_allow_html=True,
        )
        t_sess, t_crs, t_sem, t_exam, t_cal = st.tabs([
            "Academic Year & Sessions",
            "Courses & Programs",
            "Semester Configuration",
            "Examination Configuration",
            "Academic Calendar",
        ])
        with t_sess:
            _render_sessions_management(auth_ctx)
        with t_crs:
            _render_courses_card(auth_ctx)
        with t_sem:
            _render_semester_configuration_tab(auth_ctx)
        with t_exam:
            _render_examination_configuration_tab(auth_ctx)
        with t_cal:
            _render_academic_calendar_tab(auth_ctx)
        return

    st.markdown('<div class="page-title">Academic structure, student roster &amp; assignments</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Configure SISTec-R departments, courses, sessions, classes, subjects, student master enrollment, and faculty assignments.</div>',
        unsafe_allow_html=True,
    )
    t1, t2, t3, t_stu, t4 = st.tabs([
        "Departments & Courses",
        "Academic Sessions",
        "Classes & Subjects",
        "Student Management",
        "Assign Faculty",
    ])

    with t1:
        dc1, dc2 = st.columns(2, gap="large")
        with dc1:
            _render_departments_card(auth_ctx)
        with dc2:
            _render_courses_card(auth_ctx)

    with t2:
        _render_sessions_management(auth_ctx)

    if t3 is not None:
        with t3:
            courses_df = repo.list_courses_df(auth_ctx)
            sess_df = repo.list_academic_sessions_df(auth_ctx)
            if courses_df.empty or sess_df.empty:
                st.info("Create at least one Course and one Academic Session before adding Classes and Subjects.")
            else:
                cs1, cs2 = st.columns(2, gap="large")
                course_opts = {f"{r['course_name']} ({r['department_name']})": int(r["course_id"]) for _, r in courses_df.iterrows()}
                sess_opts = {r["session_name"]: int(r["session_id"]) for _, r in sess_df.iterrows()}

                with cs1:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Create Class &amp; Section</div>')
                        sel_c = st.selectbox("Course", list(course_opts.keys()), key="acad_cls_course")
                        sel_s = st.selectbox("Academic Session", list(sess_opts.keys()), key="acad_cls_sess")
                        c_sem = st.text_input("Semester", key="acad_cls_sem", placeholder="e.g., 5th")
                        c_sec = st.text_input("Section", value="A", key="acad_cls_sec", placeholder="e.g., A")
                        c_lbl = st.text_input("Class Display Name (optional)", key="acad_cls_name", placeholder="e.g., CSE-AIML 5th Sec-A")
                        if st.button("Create Class", key="btn_acad_add_cls", type="primary", use_container_width=True):
                            try:
                                if not c_sem.strip():
                                    st.error("Semester is required.")
                                else:
                                    repo.create_class_group(
                                        auth_ctx,
                                        course_opts[sel_c],
                                        c_sem,
                                        c_sec,
                                        sess_opts[sel_s],
                                        class_name=c_lbl.strip() or None,
                                    )
                                    st.success("Class saved.")
                                    st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                with cs2:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Create Subject</div>')
                        sel_sc = st.selectbox("Course", list(course_opts.keys()), key="acad_subj_course")
                        sub_sem = st.text_input("Semester", key="acad_subj_sem", placeholder="e.g., 5th")
                        sub_name = st.text_input("Subject Name", key="acad_subj_name", placeholder="e.g., Machine Learning")
                        sub_code = st.text_input("Subject Code", key="acad_subj_code", placeholder="e.g., AL-501")
                        if st.button("Create Subject", key="btn_acad_add_subj", type="primary", use_container_width=True):
                            try:
                                if not sub_sem.strip() or not sub_name.strip():
                                    st.error("Semester and Subject Name are required.")
                                else:
                                    repo.create_subject(
                                        auth_ctx,
                                        course_opts[sel_sc],
                                        sub_sem,
                                        sub_name,
                                        sub_code,
                                    )
                                    st.success("Subject saved.")
                                    st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                classes_df = repo.list_class_groups_df(auth_ctx)
                subjects_df = repo.list_subjects_df(auth_ctx)
                dl1, dl2 = st.columns(2, gap="large")
                with dl1:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Registered Classes</div>')
                        if classes_df.empty:
                            st.markdown('<p class="card-subtext">No classes created yet.</p>', unsafe_allow_html=True)
                        else:
                            for _, r in classes_df.iterrows():
                                clid = int(r["class_id"])
                                cl_st = r.get("status", "active")
                                st.markdown(f"**{r['class_name']}** ({r['course_name']}, {r['semester']} Sec-{r['section']}, {r['session_name']}) &bull; {status_pill_html(cl_st)}", unsafe_allow_html=True)
                                with st.expander(f"Edit — {r['class_name']}", expanded=False):
                                    ec1, ec2, ec3, ec4 = st.columns([1.8, 0.9, 0.8, 1.0])
                                    n_cln = ec1.text_input("Display Name", value=r["class_name"], key=f"ed_cln_{clid}")
                                    n_clsem = ec2.text_input("Sem", value=r["semester"], key=f"ed_clsem_{clid}")
                                    n_clsec = ec3.text_input("Sec", value=r["section"], key=f"ed_clsec_{clid}")
                                    n_clst = ec4.selectbox("Status", ["active", "inactive"], index=0 if cl_st == "active" else 1, key=f"ed_clst_{clid}")
                                    if st.button("Save Class", key=f"btn_ed_cl_{clid}", type="secondary"):
                                        ok, msg = repo.update_class_group(auth_ctx, clid, n_cln, semester=n_clsem, section=n_clsec, status=n_clst)
                                        if ok:
                                            st.success(msg)
                                            st.rerun()
                                        else:
                                            st.error(msg)
                with dl2:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Registered Subjects</div>')
                        if subjects_df.empty:
                            st.markdown('<p class="card-subtext">No subjects created yet.</p>', unsafe_allow_html=True)
                        else:
                            for _, r in subjects_df.iterrows():
                                sbid = int(r["subject_id"])
                                sb_st = r.get("status", "active")
                                st.markdown(f"`{r['subject_code']}` **{r['subject_name']}** ({r['course_name']}, {r['semester']}) &bull; {status_pill_html(sb_st)}", unsafe_allow_html=True)
                                with st.expander(f"Edit — {r['subject_code']}", expanded=False):
                                    es1, es2, es3, es4 = st.columns([1.8, 1.0, 0.8, 1.0])
                                    n_sbn = es1.text_input("Name", value=r["subject_name"], key=f"ed_sbn_{sbid}")
                                    n_sbc = es2.text_input("Code", value=r["subject_code"], key=f"ed_sbc_{sbid}")
                                    n_sbs = es3.text_input("Sem", value=r["semester"], key=f"ed_sbs_{sbid}")
                                    n_sbst = es4.selectbox("Status", ["active", "inactive"], index=0 if sb_st == "active" else 1, key=f"ed_sbst_{sbid}")
                                    if st.button("Save Subject", key=f"btn_ed_sb_{sbid}", type="secondary"):
                                        ok, msg = repo.update_subject(auth_ctx, sbid, n_sbn, subject_code=n_sbc, semester=n_sbs, status=n_sbst)
                                        if ok:
                                            st.success(msg)
                                            st.rerun()
                                        else:
                                            st.error(msg)

    if t_stu is not None:
        with t_stu:
            classes_df = repo.list_class_groups_df(auth_ctx)
            depts_df = repo.list_departments_df(auth_ctx)
            if classes_df.empty:
                st.info("Create at least one Class & Section under 'Classes & Subjects' before adding Students.")
            else:
                cls_map = {f"{r['class_name']} ({r['department_name']}, {r['session_name']})": int(r["class_id"]) for _, r in classes_df.iterrows()}
                st_c1, st_c2 = st.columns(2, gap="large")
                with st_c1:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Enroll Single Student</div>')
                        sel_st_cls = st.selectbox("Target Class & Section", list(cls_map.keys()), key="stu_add_cls")
                        st_code = st.text_input("Enrollment / Roll Number", key="stu_add_code", placeholder="e.g., 0191AL231042 (auto-anonymised)")
                        st_name = st.text_input("Student Full Name", key="stu_add_name", placeholder="e.g., Rohan Verma")
                        if st.button("Add Student to Roster", key="btn_stu_add", type="primary", use_container_width=True):
                            try:
                                saved = repo.create_or_update_student(auth_ctx, cls_map[sel_st_cls], st_code, st_name)
                                st.success(f"Enrolled {saved['student_name']} ({saved['student_code']}).")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                with st_c2:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Bulk Import Student Roster (CSV / Excel)</div>')
                        render_html('<div class="card-subtext">Upload a sheet with columns <code>Student_ID</code> (or Roll No) and optional <code>Student_Name</code>.</div>')
                        sel_bulk_cls = st.selectbox("Target Class for Bulk Import", list(cls_map.keys()), key="stu_bulk_cls")
                        bulk_f = st.file_uploader("Upload Student Roster", type=["csv", "xlsx", "xls"], key="stu_bulk_file")
                        if bulk_f is not None and st.button("Import Roster", key="btn_stu_bulk_imp", type="primary", use_container_width=True):
                            try:
                                raw_df = pd.read_csv(bulk_f) if bulk_f.name.lower().endswith(".csv") else pd.read_excel(bulk_f, engine="openpyxl")
                                res = repo.bulk_import_student_roster(auth_ctx, cls_map[sel_bulk_cls], raw_df)
                                if res["errors"]:
                                    st.warning(f"Imported {res['inserted']} new, updated {res['updated']}; skipped {len(res['errors'])} rows.")
                                else:
                                    st.success(f"Imported {res['inserted']} new and updated {res['updated']} student records.")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not import roster: {exc}")

                with st.container(border=True):
                    render_html('<div class="card-heading">Student Master Directory</div>')
                    fc1, fc2, fc3, fc4 = st.columns(4)
                    d_opts = {"All Departments": None, **{r["department_name"]: int(r["department_id"]) for _, r in depts_df.iterrows()}}
                    sel_d_f = fc1.selectbox("Department", list(d_opts.keys()), key="stu_f_dept")
                    c_opts_f = {"All Classes": None, **cls_map}
                    sel_c_f = fc2.selectbox("Class", list(c_opts_f.keys()), key="stu_f_cls")
                    sel_st_f = fc3.selectbox("Status", ["All", "active", "inactive"], key="stu_f_stat")
                    q_stu = fc4.text_input("Search Code / Name", key="stu_f_q", placeholder="S-XXXX or name")

                    stu_df = repo.list_students_directory_df(
                        auth_ctx,
                        class_id=c_opts_f[sel_c_f],
                        department_id=d_opts[sel_d_f],
                        status_filter=None if sel_st_f == "All" else sel_st_f,
                        search_query=q_stu,
                    )
                    if stu_df.empty:
                        st.markdown('<p class="card-subtext">No student master records match the current filter.</p>', unsafe_allow_html=True)
                    else:
                        st.caption(f"Showing {len(stu_df)} student master record(s).")
                        for _, sr in stu_df.head(50).iterrows():
                            s_id = int(sr["student_id"])
                            c_a, c_b, c_c, c_d = st.columns([1.8, 2.0, 0.9, 1.0])
                            c_a.markdown(f"**{sr['student_code']}** &mdash; {sr['student_name']}")
                            c_b.write(f"{sr['class_name']} | {sr['department_name']} ({int(sr['record_count'])} records)")
                            c_c.markdown(status_pill_html(sr["status"]), unsafe_allow_html=True)
                            nxt = "inactive" if sr["status"] == "active" else "active"
                            lbl = "Deactivate" if sr["status"] == "active" else "Activate"
                            if c_d.button(lbl, key=f"stu_tog_{s_id}", type="secondary", use_container_width=True):
                                ok, msg = repo.update_student_status(auth_ctx, s_id, nxt)
                                if ok:
                                    st.rerun()
                                else:
                                    st.error(msg)

                            with st.expander(f"Manage — {sr['student_code']} ({sr['student_name']})", expanded=False):
                                m1, m2 = st.columns(2)
                                with m1:
                                    n_name = st.text_input("Update Student Name", value=sr["student_name"], key=f"stu_en_{s_id}")
                                    if st.button("Save Name", key=f"btn_stu_en_{s_id}", type="secondary"):
                                        try:
                                            repo.create_or_update_student(
                                                auth_ctx, int(sr["class_id"]), sr["student_code"], n_name, status=sr["status"], student_id=s_id
                                            )
                                            st.success("Student updated.")
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))
                                with m2:
                                    tgt_cls = st.selectbox("Transfer to Class", list(cls_map.keys()), key=f"stu_tr_{s_id}")
                                    if st.button("Transfer Class", key=f"btn_stu_tr_{s_id}", type="secondary"):
                                        try:
                                            repo.transfer_student_class(auth_ctx, s_id, cls_map[tgt_cls])
                                            st.success("Student transferred.")
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))

                        ex1, ex2, _ = st.columns([1.2, 1.2, 2.4])
                        ex1.download_button(
                            "Export Roster (CSV)",
                            data=stu_df.to_csv(index=False).encode("utf-8"),
                            file_name="sistecr_student_master.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                        ex2.download_button(
                            "Export Roster (Excel)",
                            data=dataframe_to_excel_bytes(stu_df, "Student_Master"),
                            file_name="sistecr_student_master.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        )

    if t4 is not None:
        with t4:
            users_df = database.get_all_users(auth_ctx=auth_ctx)
            active_fac = users_df[(users_df["role"] == "faculty") & (users_df["status"] == "active")] if not users_df.empty else pd.DataFrame()
            classes_df = repo.list_class_groups_df(auth_ctx)
            subjects_df = repo.list_subjects_df(auth_ctx)

            with st.container(border=True):
                render_html('<div class="card-heading">Assign Faculty to Class &amp; Subject</div>')
                if active_fac.empty or classes_df.empty or subjects_df.empty:
                    st.info("Ensure you have at least one Active Faculty account (under 'College & Faculty'), plus Classes and Subjects configured before assigning.")
                else:
                    fac_opts = {f"{r['full_name']} ({r['username']})": int(r["user_id"]) for _, r in active_fac.iterrows()}
                    cls_opts = {
                        f"{r['class_name']} — {r['course_name']} ({r['semester']}, Sec {r['section']}, {r['session_name']})": int(r["class_id"])
                        for _, r in classes_df.iterrows()
                    }
                    subj_opts = {
                        f"{r['subject_name']} [{r['subject_code']}] — {r['course_name']} ({r['semester']})": int(r["subject_id"])
                        for _, r in subjects_df.iterrows()
                    }
                    ac1, ac2, ac3 = st.columns(3)
                    sel_fac = ac1.selectbox("Active Faculty", list(fac_opts.keys()), key="asg_fac")
                    sel_cls = ac2.selectbox("Class & Section", list(cls_opts.keys()), key="asg_cls")
                    sel_sub = ac3.selectbox("Subject", list(subj_opts.keys()), key="asg_sub")
                    if st.button("Assign Faculty", key="btn_assign_fac", type="primary"):
                        try:
                            repo.assign_faculty(auth_ctx, fac_opts[sel_fac], cls_opts[sel_cls], subj_opts[sel_sub])
                            st.success("Faculty assigned to class & subject.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            with st.container(border=True):
                render_html('<div class="card-heading">Current Faculty Assignments</div>')
                asg_df = repo.list_accessible_assignments_df(auth_ctx)
                if asg_df.empty:
                    st.markdown('<p class="card-subtext">No faculty assignments configured yet.</p>', unsafe_allow_html=True)
                else:
                    for _, ar in asg_df.iterrows():
                        aid = int(ar["assignment_id"])
                        fa1, fa2, fa3 = st.columns([2.2, 2.5, 0.9])
                        fa1.markdown(f"**{ar['faculty_name']}** (`{ar['faculty_username']}`) &bull; {status_pill_html(ar['faculty_status'])}", unsafe_allow_html=True)
                        fa2.write(f"{ar['class_name']} | {ar['subject_name']} ({ar['semester']}, {ar['session_name']})")
                        if fa3.button("Revoke", key=f"rev_asg_{aid}", type="secondary", use_container_width=True):
                            repo.revoke_faculty_assignment(auth_ctx, aid)
                            st.rerun()

    render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')
