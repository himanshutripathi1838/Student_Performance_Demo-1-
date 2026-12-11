import pandas as pd
import plotly.express as px
import streamlit as st
from backend import repositories as repo
from ui.shared import render_html, status_pill_html


def render_super_admin_portal(user: dict, auth_ctx, current_tab: str):
    """Render tabs exclusively for Platform Super Admin."""
    if current_tab == "Platform Overview":
        st.markdown('<div class="page-title">Platform overview</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Authorised multi-college platform summary. Cross-college student-level records remain strictly isolated.</div>',
            unsafe_allow_html=True,
        )

        summary = repo.get_platform_summary(auth_ctx)
        agg_df = repo.get_platform_college_aggregates_df(auth_ctx)

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        cards = [
            (k1, "Total Colleges", summary["total_colleges"]),
            (k2, "Active Colleges", summary["active_colleges"]),
            (k3, "Total Faculty", summary["total_faculty"]),
            (k4, "Total Students", summary["total_students"]),
            (k5, "Total Uploads", summary["total_uploads"]),
            (k6, "Total Predictions", summary["total_predictions"]),
        ]
        for col, title, val in cards:
            with col:
                render_html(f'<div class="kpi-card"><div class="kpi-title">{title}</div><div class="kpi-number">{val}</div></div>')

        st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

        if agg_df.empty:
            st.info("No colleges registered yet. Open 'Manage Colleges' to onboard the first college.")
        else:
            c1, c2 = st.columns([1.15, 1.35], gap="large")
            with c1:
                with st.container(border=True):
                    render_html('<div class="card-heading">College-Wise Activity Breakdown</div>')
                    melt_df = agg_df.melt(
                        id_vars=["college_code"],
                        value_vars=["faculty_count", "student_count", "upload_count", "prediction_count"],
                        var_name="Metric",
                        value_name="Count",
                    )
                    label_map = {
                        "faculty_count": "Faculty",
                        "student_count": "Students",
                        "upload_count": "Uploads",
                        "prediction_count": "Predictions",
                    }
                    melt_df["Metric"] = melt_df["Metric"].map(label_map)
                    fig = px.bar(
                        melt_df,
                        x="college_code",
                        y="Count",
                        color="Metric",
                        barmode="group",
                        color_discrete_sequence=["#1B2340", "#0D9488", "#2DD4A0", "#F5B731"],
                        height=280,
                    )
                    fig.update_layout(
                        plot_bgcolor="#FFFFFF",
                        paper_bgcolor="#FFFFFF",
                        margin=dict(l=8, r=8, t=8, b=8),
                        xaxis_title="College Code",
                        yaxis_title="Total",
                        legend_title="",
                    )
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            with c2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Registered Colleges Aggregate Summary</div>')
                    rows_html = ""
                    for _, r in agg_df.iterrows():
                        rows_html += f"""
                        <tr>
                            <td style="font-weight:600;">{r['college_code']}</td>
                            <td>{r['college_name']}</td>
                            <td>{status_pill_html(r['status'])}</td>
                            <td>{r['admin_count']}</td>
                            <td>{r['faculty_count']}</td>
                            <td>{r['student_count']}</td>
                            <td>{r['upload_count']}</td>
                            <td>{r['prediction_count']}</td>
                        </tr>
                        """
                    render_html(
                        f"""
                        <div style="overflow-x:auto;">
                        <table class="custom-table">
                            <thead>
                                <tr><th>Code</th><th>College</th><th>Status</th><th>Admins</th><th>Faculty</th><th>Students</th><th>Uploads</th><th>Predictions</th></tr>
                            </thead>
                            <tbody>{rows_html}</tbody>
                        </table>
                        </div>
                        """
                    )
                    st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
                    st.download_button(
                        "Export Platform Aggregate Summary (CSV)",
                        data=agg_df.to_csv(index=False).encode("utf-8"),
                        file_name="platform_college_summary.csv",
                        mime="text/csv",
                        key="btn_sa_dl_agg_csv",
                    )

    elif current_tab == "Manage Colleges":
        st.markdown('<div class="page-title">Manage colleges & college admins</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Onboard new institutions, approve or deactivate colleges, and provision isolated College Admin accounts.</div>',
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Register New College</div>')
                c_name = st.text_input("College Name", key="sa_new_col_name", placeholder="e.g., Oriental Institute of Technology")
                c_code = st.text_input("Unique College Code", key="sa_new_col_code", placeholder="e.g., OIST-02")
                c_email = st.text_input("Official College Email (optional)", key="sa_new_col_email", placeholder="principal@college.edu")
                c_addr = st.text_input("Address / City (optional)", key="sa_new_col_addr", placeholder="Bhopal, MP")
                c_stat = st.selectbox("Initial Status", ["active", "pending", "inactive"], key="sa_new_col_status")

                if st.button("Register College", key="btn_sa_create_col", type="primary", use_container_width=True):
                    try:
                        created = repo.create_college(auth_ctx, c_name, c_code, email=c_email, address=c_addr, status=c_stat)
                        st.success(f"Registered college '{created['college_name']}' ({created['college_code']}) as {created['status']}.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with col_r:
            with st.container(border=True):
                render_html('<div class="card-heading">Provision College Admin Account</div>')
                colleges_df = repo.list_colleges(auth_ctx)
                if colleges_df.empty:
                    st.info("Register a college first before creating a College Admin.")
                else:
                    col_opts = {
                        f"{r['college_name']} ({r['college_code']}) [{r['status']}]": int(r["college_id"])
                        for _, r in colleges_df.iterrows()
                    }
                    sel_col_lbl = st.selectbox("Select Target College", list(col_opts.keys()), key="sa_adm_target_col")
                    ca_name = st.text_input("Admin Full Name", key="sa_adm_name", placeholder="e.g., Dr. R. Verma")
                    ca_uname = st.text_input("Fixed Username", key="sa_adm_uname", placeholder="e.g., admin_oist")
                    ca_email = st.text_input("Official Email (optional)", key="sa_adm_email", placeholder="admin@college.edu")
                    ca_pwd = st.text_input("Initial Password", type="password", key="sa_adm_pwd", placeholder="Minimum 6 characters")

                    if st.button("Create College Admin", key="btn_sa_create_adm", type="primary", use_container_width=True):
                        try:
                            created_adm = repo.create_college_admin(
                                auth_ctx,
                                col_opts[sel_col_lbl],
                                ca_uname,
                                ca_pwd,
                                ca_name,
                                email=ca_email,
                            )
                            st.success(f"Created College Admin `{created_adm['username']}` for {created_adm['college_name']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_html('<div class="card-heading">College Lifecycle & Approval Controls</div>')
            agg_df = repo.get_platform_college_aggregates_df(auth_ctx)
            if agg_df.empty:
                st.info("No colleges registered yet.")
            else:
                st_filter = st.selectbox("Filter by status", ["All", "active", "pending", "inactive"], key="sa_col_stat_filter")
                view_cols = agg_df if st_filter == "All" else agg_df[agg_df["status"] == st_filter]
                if view_cols.empty:
                    st.info(f"No colleges with status '{st_filter}'.")
                for _, cr in view_cols.iterrows():
                    cid = int(cr["college_id"])
                    rc1, rc2, rc3 = st.columns([2.4, 1.4, 1.2])
                    rc1.markdown(
                        f"**{cr['college_name']}** (`{cr['college_code']}`)<br/>"
                        f"<span style='font-size:12px; color:#64748B;'>{cr['faculty_count']} faculty &bull; {cr['student_count']} students &bull; {cr['upload_count']} uploads</span>",
                        unsafe_allow_html=True,
                    )
                    rc2.markdown(f"Status: {status_pill_html(cr['status'])}", unsafe_allow_html=True)
                    with rc3:
                        new_stat = st.selectbox(
                            "Status",
                            ["active", "pending", "inactive"],
                            index=["active", "pending", "inactive"].index(cr["status"]),
                            key=f"sa_sel_stat_{cid}",
                            label_visibility="collapsed",
                        )
                        if new_stat != cr["status"]:
                            repo.update_college_status(auth_ctx, cid, new_stat)
                            st.success(f"College {cr['college_code']} status updated to {new_stat}.")
                            st.rerun()

                    with st.expander(f"Edit Details — {cr['college_code']}", expanded=False):
                        ec1, ec2, ec3 = st.columns(3)
                        ed_name = ec1.text_input("College Name", value=cr["college_name"], key=f"sa_ed_cname_{cid}")
                        ed_email = ec2.text_input("Email", value=cr["email"], key=f"sa_ed_cemail_{cid}")
                        ed_addr = ec3.text_input("Address", value=cr["address"], key=f"sa_ed_caddr_{cid}")
                        if st.button("Save College Profile", key=f"btn_sa_save_col_{cid}", type="primary"):
                            try:
                                repo.update_college_details(auth_ctx, cid, ed_name, ed_email, ed_addr)
                                st.success("College profile updated.")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

        with st.container(border=True):
            render_html('<div class="card-heading">College Admin Accounts Directory</div>')
            admins_df = repo.list_college_admins_df(auth_ctx)
            if admins_df.empty:
                st.markdown('<p class="card-subtext">No College Admin accounts found.</p>', unsafe_allow_html=True)
            else:
                for _, ar in admins_df.iterrows():
                    aid = int(ar["user_id"])
                    ac1, ac2, ac3 = st.columns([2.2, 1.5, 1.3])
                    ac1.markdown(
                        f"**{ar['full_name']}** (`{ar['username']}`) &bull; {ar['college_name']} ({ar['college_code']})"
                    )
                    ac2.markdown(status_pill_html(ar["status"]), unsafe_allow_html=True)
                    toggle_lbl = "Deactivate" if ar["status"] == "active" else "Activate"
                    next_st = "inactive" if ar["status"] == "active" else "active"
                    if ac3.button(toggle_lbl, key=f"sa_tog_adm_{aid}", type="secondary", use_container_width=True):
                        ok, msg = repo.update_user_status(auth_ctx, aid, next_st)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

                    with st.expander(f"Reset Admin Password — {ar['username']}", expanded=False):
                        rp1, rp2 = st.columns([2.5, 1])
                        npwd = rp1.text_input("New Password", type="password", key=f"sa_rst_adm_{aid}", placeholder="Minimum 6 characters", label_visibility="collapsed")
                        if rp2.button("Update", key=f"btn_sa_rst_adm_{aid}", type="primary", use_container_width=True):
                            ok, msg = repo.update_user_password(auth_ctx, aid, npwd)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)

    elif current_tab == "Platform Activity & Settings":
        st.markdown('<div class="page-title">Platform activity & settings</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Monitor cross-platform administrative audit logs and inspect database configuration.</div>',
            unsafe_allow_html=True,
        )

        health = repo.get_platform_health_info(auth_ctx)
        h1, h2, h3 = st.columns(3)
        with h1:
            render_html(f'<div class="kpi-card"><div class="kpi-title">Active Database Engine</div><div class="kpi-number" style="font-size:22px;">{health["db_dialect"]}</div></div>')
        with h2:
            render_html(f'<div class="kpi-card"><div class="kpi-title">Academic Records Stored</div><div class="kpi-number">{health["academic_records"]}</div></div>')
        with h3:
            render_html(f'<div class="kpi-card"><div class="kpi-title">Registered Model Versions</div><div class="kpi-number">{health["registered_models"]}</div></div>')

        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_html('<div class="card-heading">Platform Audit Logs</div>')
            logs_df = repo.get_audit_logs_df(auth_ctx, limit=250)
            if logs_df.empty:
                st.markdown('<p class="card-subtext">No platform audit entries recorded yet.</p>', unsafe_allow_html=True)
            else:
                fc1, fc2 = st.columns(2)
                col_opts = ["All Colleges"] + sorted(logs_df["college_name"].unique().tolist())
                act_opts = ["All Actions"] + sorted(logs_df["action"].unique().tolist())
                sel_col = fc1.selectbox("Filter by College", col_opts, key="sa_log_col")
                sel_act = fc2.selectbox("Filter by Action", act_opts, key="sa_log_act")

                view_logs = logs_df.copy()
                if sel_col != "All Colleges":
                    view_logs = view_logs[view_logs["college_name"] == sel_col]
                if sel_act != "All Actions":
                    view_logs = view_logs[view_logs["action"] == sel_act]

                rows_html = ""
                for _, lr in view_logs.head(100).iterrows():
                    rows_html += f"""
                    <tr>
                        <td style="font-size:12px; color:#64748B;">{lr['timestamp']}</td>
                        <td>{lr['college_name']}</td>
                        <td style="font-weight:600;">{lr['actor_username']}</td>
                        <td><code>{lr['action']}</code></td>
                        <td style="color:#475569; font-size:12.5px;">{lr['details']}</td>
                    </tr>
                    """
                render_html(
                    f"""
                    <div style="overflow-x:auto;">
                    <table class="custom-table">
                        <thead><tr><th>Timestamp</th><th>College</th><th>Actor</th><th>Action</th><th>Details</th></tr></thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                    </div>
                    """
                )
                st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "Export Platform Audit Logs (CSV)",
                    data=view_logs.to_csv(index=False).encode("utf-8"),
                    file_name="platform_audit_logs.csv",
                    mime="text/csv",
                )

    render_html('<div class="footer-note">Platform Super Admin Console · Tenant student-level PII stays isolated per college.</div>')
