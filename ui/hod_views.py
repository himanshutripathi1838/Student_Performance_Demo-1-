import html
from urllib.parse import quote
import pandas as pd
import plotly.express as px
import streamlit as st
from backend import repositories as repo
from ui import ml_training_views, prediction_views
from ui.shared import chip_html, clear_auth_query_params, dataframe_to_excel_bytes, render_html, sanitize_df_for_spreadsheet, status_pill_html

HOD_SECTIONS = [
    "Department Dashboard",
    "Faculty Management",
    "Class & Subjects",
    "Student Management",
    "Dept Analytics",
    "At-Risk Monitoring",
    "Department Reports",
]

_HOD_SECTION_META = {
    "Department Dashboard": {
        "slug": "dept_dashboard",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>',
    },
    "Faculty Management": {
        "slug": "fac_mgmt",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    },
    "Class & Subjects": {
        "slug": "cls_subj",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    },
    "Student Management": {
        "slug": "stu_mgmt",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    },
    "Dept Analytics": {
        "slug": "dept_analytics",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    },
    "At-Risk Monitoring": {
        "slug": "at_risk",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    },
    "Department Reports": {
        "slug": "dept_reports",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    },
}


def _svg_data_uri(svg_template: str, stroke_color: str) -> str:
    return f"data:image/svg+xml;utf8,{quote(svg_template.replace('CURRENT', stroke_color))}"


def _inject_hod_nav_css(active_section: str):
    icon_rules = []
    for sec in HOD_SECTIONS:
        meta = _HOD_SECTION_META[sec]
        slug = meta["slug"]
        is_active = sec == active_section
        stroke = "#2DD4A0" if is_active else "#475569"
        uri = _svg_data_uri(meta["svg"], stroke)
        if is_active:
            icon_rules.append(
                f"""
                div[class*="st-key-hod_nav_rail"] div[class*="st-key-hnav_{slug}"] button,
                div[class*="st-key-hod_nav_rail"] div[class*="st-key-hnav_{slug}"] button:hover {{
                    background: #1B2340 !important;
                    background-color: #1B2340 !important;
                    color: #FFFFFF !important;
                    border: 1px solid #1B2340 !important;
                    border-left: 4px solid #2DD4A0 !important;
                    box-shadow: 0 3px 8px rgba(27, 35, 64, 0.14) !important;
                }}
                div[class*="st-key-hod_nav_rail"] div[class*="st-key-hnav_{slug}"] button p {{
                    color: #FFFFFF !important;
                }}
                div[class*="st-key-hod_nav_rail"] div[class*="st-key-hnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )
        else:
            icon_rules.append(
                f"""
                div[class*="st-key-hnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )

    css = f"""
    <style>
        div[class*="st-key-hod_nav_rail"] {{
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 14px !important;
            padding: 16px 14px !important;
            box-shadow: 0 4px 14px rgba(27, 35, 64, 0.05) !important;
        }}
        div[class*="st-key-hnav_"] button {{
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
        div[class*="st-key-hnav_"] button p {{
            margin: 0 !important;
            white-space: normal !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
            line-height: 1.25 !important;
        }}
        div[class*="st-key-hnav_"] button:hover {{
            background-color: #EEF1FB !important;
            color: #1B2340 !important;
            border-color: #CBD5E1 !important;
        }}
        div[class*="st-key-hnav_"] button::before {{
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
        div[class*="st-key-hnav_signout"] button {{
            padding: 8px 12px !important;
            justify-content: center !important;
            background-color: #FFF1F2 !important;
            color: #9F1239 !important;
            border: 1px solid #FECDD3 !important;
        }}
        div[class*="st-key-hnav_signout"] button:hover {{
            background-color: #FFE4E6 !important;
            color: #881337 !important;
        }}
        @media (max-width: 960px) {{
            div[class*="st-key-hod_nav_rail"] {{
                padding: 12px !important;
            }}
            div[class*="st-key-hnav_"] button {{
                padding: 8px 10px 8px 34px !important;
                min-height: 36px !important;
                font-size: 12.5px !important;
            }}
        }}
        {"".join(icon_rules)}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_hod_sidebar_nav(user: dict, active_section: str):
    """Render clean 7-section HOD Department Administration left sidebar rail."""
    _inject_hod_nav_css(active_section)
    full_name = html.escape(str(user.get("full_name") or user.get("name") or user.get("username") or "HOD"))
    dept_label = html.escape(str(user.get("department_name") or "Assigned Department"))

    with st.container(border=True, key="hod_nav_rail"):
        render_html(
            f"""
            <div style="padding-bottom:10px; border-bottom:1px solid #E2E8F0; margin-bottom:10px;">
                <div style="font-size:11px; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.06em;">
                    HOD Workspace
                </div>
                <div style="font-size:16px; font-weight:700; color:#1B2340; margin-top:4px;">
                    {full_name}
                </div>
                <div style="display:inline-block; margin-top:6px; background:#EEF1FB; color:#1B2340; font-size:11.5px; font-weight:600; padding:3px 9px; border-radius:999px;">
                    {dept_label}
                </div>
            </div>
            """
        )

        for sec in HOD_SECTIONS:
            slug = _HOD_SECTION_META[sec]["slug"]
            if st.button(sec, key=f"hnav_{slug}", use_container_width=True):
                st.session_state.active_tab = sec
                st.rerun()

        st.markdown("<hr style='margin: 12px 0 10px 0; border-color: #E2E8F0;'/>", unsafe_allow_html=True)
        if st.button("Sign out", key="hnav_signout", use_container_width=True):
            repo.record_logout_event(repo.auth_context_from_user_dict(user))
            st.session_state.user = None
            st.session_state.selected_role = None
            st.session_state.auth_mode = "login"
            st.session_state.pop("selected_class_ds_id", None)
            clear_auth_query_params()
            st.rerun()


def render_hod_portal(user: dict, auth_ctx, current_tab: str, thresholds: dict, database):
    """Render strictly department-scoped 7-section workspace for HOD (Department Administration)."""
    overview = repo.get_hod_portal_overview_data(auth_ctx)
    dept_name = overview["department_name"]
    records_df = overview["records_df"]
    int_df = overview["interventions_df"]

    if current_tab == "Department Dashboard":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Department Dashboard</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="page-subtitle">Department-scoped overview for {html.escape(overview["college_name"])} &mdash; classes, faculty workload, and student standing.</div>',
            unsafe_allow_html=True,
        )

        fac_df = repo.get_college_users_df(auth_ctx)
        cls_df = repo.list_class_groups_df(auth_ctx)
        subj_df = repo.list_subjects_df(auth_ctx)
        stu_df = repo.list_students_directory_df(auth_ctx)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(f'<div class="kpi-card"><div class="kpi-title">Dept Faculty</div><div class="kpi-number">{len(fac_df)}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-card"><div class="kpi-title">Classes / Subjects</div><div class="kpi-number">{len(cls_df)} / {len(subj_df)}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-card"><div class="kpi-title">Master Students</div><div class="kpi-number">{len(stu_df)}</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="kpi-card"><div>{chip_html("Good", small=True)}</div><div class="kpi-number">{overview["good_count"]}</div></div>', unsafe_allow_html=True)
        k5.markdown(f'<div class="kpi-card"><div>{chip_html("At Risk", small=True)}</div><div class="kpi-number">{overview["risk_count"]}</div></div>', unsafe_allow_html=True)

        st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
        if records_df.empty:
            st.info(f"No faculty-uploaded academic records exist yet for department '{dept_name}'.")
        else:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                with st.container(border=True):
                    render_html('<div class="card-heading">Subject-Wise Student Standing</div>')
                    grp = records_df.groupby(["subject_name", "category"]).size().reset_index(name="count")
                    fig = px.bar(
                        grp,
                        x="subject_name",
                        y="count",
                        color="category",
                        barmode="group",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=250,
                    )
                    fig.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Subject", yaxis_title="Students", legend_title="")
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="hod_subj_bar")
            with c2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Class &amp; Section Breakdown</div>')
                    c_grp = records_df.groupby(["class_name", "category"]).size().reset_index(name="count")
                    fig2 = px.bar(
                        c_grp,
                        x="class_name",
                        y="count",
                        color="category",
                        barmode="stack",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=250,
                    )
                    fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Class", yaxis_title="Students", legend_title="")
                    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False}, key="hod_cls_bar")

        with st.expander("HOD Account & Password Security", expanded=False):
            cp = st.text_input("Current Password", type="password", key="hod_sec_cur")
            np1 = st.text_input("New Password (min 8 chars)", type="password", key="hod_sec_new")
            np2 = st.text_input("Confirm New Password", type="password", key="hod_sec_cnf")
            if st.button("Update Password", key="btn_hod_sec_pwd", type="primary"):
                ok, msg = repo.change_own_password(auth_ctx, cp, np1, np2)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    elif current_tab == "Faculty Management":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Faculty Management</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Provision and manage Faculty accounts and subject assignments strictly within your assigned department.</div>',
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns([1.05, 1.4], gap="large")
        with col_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Add Department Faculty Account</div>')
                fn = st.text_input("Full Name", key="hod_fac_name", placeholder="e.g., Prof. Vivek Patel")
                un = st.text_input("Username", key="hod_fac_uname", placeholder="Minimum 3 characters, no spaces")
                em = st.text_input("Email (optional)", key="hod_fac_email", placeholder="faculty@sistecr.ac.in")
                pw = st.text_input("Initial Password", type="password", key="hod_fac_pwd", placeholder="Minimum 6 characters")
                if st.button("Create Faculty Account", key="btn_hod_add_fac", type="primary", use_container_width=True):
                    cu, err = repo.create_college_user(
                        auth_ctx,
                        un,
                        pw,
                        "faculty",
                        fn,
                        email=em,
                        department_id=overview["department_id"],
                    )
                    if err:
                        st.error(err)
                    else:
                        st.success(f"Created Faculty account `{cu['username']}` under {dept_name}.")
                        st.rerun()

        with col_r:
            with st.container(border=True):
                render_html('<div class="card-heading">Department Faculty Directory</div>')
                fac_df = repo.get_college_users_df(auth_ctx)
                if fac_df.empty:
                    st.info(f"No Faculty accounts assigned to {dept_name} yet.")
                else:
                    for _, fr in fac_df.iterrows():
                        f_uid = int(fr["user_id"])
                        c_a, c_b, c_c = st.columns([2.2, 1.0, 1.0])
                        c_a.markdown(f"**{fr['full_name']}** (`{fr['username']}`) &bull; {int(fr['uploaded_classes'])} uploads")
                        c_b.markdown(status_pill_html(fr["status"]), unsafe_allow_html=True)
                        nxt = "inactive" if fr["status"] == "active" else "active"
                        lbl = "Deactivate" if fr["status"] == "active" else "Activate"
                        if c_c.button(lbl, key=f"hod_tog_{f_uid}", type="secondary", use_container_width=True):
                            ok, msg = repo.update_user_status(auth_ctx, f_uid, nxt)
                            if ok:
                                st.rerun()
                            else:
                                st.error(msg)

        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            render_html('<div class="card-heading">Assign Faculty to Department Class &amp; Subject</div>')
            fac_df = repo.get_college_users_df(auth_ctx)
            active_fac = fac_df[fac_df["status"] == "active"] if not fac_df.empty else pd.DataFrame()
            cls_df = repo.list_class_groups_df(auth_ctx)
            subj_df = repo.list_subjects_df(auth_ctx)
            if active_fac.empty or cls_df.empty or subj_df.empty:
                st.info("Ensure active department Faculty, Classes, and Subjects exist before creating assignments.")
            else:
                f_opts = {f"{r['full_name']} ({r['username']})": int(r["user_id"]) for _, r in active_fac.iterrows()}
                c_opts = {f"{r['class_name']} ({r['semester']}, {r['session_name']})": int(r["class_id"]) for _, r in cls_df.iterrows()}
                s_opts = {f"{r['subject_name']} [{r['subject_code']}]": int(r["subject_id"]) for _, r in subj_df.iterrows()}
                a1, a2, a3 = st.columns(3)
                sf = a1.selectbox("Faculty", list(f_opts.keys()), key="hod_asg_f")
                sc = a2.selectbox("Class", list(c_opts.keys()), key="hod_asg_c")
                ss = a3.selectbox("Subject", list(s_opts.keys()), key="hod_asg_s")
                if st.button("Assign Faculty", key="btn_hod_asg", type="primary"):
                    try:
                        repo.assign_faculty(auth_ctx, f_opts[sf], c_opts[sc], s_opts[ss])
                        st.success("Assigned Faculty within department.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

            asg_df = repo.list_accessible_assignments_df(auth_ctx)
            if not asg_df.empty:
                for _, ar in asg_df.iterrows():
                    aid = int(ar["assignment_id"])
                    r1, r2, r3 = st.columns([2.2, 2.5, 0.9])
                    r1.markdown(f"**{ar['faculty_name']}** (`{ar['faculty_username']}`)")
                    r2.write(f"{ar['class_name']} | {ar['subject_name']} ({ar['semester']})")
                    if r3.button("Revoke", key=f"hod_rev_{aid}", type="secondary", use_container_width=True):
                        repo.revoke_faculty_assignment(auth_ctx, aid)
                        st.rerun()

    elif current_tab == "Class & Subjects":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Class &amp; Subject Management</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Manage classes, sections, and subjects under courses in your assigned department.</div>', unsafe_allow_html=True)

        courses_df = repo.list_courses_df(auth_ctx)
        sess_df = repo.list_academic_sessions_df(auth_ctx)
        if courses_df.empty or sess_df.empty:
            st.info("Ask the Principal to configure at least one Course in your department and an Academic Session first.")
        else:
            course_opts = {r["course_name"]: int(r["course_id"]) for _, r in courses_df.iterrows()}
            sess_opts = {r["session_name"]: int(r["session_id"]) for _, r in sess_df.iterrows()}
            cs1, cs2 = st.columns(2, gap="large")
            with cs1:
                with st.container(border=True):
                    render_html('<div class="card-heading">Add Department Class &amp; Section</div>')
                    sc = st.selectbox("Course", list(course_opts.keys()), key="hod_cls_c")
                    ss = st.selectbox("Session", list(sess_opts.keys()), key="hod_cls_s")
                    sem = st.text_input("Semester", key="hod_cls_sem", placeholder="e.g., 5th")
                    sec = st.text_input("Section", value="A", key="hod_cls_sec")
                    cname = st.text_input("Display Name (opt.)", key="hod_cls_name", placeholder="e.g., BTech 5th B")
                    if st.button("Save Class", key="btn_hod_add_cls", type="primary", use_container_width=True):
                        try:
                            repo.create_class_group(auth_ctx, course_opts[sc], sem, sec, sess_opts[ss], class_name=cname.strip() or None)
                            st.success("Department class created.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                cls_df = repo.list_class_groups_df(auth_ctx)
                for _, r in cls_df.iterrows():
                    clid = int(r["class_id"])
                    st.markdown(f"**{r['class_name']}** ({r['semester']} Sec-{r['section']}, {r['session_name']}) &bull; {status_pill_html(r.get('status', 'active'))}", unsafe_allow_html=True)
                    with st.expander(f"Edit — {r['class_name']}", expanded=False):
                        ec1, ec2, ec3 = st.columns([2.0, 1.0, 1.0])
                        nn = ec1.text_input("Name", value=r["class_name"], key=f"hod_ed_cn_{clid}")
                        ns = ec2.text_input("Sem", value=r["semester"], key=f"hod_ed_cs_{clid}")
                        nst = ec3.selectbox("Status", ["active", "inactive"], index=0 if r.get("status", "active") == "active" else 1, key=f"hod_ed_cst_{clid}")
                        if st.button("Update Class", key=f"btn_hod_uc_{clid}", type="secondary"):
                            ok, msg = repo.update_class_group(auth_ctx, clid, nn, semester=ns, status=nst)
                            if ok:
                                st.rerun()
                            else:
                                st.error(msg)

            with cs2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Add Department Subject</div>')
                    sc2 = st.selectbox("Course", list(course_opts.keys()), key="hod_sub_c")
                    s_sem = st.text_input("Semester", key="hod_sub_sem", placeholder="e.g., 5th")
                    s_nm = st.text_input("Subject Name", key="hod_sub_nm", placeholder="e.g., Operating Systems")
                    s_cd = st.text_input("Subject Code", key="hod_sub_cd", placeholder="e.g., AL-502")
                    if st.button("Save Subject", key="btn_hod_add_sub", type="primary", use_container_width=True):
                        try:
                            repo.create_subject(auth_ctx, course_opts[sc2], s_sem, s_nm, s_cd)
                            st.success("Department subject saved.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

                subj_df = repo.list_subjects_df(auth_ctx)
                for _, r in subj_df.iterrows():
                    sbid = int(r["subject_id"])
                    st.markdown(f"`{r['subject_code']}` **{r['subject_name']}** ({r['semester']}) &bull; {status_pill_html(r.get('status', 'active'))}", unsafe_allow_html=True)
                    with st.expander(f"Edit — {r['subject_code']}", expanded=False):
                        es1, es2, es3 = st.columns([2.0, 1.0, 1.0])
                        sn = es1.text_input("Name", value=r["subject_name"], key=f"hod_ed_sn_{sbid}")
                        scd = es2.text_input("Code", value=r["subject_code"], key=f"hod_ed_scd_{sbid}")
                        sst = es3.selectbox("Status", ["active", "inactive"], index=0 if r.get("status", "active") == "active" else 1, key=f"hod_ed_sst_{sbid}")
                        if st.button("Update Subject", key=f"btn_hod_us_{sbid}", type="secondary"):
                            ok, msg = repo.update_subject(auth_ctx, sbid, sn, subject_code=scd, status=sst)
                            if ok:
                                st.rerun()
                            else:
                                st.error(msg)

    elif current_tab == "Student Management":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Student Management</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Manage enrolled students, transfers, and roster imports strictly within your department.</div>', unsafe_allow_html=True)

        cls_df = repo.list_class_groups_df(auth_ctx)
        if cls_df.empty:
            st.info("Create at least one Class under 'Class & Subjects' first.")
        else:
            cls_map = {f"{r['class_name']} ({r['session_name']})": int(r["class_id"]) for _, r in cls_df.iterrows()}
            c1, c2 = st.columns(2, gap="large")
            with c1:
                with st.container(border=True):
                    render_html('<div class="card-heading">Add Department Student</div>')
                    sc = st.selectbox("Class", list(cls_map.keys()), key="hod_stu_cls")
                    scode = st.text_input("Enrollment / Roll No.", key="hod_stu_code")
                    sname = st.text_input("Full Name", key="hod_stu_name")
                    if st.button("Enroll Student", key="btn_hod_stu_add", type="primary", use_container_width=True):
                        try:
                            saved = repo.create_or_update_student(auth_ctx, cls_map[sc], scode, sname)
                            st.success(f"Saved {saved['student_name']} ({saved['student_code']}).")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            with c2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Bulk Import Roster (CSV / Excel)</div>')
                    bc = st.selectbox("Target Class", list(cls_map.keys()), key="hod_stu_bcls")
                    bf = st.file_uploader("Upload Roster", type=["csv", "xlsx", "xls"], key="hod_stu_bf")
                    if bf is not None and st.button("Import Roster", key="btn_hod_stu_bimp", type="primary", use_container_width=True):
                        try:
                            raw_df = pd.read_csv(bf) if bf.name.lower().endswith(".csv") else pd.read_excel(bf, engine="openpyxl")
                            res = repo.bulk_import_student_roster(auth_ctx, cls_map[bc], raw_df)
                            st.success(f"Imported {res['inserted']} new, updated {res['updated']} records.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            stu_df = repo.list_students_directory_df(auth_ctx)
            with st.container(border=True):
                render_html(f'<div class="card-heading">Department Students ({len(stu_df)})</div>')
                if stu_df.empty:
                    st.markdown('<p class="card-subtext">No students enrolled in this department yet.</p>', unsafe_allow_html=True)
                else:
                    for _, sr in stu_df.head(50).iterrows():
                        s_id = int(sr["student_id"])
                        ca, cb, cc, cd = st.columns([1.8, 1.8, 0.9, 1.0])
                        ca.markdown(f"**{sr['student_code']}** &mdash; {sr['student_name']}")
                        cb.write(f"{sr['class_name']} ({int(sr['record_count'])} records)")
                        cc.markdown(status_pill_html(sr["status"]), unsafe_allow_html=True)
                        nxt = "inactive" if sr["status"] == "active" else "active"
                        lbl = "Deactivate" if sr["status"] == "active" else "Activate"
                        if cd.button(lbl, key=f"hod_stu_tog_{s_id}", type="secondary", use_container_width=True):
                            repo.update_student_status(auth_ctx, s_id, nxt)
                            st.rerun()

    elif current_tab == "Dept Analytics":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Department Analytics</div>', unsafe_allow_html=True)
        if records_df.empty:
            st.info("No department academic records available for analytics yet.")
        else:
            f1, f2, f3 = st.columns(3)
            c_sel = f1.selectbox("Class", ["All"] + sorted(records_df["class_name"].unique().tolist()), key="hod_an_c")
            s_sel = f2.selectbox("Subject", ["All"] + sorted(records_df["subject_name"].unique().tolist()), key="hod_an_s")
            fac_sel = f3.selectbox("Faculty", ["All"] + sorted(records_df["faculty_name"].unique().tolist()), key="hod_an_f")
            fdf = records_df.copy()
            if c_sel != "All":
                fdf = fdf[fdf["class_name"] == c_sel]
            if s_sel != "All":
                fdf = fdf[fdf["subject_name"] == s_sel]
            if fac_sel != "All":
                fdf = fdf[fdf["faculty_name"] == fac_sel]

            with st.container(border=True):
                fig = px.scatter(
                    fdf,
                    x="attendance",
                    y="overall_score",
                    color="category",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    hover_data=["student_id", "class_name", "subject_name", "faculty_name"],
                    height=320,
                )
                fig.add_vline(x=thresholds["risk_att"], line_dash="dash", line_color="#B91C1C")
                fig.add_hline(y=thresholds["risk_score"], line_dash="dash", line_color="#B91C1C")
                fig.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=8, r=8, t=12, b=8))
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="hod_an_scat")

        with st.container(border=True):
            render_html('<div class="card-heading">Department Prediction &amp; Early-Warning Summary (Read-Only)</div>')
            prediction_views.render_scoped_prediction_governance_summary(
                auth_ctx, role_scope="hod", widget_prefix="hod_g6"
            )

        with st.container(border=True):
            render_html('<div class="card-heading">Department ML Model Evaluation Summary (Read-Only)</div>')
            ml_training_views.render_model_evaluation_workspace(
                auth_ctx, read_only_role="hod", widget_prefix="hod_g4"
            )

        with st.container(border=True):
            render_html('<div class="card-heading">Department Model Registry &amp; Activation History (Read-Only)</div>')
            ml_training_views.render_model_registry_workspace(
                auth_ctx, read_only=True, widget_prefix="hod_g5"
            )

        with st.container(border=True):
            from backend import ml_explainer

            render_html('<div class="card-heading">Department Explainable AI &amp; Support Plan Summary (Read-Only)</div>')
            hx = ml_explainer.get_scoped_xai_governance_summary(auth_ctx, role_scope="hod")
            st.caption(hx["privacy_notice"])
            hc1, hc2, hc3, hc4 = st.columns(4)
            hc1.markdown(prediction_views._kpi_card_html("Active Dept Models", hx["active_models_count"], "Scope-isolated active ML", "#1B2340"), unsafe_allow_html=True)
            hc2.markdown(prediction_views._kpi_card_html("What-If Scenarios", hx["saved_scenarios_count"], "Saved faculty simulations", "#2563EB"), unsafe_allow_html=True)
            hc3.markdown(prediction_views._kpi_card_html("Hypothetical Shifts", hx["hypothetical_positive_shifts"], "Positive simulation shifts", "#0D9488"), unsafe_allow_html=True)
            hc4.markdown(prediction_views._kpi_card_html("Mentoring Plans", hx["interventions_total"], f"{hx['interventions_improved_count']} improved follow-up(s)", "#7C3AED"), unsafe_allow_html=True)
            if hx["global_driver_rows"]:
                st.dataframe(pd.DataFrame(hx["global_driver_rows"]), use_container_width=True, hide_index=True)
            else:
                st.info("No active department ML SHAP drivers recorded yet.")
            st.caption(hx["causality_notice"])

    elif current_tab == "At-Risk Monitoring":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · At-Risk Student Monitoring</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Department-wide high-risk flags and mentoring intervention follow-ups.</div>', unsafe_allow_html=True)
        if records_df.empty:
            st.info("No student performance records found in this department yet.")
        else:
            risk_df = records_df[records_df["category"] == "At Risk"]
            with st.container(border=True):
                render_html(f'<div class="card-heading">At-Risk Students ({len(risk_df)})</div>')
                if risk_df.empty:
                    st.success("Zero At-Risk students currently flagged in this department.")
                else:
                    show_cols = [c for c in ["student_id", "class_name", "subject_name", "faculty_name", "attendance", "overall_score", "recovery_plan"] if c in risk_df.columns]
                    st.dataframe(risk_df[show_cols], use_container_width=True, hide_index=True)
            with st.container(border=True):
                render_html(f'<div class="card-heading">Department Interventions ({len(int_df)})</div>')
                if int_df.empty:
                    st.markdown('<p class="card-subtext">No mentoring interventions logged in this department yet.</p>', unsafe_allow_html=True)
                else:
                    st.dataframe(int_df[["student_id", "subject", "faculty_name", "status", "baseline_overall", "latest_overall", "action_plan"]], use_container_width=True, hide_index=True)

    elif current_tab == "Department Reports":
        st.markdown(f'<div class="page-title">{html.escape(dept_name)} · Department Reports</div>', unsafe_allow_html=True)
        if records_df.empty:
            st.info("No department academic records available for export yet.")
        else:
            with st.container(border=True):
                render_html('<div class="card-heading">Export Department Performance Summary</div>')
                c1, c2, _ = st.columns([1.2, 1.2, 2.4])
                c1.download_button(
                    "Export Department CSV",
                    data=sanitize_df_for_spreadsheet(records_df).to_csv(index=False).encode("utf-8"),
                    file_name=f"{dept_name.replace(' ', '_')}_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                c2.download_button(
                    "Export Department Excel",
                    data=dataframe_to_excel_bytes(records_df, "Department_Report"),
                    file_name=f"{dept_name.replace(' ', '_')}_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    render_html('<div class="footer-note">SISTec-R Department Administration · Student IDs remain anonymised.</div>')
