import html
from urllib.parse import quote
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from backend import ml_pipeline
from ui.executive_metrics import executive_metrics
from backend import repositories as repo
from ui import college_admin_views, ml_training_views, prediction_views
from ui.shared import (
    chip_html,
    clear_auth_query_params,
    dataframe_to_excel_bytes,
    dataframe_to_pdf_bytes,
    render_html,
    status_pill_html,
)

PRINCIPAL_CATEGORIES = [
    ("OVERVIEW", ["Executive Dashboard"]),
    (
        "INSTITUTION MANAGEMENT",
        ["Department Management", "HOD Management", "Academic Configuration"],
    ),
    (
        "ACADEMIC INTELLIGENCE",
        ["College Analytics", "AI & Predictive Insights", "Reports & Insights"],
    ),
    ("SYSTEM ADMINISTRATION", ["Audit & Activity Logs", "Settings"]),
]

PRINCIPAL_SECTIONS = [sec for _, secs in PRINCIPAL_CATEGORIES for sec in secs]

_SECTION_META = {
    "Executive Dashboard": {
        "slug": "executive_dashboard",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/></svg>',
    },
    "Department Management": {
        "slug": "dept_mgmt",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21h18"/><path d="M5 21V7l8-4v18"/><path d="M19 21V11l-6-4"/></svg>',
    },
    "HOD Management": {
        "slug": "hod_mgmt",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>',
    },
    "Academic Configuration": {
        "slug": "acad_config",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    },
    "College Analytics": {
        "slug": "college_analytics",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    },
    "AI & Predictive Insights": {
        "slug": "ai_insights",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z"/><path d="M16 14a4 4 0 0 1 4 4v2H4v-2a4 4 0 0 1 4-4"/><circle cx="12" cy="14" r="2"/></svg>',
    },
    "Reports & Insights": {
        "slug": "reports_insights",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    },
    "Audit & Activity Logs": {
        "slug": "audit_logs",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    },
    "Settings": {
        "slug": "settings",
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    },
}


def _svg_data_uri(svg_template: str, stroke_color: str) -> str:
    return f"data:image/svg+xml;utf8,{quote(svg_template.replace('CURRENT', stroke_color))}"


def _inject_principal_nav_css(active_section: str):
    icon_rules = []
    for sec in PRINCIPAL_SECTIONS:
        meta = _SECTION_META[sec]
        slug = meta["slug"]
        is_active = sec == active_section
        stroke = "#2DD4A0" if is_active else "#475569"
        uri = _svg_data_uri(meta["svg"], stroke)
        if is_active:
            icon_rules.append(
                f"""
                div[class*="st-key-principal_nav_rail"] div[class*="st-key-pnav_{slug}"] button,
                div[class*="st-key-principal_nav_rail"] div[class*="st-key-pnav_{slug}"] button:hover {{
                    background: #1B2340 !important;
                    background-color: #1B2340 !important;
                    color: #FFFFFF !important;
                    border: 1px solid #1B2340 !important;
                    border-left: 4px solid #2DD4A0 !important;
                    box-shadow: 0 3px 8px rgba(27, 35, 64, 0.14) !important;
                }}
                div[class*="st-key-principal_nav_rail"] div[class*="st-key-pnav_{slug}"] button p {{
                    color: #FFFFFF !important;
                }}
                div[class*="st-key-principal_nav_rail"] div[class*="st-key-pnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )
        else:
            icon_rules.append(
                f"""
                div[class*="st-key-principal_nav_rail"] div[class*="st-key-pnav_{slug}"] button::before {{
                    background-image: url("{uri}") !important;
                }}
                """
            )

    css = f"""
    <style>
        div[class*="st-key-principal_nav_rail"] {{
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 14px !important;
            padding: 16px 14px !important;
            box-shadow: 0 4px 14px rgba(27, 35, 64, 0.05) !important;
        }}
        .pnav-cat-hdr {{
            font-size: 10.5px;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            margin: 12px 0 6px 4px;
        }}
        div[class*="st-key-pnav_"] button {{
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
        div[class*="st-key-pnav_"] button p {{
            margin: 0 !important;
            white-space: normal !important;
            word-break: keep-all !important;
            overflow-wrap: normal !important;
            line-height: 1.25 !important;
        }}
        div[class*="st-key-pnav_"] button:hover {{
            background-color: #EEF1FB !important;
            color: #1B2340 !important;
            border-color: #CBD5E1 !important;
        }}
        div[class*="st-key-pnav_"] button::before {{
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
        div[class*="st-key-pnav_signout"] button {{
            padding: 8px 12px !important;
            justify-content: center !important;
            background-color: #FFF1F2 !important;
            color: #9F1239 !important;
            border: 1px solid #FECDD3 !important;
        }}
        div[class*="st-key-pnav_signout"] button:hover {{
            background-color: #FFE4E6 !important;
            color: #881337 !important;
        }}
        @media (max-width: 960px) {{
            div[class*="st-key-principal_nav_rail"] {{
                padding: 12px !important;
            }}
            div[class*="st-key-pnav_"] button {{
                padding: 8px 10px 8px 34px !important;
                min-height: 36px !important;
                font-size: 12.5px !important;
            }}
        }}
        {"".join(icon_rules)}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_principal_sidebar_nav(user: dict, active_section: str):
    """Render the categorized 9-section Principal Navigation Rail."""
    _inject_principal_nav_css(active_section)
    full_name = html.escape(str(user.get("full_name") or user.get("name") or user.get("username") or "Principal"))
    college_name = html.escape(str(user.get("college_name") or "SISTec-R"))

    with st.container(border=True, key="principal_nav_rail"):
        render_html(
            f"""
            <div style="padding-bottom:10px; border-bottom:1px solid #E2E8F0; margin-bottom:6px;">
                <div style="font-size:11px; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.06em;">
                    College Administration
                </div>
                <div style="font-size:16px; font-weight:700; color:#1B2340; margin-top:4px;">
                    {full_name}
                </div>
                <div style="display:inline-block; margin-top:6px; background:#EEF1FB; color:#1B2340; font-size:11.5px; font-weight:600; padding:3px 9px; border-radius:999px;">
                    {college_name} &middot; Principal
                </div>
            </div>
            """
        )

        for cat_label, secs in PRINCIPAL_CATEGORIES:
            render_html(f'<div class="pnav-cat-hdr">{html.escape(cat_label)}</div>')
            for sec in secs:
                slug = _SECTION_META[sec]["slug"]
                if st.button(sec, key=f"pnav_{slug}", use_container_width=True):
                    st.session_state.active_tab = sec
                    st.rerun()

        st.markdown("<hr style='margin: 12px 0 10px 0; border-color: #E2E8F0;'/>", unsafe_allow_html=True)
        if st.button("Sign Out", key="pnav_signout", use_container_width=True):
            repo.record_logout_event(repo.auth_context_from_user_dict(user))
            st.session_state.user = None
            st.session_state.selected_role = None
            st.session_state.auth_mode = "login"
            st.session_state.pop("selected_class_ds_id", None)
            clear_auth_query_params()
            st.rerun()


def _render_hod_account_controls(
    user: dict,
    auth_ctx,
    database,
    hod_df: pd.DataFrame,
    dept_map: dict,
    active_dept_hods: dict[int, str] | None = None,
    key_tag: str = "phod",
):
    """Reusable HOD-only account directory controls for the Principal Portal."""
    if hod_df.empty:
        st.info("No HOD accounts match the current filters.")
        return

    active_dept_hods = active_dept_hods or {}
    for _, ur in hod_df.iterrows():
        uid = int(ur["id"])
        uc1, uc2, uc3, uc4 = st.columns([2.2, 1.3, 0.8, 0.9])
        dept_badge = ur["department_name"] if ur.get("department_name") and ur.get("department_name") != "—" else "Unassigned"
        emp_id = str(ur.get("employee_id") or "").strip()
        desig = str(ur.get("designation") or "").strip()
        created_dt = str(ur.get("created_at") or "")[:10]
        meta_bits = []
        if emp_id:
            meta_bits.append(f"ID: `{emp_id}`")
        if desig:
            meta_bits.append(desig)
        if created_dt:
            meta_bits.append(f"Created {created_dt}")
        if bool(ur.get("must_change_password", False)):
            meta_bits.append("Temp Password Pending")
        meta_line = f"<br/><span style='font-size:12px; color:#64748B;'>{' &bull; '.join(meta_bits)}</span>" if meta_bits else ""
        uc1.markdown(f"**{ur['full_name']}** (`{ur['username']}`){meta_line}", unsafe_allow_html=True)
        uc2.markdown(f"{dept_badge}")
        uc3.markdown(status_pill_html(ur["status"]), unsafe_allow_html=True)

        if ur["username"] not in (user["username"], "admin"):
            tog_lbl = "Deactivate" if ur["status"] == "active" else "Activate"
            next_st = "inactive" if ur["status"] == "active" else "active"
            if uc4.button(tog_lbl, key=f"{key_tag}_tog_{uid}", type="secondary", use_container_width=True):
                try:
                    ok, msg = database.update_user_status(uid, next_st, auth_ctx=auth_ctx)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
                except Exception as exc:
                    st.error(str(exc))
        else:
            uc4.caption("Protected")

        with st.expander(f"Manage HOD — {ur['username']}", expanded=False):
            ep1, ep2 = st.columns(2)
            ed_fn = ep1.text_input("Full Name", value=ur["full_name"], key=f"{key_tag}_ed_fn_{uid}")
            ed_em = ep2.text_input("Email", value=ur["email"] or "", key=f"{key_tag}_ed_em_{uid}")
            ep3, ep4 = st.columns(2)
            ed_eid = ep3.text_input("Employee ID (optional, unique)", value=emp_id, key=f"{key_tag}_ed_eid_{uid}")
            ed_des = ep4.text_input("Designation", value=desig, key=f"{key_tag}_ed_des_{uid}")
            if st.button("Save HOD Profile", key=f"{key_tag}_btn_prof_{uid}", type="secondary"):
                ok, msg = repo.update_college_user_profile(
                    auth_ctx, uid, ed_fn, ed_em, employee_id=ed_eid, designation=ed_des
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

            if dept_map:
                d_opts = list(dept_map.keys())
                cur_d = ur.get("department_name") if ur.get("department_name") in dept_map else d_opts[0]
                dc1, dc2 = st.columns([2.2, 1.0])
                new_d = dc1.selectbox("Assigned Department", d_opts, index=d_opts.index(cur_d) if cur_d in d_opts else 0, key=f"{key_tag}_dept_{uid}")
                target_did = dept_map[new_d]
                occ_label = active_dept_hods.get(target_did)
                repl_flag = False
                if occ_label and occ_label != ur["username"] and ur["status"] == "active":
                    repl_flag = st.checkbox(
                        f"Replace current active HOD (`{occ_label}`) in {new_d}",
                        key=f"{key_tag}_repl_{uid}",
                    )
                if dc2.button("Assign Dept", key=f"{key_tag}_btn_dept_{uid}", type="secondary", use_container_width=True):
                    ok, msg = repo.update_user_department(auth_ctx, uid, target_did, replace_existing=repl_flag)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            st.markdown("---")
            st.caption("Credential Reset & Session Invalidation (Active sessions are terminated immediately)")
            rc1, rc2 = st.columns([1.6, 1.8])
            if rc1.button("Generate Temp Reset Password", key=f"{key_tag}_btn_tmprst_{uid}", type="secondary", use_container_width=True):
                ok_r, msg_r, tmp_p = repo.reset_user_temporary_password(auth_ctx, uid)
                if ok_r and tmp_p:
                    st.session_state["hod_temp_cred_banner"] = {
                        "username": ur["username"],
                        "full_name": ur["full_name"],
                        "temp_password": tmp_p,
                        "context": "Temporary Reset Password Generated (Forced change on next login)",
                    }
                    st.success(msg_r)
                    st.rerun()
                else:
                    st.error(msg_r)

            rp1, rp2 = st.columns([2.1, 1.0])
            rpwd = rp1.text_input("Custom Reset Password", type="password", key=f"{key_tag}_rpwd_{uid}", placeholder="Custom reset password (min 6 chars)", label_visibility="collapsed")
            force_next = st.checkbox("Require password change on next login", value=True, key=f"{key_tag}_fchg_{uid}")
            if rp2.button("Set Password", key=f"{key_tag}_btn_rpwd_{uid}", type="primary", use_container_width=True):
                ok, msg = repo.update_user_password(auth_ctx, uid, rpwd, force_change_on_login=force_next)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            st.markdown("---")
            st.caption(f"Audit Activity History — {ur['username']}")
            h_logs = repo.get_hod_activity_history_df(auth_ctx, uid, limit=20)
            if h_logs.empty:
                st.info("No recorded activity for this HOD yet.")
            else:
                st.dataframe(h_logs[["timestamp", "actor_username", "action", "details"]], use_container_width=True, hide_index=True, height=160)


def _render_ai_predictive_insights(auth_ctx, college_id: int | None, database):
    """Read-only AI & Predictive Insights using verified DB predictions and active model artifacts only."""
    render_html(
        """
        <div class="page-title">AI &amp; Predictive Insights</div>
        <div class="page-subtitle">Read-only pre-examination prediction overview, verified model evaluation metrics, version history, and explainability disclosures. Estimates support academic advising only.</div>
        """
    )

    records_df = database.get_students(auth_ctx=auth_ctx)
    preds_df = database.get_predictions(auth_ctx=auth_ctx)
    scoped_g6_df = pred_svc_df = prediction_views.pred_svc.list_scoped_predictions_df(auth_ctx)
    active_b = ml_pipeline.load_active_historical_bundle(college_id=college_id)

    if not scoped_g6_df.empty:
        latest_g6 = scoped_g6_df.drop_duplicates(subset=["student_code", "subject_id"], keep="first")
        uniq_eval = int(scoped_g6_df["student_code"].nunique())
        total_pred_rows = int(len(scoped_g6_df))
        risk_n = int((latest_g6["predicted_category"] == "At Risk").sum())
    else:
        uniq_eval = int(records_df["student_id"].nunique()) if not records_df.empty and "student_id" in records_df.columns else 0
        total_pred_rows = len(preds_df)
        risk_n = int((records_df["category"] == "At Risk").sum()) if not records_df.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-title">Unique Students Evaluated</div><div class="kpi-number">{uniq_eval}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-title">Prediction Log Records</div><div class="kpi-number">{total_pred_rows}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div>{chip_html("At Risk", small=True)}</div><div class="kpi-number">{risk_n}</div></div>', unsafe_allow_html=True)
    eng_lbl = f"{active_b['selected_model_name']} ({active_b['model_version']})" if active_b else "Policy Baseline"
    k4.markdown(f'<div class="kpi-card"><div class="kpi-title">Active Prediction Engine</div><div class="kpi-number" style="font-size:15px;">{html.escape(eng_lbl)}</div></div>', unsafe_allow_html=True)

    if active_b:
        render_html(
            f'<div class="info-strip" style="margin-top:12px;">Active Engine Type: <strong>Trained Pre-Exam ML Model</strong> &bull; Version: <code>{html.escape(str(active_b["model_version"]))}</code> &bull; Trained At: <strong>{html.escape(str(active_b.get("trained_at", "N/A")))}</strong></div>'
        )
    else:
        render_html(
            '<div class="info-strip" style="margin-top:12px;">Active Engine Type: <strong>Institutional Policy Rule Baseline</strong> (No trained historical ML model bundle is currently active; Policy Baseline is never labelled as a trained ML model.)</div>'
        )

    t_ov, t_eval, t_reg, t_xai = st.tabs([
        "Prediction Overview",
        "Model Info & Evaluation",
        "Model Version Registry",
        "Explainable AI & Governance",
    ])

    with t_ov:
        prediction_views.render_scoped_prediction_governance_summary(
            auth_ctx, role_scope="college_admin", widget_prefix="pri_g6"
        )
        if not records_df.empty:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                with st.container(border=True):
                    render_html('<div class="card-heading">Predicted Category Distribution</div>')
                    cat_df = records_df["category"].value_counts().reset_index()
                    cat_df.columns = ["Category", "Count"]
                    fig = px.pie(
                        cat_df,
                        names="Category",
                        values="Count",
                        hole=0.52,
                        color="Category",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=260,
                    )
                    fig.update_layout(paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8))
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="pri_ai_pie")
            with c2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Department-Wise Support Flags</div>')
                    grp = records_df.groupby(["department_name", "category"]).size().reset_index(name="Count")
                    fig2 = px.bar(
                        grp,
                        x="department_name",
                        y="Count",
                        color="category",
                        barmode="group",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=260,
                    )
                    fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Department", yaxis_title="Records", legend_title="")
                    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False}, key="pri_ai_dept")

    with t_eval:
        if active_b is not None:
            sel_name = active_b.get("selected_model_name", "Active ML Model")
            cal_txt = "Calibrated Sigmoid Probabilities" if active_b.get("probabilities_calibrated") else "Confidence Unavailable (N/A)"
            render_html(
                f"""
                <div class="info-strip">
                    Active Production Model: <strong>{html.escape(sel_name)}</strong> &bull;
                    Calibration: <strong>{html.escape(cal_txt)}</strong> &bull;
                    Features: <code>{", ".join(active_b.get("feature_cols", []))}</code> &bull;
                    Dataset: {html.escape(str(active_b.get("dataset_reference", "N/A")))}
                </div>
                """
            )
        st.info(
            "College-wide read-only model evaluation governance summary. Training, dataset uploads, and model changes are restricted to Faculty."
        )
        ml_training_views.render_model_evaluation_workspace(
            auth_ctx, read_only_role="college_admin", widget_prefix="pri_g4"
        )

    with t_reg:
        st.info(
            "College-Wide Read-Only Model Registry & Lifecycle Governance: Principal can inspect active models, "
            "blocked/synthetic counts, dataset provenance status, and audit history. Lifecycle actions belong strictly to authorized Faculty."
        )
        ml_training_views.render_model_registry_workspace(
            auth_ctx, read_only=True, widget_prefix="pri_g5"
        )

    with t_xai:
        from backend import ml_explainer, ml_prediction_service as pred_svc

        with st.container(border=True):
            render_html('<div class="card-heading">Institution-Wide Explainable AI &amp; Governance Summary (Anonymized Read-Only)</div>')
            st.markdown(
                """
                - **Zero Final-Exam Data Leakage:** Pre-exam scoring consumes attendance, Internal 1 & 2 totals, assignment marks, quiz marks, practical marks, previous performance, and prior backlogs only.
                - **Correlation vs Causation:** SHAP attribution reflects statistical associations within historical labelled cohorts and does not establish causal proof.
                - **Human-Reviewed Advising Only:** All category predictions and recovery suggestions assist Faculty and HOD mentoring workflows and must never trigger automated academic penalties.
                """
            )
            from ui.prediction_views import _kpi_card_html

            px_sum = ml_explainer.get_scoped_xai_governance_summary(auth_ctx, role_scope="college_admin")
            st.info(px_sum["privacy_notice"])
            g1, g2, g3, g4 = st.columns(4)
            g1.markdown(_kpi_card_html("Active Scoped Models", px_sum["active_models_count"], "Deployed ML scopes", "#1B2340"), unsafe_allow_html=True)
            g2.markdown(_kpi_card_html("What-If Scenarios", px_sum["saved_scenarios_count"], "Saved simulations", "#2563EB"), unsafe_allow_html=True)
            g3.markdown(_kpi_card_html("Hypothetical Shifts", px_sum["hypothetical_positive_shifts"], "Positive simulation shifts", "#0D9488"), unsafe_allow_html=True)
            g4.markdown(_kpi_card_html("Mentoring Plans", px_sum["interventions_total"], f"{px_sum['interventions_completed']} completed", "#7C3AED"), unsafe_allow_html=True)
            if px_sum["global_driver_rows"]:
                st.dataframe(pd.DataFrame(px_sum["global_driver_rows"]), use_container_width=True, hide_index=True)
                p_dl = ml_explainer.generate_xai_report_downloads(
                    auth_ctx,
                    "Institution XAI Governance Summary",
                    pd.DataFrame(px_sum["global_driver_rows"]),
                    {"actor_name": "Principal Governance", "session": "All Active Sessions", "subject": "Institution-Wide"},
                )
                p1, p2, p3 = st.columns(3)
                p1.download_button("Governance XAI CSV", p_dl["csv"], "institution_xai_governance.csv", "text/csv", key="pri_xai_csv", use_container_width=True)
                p2.download_button("Governance XAI Excel", p_dl["xlsx"], "institution_xai_governance.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="pri_xai_xlsx", use_container_width=True)
                p3.download_button("Governance XAI PDF", p_dl["pdf"], "institution_xai_governance.pdf", "application/pdf", key="pri_xai_pdf", use_container_width=True)
            else:
                st.info("No active ML model global SHAP drivers yet.")
            st.caption(px_sum["causality_notice"])

        with st.container(border=True):
            render_html('<div class="card-heading">Pre-Declared Actual vs Predicted Selection Policy Governance</div>')
            cur_pol = pred_svc.get_prediction_eval_policy(auth_ctx)
            st.caption(f"Current locked institutional policy: `{cur_pol['selection_rule']}` ({cur_pol['description']}). Locking this rule prevents post-hoc accuracy cherry-picking.")
            if not cur_pol.get("can_modify", True):
                st.warning(
                    f"Evaluation policy is **retrospectively locked** because {cur_pol.get('actual_outcomes_count', 0)} "
                    "genuine ActualResult outcome(s) already exist for this institution."
                )
            pol_pick = st.radio(
                "Institutional Evaluation Cutoff Selection Policy",
                options=["latest_pre_exam", "earliest_pre_exam"],
                index=0 if cur_pol["selection_rule"] == "latest_pre_exam" else 1,
                horizontal=True,
                disabled=not cur_pol.get("can_modify", True),
                key="pri_eval_pol_pick",
            )
            if st.button("Save Institutional Evaluation Policy", key="pri_eval_pol_save", disabled=not cur_pol.get("can_modify", True)):
                try:
                    pred_svc.set_prediction_eval_policy(auth_ctx, pol_pick)
                    st.success(f"Updated pre-declared institutional evaluation policy to `{pol_pick}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def render_principal_portal(
    user: dict,
    auth_ctx,
    college_id: int | None,
    current_tab: str,
    thresholds: dict,
    database,
    ml_engine,
):
    """Render the redesigned 9-section Principal / College Administration portal strictly scoped to SISTec-R oversight."""
    c_name = str(user.get("college_name") or "SISTec-R")

    # -----------------------------------------------------
    # 1. EXECUTIVE DASHBOARD
    # -----------------------------------------------------
    if current_tab == "Executive Dashboard":
        render_html(
            f"""
            <div class="page-title">{html.escape(c_name)} &middot; Executive Dashboard</div>
            <div class="page-subtitle">Read-only institution-wide academic overview, department performance standing, mentoring tracking, and prediction engine status.</div>
            """
        )
        depts_df = repo.list_departments_df(auth_ctx)
        users_df = database.get_all_users(auth_ctx=auth_ctx)
        stu_master_df = repo.list_students_directory_df(auth_ctx)
        records_df = database.get_students(auth_ctx=auth_ctx)
        int_df = database.get_interventions(auth_ctx=auth_ctx)
        ds_df = database.get_datasets(auth_ctx=auth_ctx)
        active_b = ml_pipeline.load_active_historical_bundle(college_id=college_id)

        # Institutional headcounts are college-wide; academic metrics use the filters below.
        st.caption("Institutional headcounts are college-wide. Academic filters apply to evaluated records and recent uploads.")
        f1, f2, f3 = st.columns(3)
        def filter_values(frame, column):
            return sorted(frame[column].dropna().astype(str).unique().tolist()) if column in frame else []
        session = f1.selectbox("Academic session", ["All"] + filter_values(records_df, "session_name"), key="d1_session")
        department = f2.selectbox("Department", ["All"] + filter_values(records_df, "department_name"), key="d1_department")
        semester = f3.selectbox("Semester", ["All"] + filter_values(records_df, "semester"), key="d1_semester")
        for column, value in [("session_name", session), ("department_name", department), ("semester", semester)]:
            if value != "All":
                records_df = records_df[records_df[column].astype(str) == value]
                if column in ds_df:
                    ds_df = ds_df[ds_df[column].astype(str) == value]
        metrics, comparison = executive_metrics(records_df, int_df)
        act_hod_n = int(((users_df["role"] == "hod") & (users_df["status"] == "active")).sum()) if not users_df.empty else 0
        act_fac_n = int(((users_df["role"] == "faculty") & (users_df["status"] == "active")).sum()) if not users_df.empty else 0
        active_depts = int(depts_df["status"].eq("active").sum()) if "status" in depts_df else 0
        active_students = int(stu_master_df["status"].eq("active").sum()) if "status" in stu_master_df else 0
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Active departments", active_depts)
        k2.metric("Active HODs", act_hod_n)
        k3.metric("Active faculty", act_fac_n)
        k4.metric("Active enrolled students", active_students)
        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Unique evaluated students", metrics["students"])
        k6.metric("Students with at-risk records", metrics["risk"])
        k7.metric("Mean recorded attendance", "N/A" if metrics["attendance"] is None else f"{metrics['attendance']:.1f}%")
        k8.metric("Active mentoring cases (college-wide)", metrics["open_cases"])
        st.caption(f"{len(records_df)} evaluated records in selection. Attendance is the mean of valid recorded student-subject observations; it is not a lecture-weighted attendance rate. At-risk count includes students with any at-risk record in the selection.")
        if not comparison.empty:
            st.subheader("Department academic comparison")
            st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.caption("Mentoring counts are college-wide; historical closure timing is unavailable without a reliable closure timestamp.")

        if active_b:
            mod_str = f"Trained Model — {active_b['selected_model_name']} ({active_b['model_version']}, trained {active_b.get('trained_at', 'N/A')})"
        else:
            mod_str = "Institutional Policy Baseline (Train Historical Model under Settings -> ML & Thresholds Governance)"
        render_html(f'<div class="info-strip" style="margin-top:14px;">Active Prediction Engine: <strong>{html.escape(mod_str)}</strong></div>')

        if records_df.empty:
            st.info("No evaluated student class uploads recorded yet. Operational data appears automatically once Department HODs and Faculty configure classes and upload cohorts.")
        else:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                with st.container(border=True):
                    render_html('<div class="card-heading">Department-Wise Performance Standing</div>')
                    dgrp = records_df.groupby(["department_name", "category"]).size().reset_index(name="count")
                    fig = px.bar(
                        dgrp,
                        x="department_name",
                        y="count",
                        color="category",
                        barmode="group",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=250,
                    )
                    fig.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", font=dict(color="#1B2340"), margin=dict(l=8, r=8, t=8, b=8), xaxis_title="Department", yaxis_title="Evaluated records", legend_title="")
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key="pri_dash_dept")
            with c2:
                with st.container(border=True):
                    render_html('<div class="card-heading">Recent Class Uploads (Read-Only)</div>')
                    if ds_df.empty:
                        st.markdown('<p class="card-subtext">No class datasets yet.</p>', unsafe_allow_html=True)
                    else:
                        rows = "".join(
                            f"<tr><td><strong>{html.escape(str(r['class_name']))}</strong></td><td>{html.escape(str(r['subject']))}</td><td>{html.escape(str(r['uploaded_by']))}</td><td>{int(r['row_count'])} (R:{int(r['risk_count'])})</td></tr>"
                            for _, r in ds_df.head(6).iterrows()
                        )
                        render_html(f"<div class='table-responsive'><table class='custom-table'><thead><tr><th>Class</th><th>Subject</th><th>Faculty</th><th>Rows</th></tr></thead><tbody>{rows}</tbody></table></div>")

    # -----------------------------------------------------
    # 2. DEPARTMENT MANAGEMENT
    # -----------------------------------------------------
    elif current_tab == "Department Management":
        render_html(
            """
            <div class="page-title">Department Management</div>
            <div class="page-subtitle">Configure SISTec-R academic departments with unique normalized codes, direct HOD assignment/replacement, dependency-safe deactivation, and read-only oversight.</div>
            """
        )
        dept_ov_df = repo.get_department_oversight_df(auth_ctx)
        users_df = database.get_all_users(auth_ctx=auth_ctx)
        active_hods_df = (
            users_df[(users_df["role"] == "hod") & (users_df["status"] == "active")]
            if not users_df.empty
            else pd.DataFrame()
        )

        # Read-only institutional department summary KPIs
        tot_d = len(dept_ov_df)
        act_d = int((dept_ov_df["status"] == "active").sum()) if not dept_ov_df.empty else 0
        hod_d = int((dept_ov_df["active_hod_username"] != "").sum()) if not dept_ov_df.empty else 0
        tot_stu_d = int(dept_ov_df["student_count"].sum()) if not dept_ov_df.empty else 0
        dk1, dk2, dk3, dk4 = st.columns(4)
        dk1.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Departments</div><div class="kpi-number">{tot_d}</div></div>', unsafe_allow_html=True)
        dk2.markdown(f'<div class="kpi-card"><div class="kpi-title">Active Departments</div><div class="kpi-number">{act_d}</div></div>', unsafe_allow_html=True)
        dk3.markdown(f'<div class="kpi-card"><div class="kpi-title">Departments with Active HOD</div><div class="kpi-number">{hod_d}</div></div>', unsafe_allow_html=True)
        dk4.markdown(f'<div class="kpi-card"><div class="kpi-title">Active Master Students</div><div class="kpi-number">{tot_stu_d}</div></div>', unsafe_allow_html=True)
        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

        c_l, c_r = st.columns([0.95, 1.55], gap="large")
        with c_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Add Department</div>')
                dn = st.text_input("Department Name", key="p_dept_nm", placeholder="e.g., Computer Science & Engineering")
                dc = st.text_input("Department Code (Required, Unique)", key="p_dept_cd", placeholder="e.g., CSE")
                if st.button("Save Department", key="btn_p_add_dept", type="primary", use_container_width=True):
                    try:
                        if not dc.strip():
                            st.error("Department code is required (e.g., CSE, AIML, ME).")
                        else:
                            did = repo.create_department(auth_ctx, dn, department_code=dc)
                            st.success(f"Department '{dn.strip()}' saved (id={did}).")
                            st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with c_r:
            with st.container(border=True):
                render_html('<div class="card-heading">Registered Departments &amp; Read-Only Oversight</div>')
                sf1, sf2 = st.columns([1.8, 1.0])
                d_search = sf1.text_input("Search Departments (Name / Code / HOD)", key="p_dept_search", placeholder="Search...")
                d_status_f = sf2.selectbox("Status Filter", ["All", "active", "inactive"], key="p_dept_stat_f")

                view_depts = dept_ov_df.copy()
                if not view_depts.empty:
                    if d_status_f != "All":
                        view_depts = view_depts[view_depts["status"] == d_status_f]
                    if d_search.strip():
                        q = d_search.strip().lower()
                        view_depts = view_depts[
                            view_depts["department_name"].str.lower().str.contains(q, na=False)
                            | view_depts["department_code"].str.lower().str.contains(q, na=False)
                            | view_depts["active_hod_name"].str.lower().str.contains(q, na=False)
                        ]

                if view_depts.empty:
                    st.info("No departments match your filter criteria.")
                else:
                    for _, dr in view_depts.iterrows():
                        did = int(dr["department_id"])
                        st_lbl = dr.get("status", "active")
                        code_val = str(dr.get("department_code") or "")
                        hod_un = str(dr.get("active_hod_username") or "")
                        hod_txt = f"HOD: {dr['active_hod_name']} (`{hod_un}`)" if hod_un else "No active HOD assigned"
                        st.markdown(
                            f"**{dr['department_name']}** (`{code_val}`) &bull; {status_pill_html(st_lbl)}<br/>"
                            f"<span style='font-size:12px; color:#64748B;'>{hod_txt} &middot; {int(dr['course_count'])} course(s) &middot; {int(dr['active_class_count'])} active class(es) &middot; {int(dr['faculty_count'])} faculty &middot; {int(dr['student_count'])} student(s) &middot; {int(dr['evaluated_count'])} evaluated row(s)</span>",
                            unsafe_allow_html=True,
                        )
                        with st.expander(f"Manage — {dr['department_name']} ({code_val})", expanded=False):
                            e1, e2, e3 = st.columns([1.9, 1.0, 1.0])
                            n_nm = e1.text_input("Department Name", value=dr["department_name"], key=f"p_ed_dn_{did}")
                            n_cd = e2.text_input("Code (Required)", value=code_val, key=f"p_ed_dc_{did}")
                            n_st = e3.selectbox("Status", ["active", "inactive"], index=0 if st_lbl == "active" else 1, key=f"p_ed_ds_{did}")
                            if n_st == "inactive" and st_lbl == "active":
                                st.caption("Deactivation is blocked automatically if active HODs, courses, classes, faculty, or students depend on this department.")
                            if st.button("Save Changes", key=f"btn_p_ed_d_{did}", type="secondary"):
                                ok, msg = repo.update_department(auth_ctx, did, n_nm, department_code=n_cd, status=n_st)
                                if ok:
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)

                            st.markdown("---")
                            st.caption("Direct HOD Assignment / Replacement (Historical records remain intact)")
                            if active_hods_df.empty:
                                st.info("Provision an active HOD account under 'HOD Management' first to assign here.")
                            else:
                                hod_choices = {
                                    f"{hr['full_name']} ({hr['username']}) — {hr['department_name']}": int(hr["id"])
                                    for _, hr in active_hods_df.iterrows()
                                }
                                hc1, hc2 = st.columns([2.2, 1.0])
                                sel_hod_lbl = hc1.selectbox("Select Active HOD", list(hod_choices.keys()), key=f"p_dept_hod_sel_{did}")
                                sel_hod_id = hod_choices[sel_hod_lbl]
                                cur_hod_raw = dr.get("active_hod_user_id")
                                has_cur_hod = pd.notna(cur_hod_raw) and int(cur_hod_raw) != sel_hod_id
                                confirm_repl = True
                                if has_cur_hod:
                                    confirm_repl = st.checkbox(
                                        f"Confirm replacing current HOD '{dr['active_hod_name']}' (archives outgoing account to inactive cleanly)",
                                        key=f"p_dept_hod_cfm_{did}",
                                    )
                                btn_lbl = "Replace HOD" if has_cur_hod else "Assign HOD"
                                if hc2.button(btn_lbl, key=f"btn_p_dept_hod_{did}", type="primary", use_container_width=True):
                                    if has_cur_hod and not confirm_repl:
                                        st.error("Check confirmation to replace the department's current active HOD.")
                                    else:
                                        ok_h, msg_h = repo.assign_or_replace_department_hod(
                                            auth_ctx, did, sel_hod_id, replace_existing=has_cur_hod
                                        )
                                        if ok_h:
                                            st.success(msg_h)
                                            st.rerun()
                                        else:
                                            st.error(msg_h)

    # -----------------------------------------------------
    # 3. HOD MANAGEMENT
    # -----------------------------------------------------
    elif current_tab == "HOD Management":
        render_html(
            """
            <div class="page-title">HOD Management</div>
            <div class="page-subtitle">Provision and manage Head of Department (HOD) accounts with Employee ID, Designation, secure temporary credentials, forced password change on first login, session invalidation, and audit activity history.</div>
            """
        )
        if st.session_state.get("hod_temp_cred_banner"):
            b = st.session_state["hod_temp_cred_banner"]
            st.warning(
                f"**{b['context']}** — Share securely with `{b['full_name']}` (`{b['username']}`): Temporary Password = `{b['temp_password']}` "
                "(Shown once; never stored or logged in plaintext. User must change password on next login.)"
            )
            if st.button("Dismiss Temporary Credential Notice", key="btn_dismiss_temp_cred", type="secondary"):
                st.session_state.pop("hod_temp_cred_banner", None)
                st.rerun()

        depts_df = repo.list_departments_df(auth_ctx)
        active_depts_df = depts_df[depts_df["status"] == "active"] if not depts_df.empty else pd.DataFrame()
        dept_map = {r["department_name"]: int(r["department_id"]) for _, r in active_depts_df.iterrows()} if not active_depts_df.empty else {}
        users_df = database.get_all_users(auth_ctx=auth_ctx)
        hod_df = users_df[users_df["role"] == "hod"] if not users_df.empty else pd.DataFrame()
        active_dept_hods = {}
        if not hod_df.empty:
            for _, hr in hod_df[hod_df["status"] == "active"].iterrows():
                if pd.notna(hr["department_id"]):
                    active_dept_hods[int(hr["department_id"])] = str(hr["username"])

        c_l, c_r = st.columns([1.0, 1.5], gap="large")
        with c_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Provision New HOD Account</div>')
                if not dept_map:
                    st.warning("Create an active Department under 'Department Management' first before provisioning an HOD.")
                else:
                    hn = st.text_input("HOD Full Name", key="p_hod_nm", placeholder="e.g., Dr. Anjali Verma")
                    hu = st.text_input("Username", key="p_hod_un", placeholder="e.g., hod_cse")
                    he = st.text_input("Email (optional)", key="p_hod_em", placeholder="hod.cse@sistecr.ac.in")
                    hi1, hi2 = st.columns(2)
                    heid = hi1.text_input("Employee ID (optional, unique)", key="p_hod_eid", placeholder="e.g., EMP-CSE-01")
                    hdes = hi2.text_input("Designation", value="Head of Department", key="p_hod_des", placeholder="e.g., Professor & HOD")
                    hd = st.selectbox("Assigned Department", list(dept_map.keys()), key="p_hod_dept")
                    sel_did = dept_map[hd]
                    if sel_did in active_dept_hods:
                        st.caption(f"Note: `{active_dept_hods[sel_did]}` is currently active HOD for {hd}. Deactivate or replace under Department Management first to avoid conflicts.")

                    use_temp = st.checkbox("Generate secure one-time temporary password (recommended)", value=True, key="p_hod_use_temp")
                    hp = ""
                    must_chg = True
                    if not use_temp:
                        hp = st.text_input("Initial Password (min 6 chars)", type="password", key="p_hod_pw", placeholder="Minimum 6 characters")
                        must_chg = st.checkbox("Require password change on first login", value=True, key="p_hod_mc")

                    if st.button("Create HOD Account", key="btn_p_add_hod", type="primary", use_container_width=True):
                        raw_pw = repo.generate_temporary_password(12) if use_temp else hp
                        cu, err = database.create_user(
                            hu,
                            raw_pw,
                            "hod",
                            hn,
                            email=he,
                            auth_ctx=auth_ctx,
                            department_id=sel_did,
                            employee_id=heid,
                            designation=hdes,
                            must_change_password=must_chg,
                        )
                        if err:
                            st.error(err)
                        else:
                            if use_temp:
                                st.session_state["hod_temp_cred_banner"] = {
                                    "username": cu["username"],
                                    "full_name": cu["full_name"],
                                    "temp_password": raw_pw,
                                    "context": "New HOD Account Created",
                                }
                            st.success(f"Created HOD `{cu['username']}` for department {hd}.")
                            st.rerun()

        with c_r:
            with st.container(border=True):
                render_html('<div class="card-heading">HOD Account Directory &amp; History</div>')
                hf1, hf2, hf3 = st.columns([1.6, 1.2, 0.9])
                h_search = hf1.text_input("Search HOD (Name / Username / Emp ID)", key="p_hod_search", placeholder="Search...")
                h_dept_opts = ["All Departments"] + sorted(depts_df["department_name"].tolist()) if not depts_df.empty else ["All Departments"]
                h_dept_f = hf2.selectbox("Department", h_dept_opts, key="p_hod_dept_f")
                h_stat_f = hf3.selectbox("Status", ["All", "active", "inactive"], key="p_hod_stat_f")

                view_hods = hod_df.copy()
                if not view_hods.empty:
                    if h_dept_f != "All Departments":
                        view_hods = view_hods[view_hods["department_name"] == h_dept_f]
                    if h_stat_f != "All":
                        view_hods = view_hods[view_hods["status"] == h_stat_f]
                    if h_search.strip():
                        q = h_search.strip().lower()
                        view_hods = view_hods[
                            view_hods["full_name"].str.lower().str.contains(q, na=False)
                            | view_hods["username"].str.lower().str.contains(q, na=False)
                            | view_hods["employee_id"].astype(str).str.lower().str.contains(q, na=False)
                            | view_hods["designation"].astype(str).str.lower().str.contains(q, na=False)
                        ]

                _render_hod_account_controls(
                    user,
                    auth_ctx,
                    database,
                    view_hods,
                    dept_map,
                    active_dept_hods=active_dept_hods,
                    key_tag="phod",
                )

    # -----------------------------------------------------
    # 4. ACADEMIC CONFIGURATION (Courses & Academic Sessions only)
    # -----------------------------------------------------
    elif current_tab == "Academic Configuration":
        college_admin_views.render_academic_setup_tab(user, auth_ctx, database, focused_mode=True)

    # -----------------------------------------------------
    # 5. COLLEGE ANALYTICS (Read-Only Oversight)
    # -----------------------------------------------------
    elif current_tab == "College Analytics":
        college_admin_views.render_college_analytics_hub(user, auth_ctx, college_id, thresholds, database, read_only=True)

    # -----------------------------------------------------
    # 6. AI & PREDICTIVE INSIGHTS (Read-Only)
    # -----------------------------------------------------
    elif current_tab == "AI & Predictive Insights":
        _render_ai_predictive_insights(auth_ctx, college_id, database)

    # -----------------------------------------------------
    # 7. REPORTS & INSIGHTS (Read-Only Exports)
    # -----------------------------------------------------
    elif current_tab == "Reports & Insights":
        render_html(
            f"""
            <div class="page-title">{html.escape(c_name)} &middot; Reports &amp; Insights</div>
            <div class="page-subtitle">Generate read-only CSV, Excel, and PDF reports across institutional performance, At-Risk mentoring, and predictions.</div>
            """
        )
        all_df = database.get_students(auth_ctx=auth_ctx)
        preds_df = database.get_predictions(auth_ctx=auth_ctx)
        int_df = database.get_interventions(auth_ctx=auth_ctx)
        active_rec = ml_pipeline.get_active_model_record()
        mod_lbl = f"{active_rec['model_name']} ({active_rec['model_version']})" if active_rec else "Policy Baseline"
        meta = {
            "college_name": c_name,
            "faculty_name": user.get("full_name") or "Principal",
            "session": "All Sessions",
            "class_name": "All SISTec-R Classes",
            "subject": "All Subjects",
            "model_version": mod_lbl,
            "generated_at": repo.utcnow_str(),
        }

        rt1, rt2, rt3 = st.tabs(["Performance Summary", "At-Risk & Interventions", "Prediction History"])
        with rt1:
            if all_df.empty:
                st.info("No evaluated student academic records available yet.")
            else:
                cols = [c for c in ["student_id", "department_name", "course_name", "class_name", "subject", "semester", "attendance", "overall_score", "category", "model_version"] if c in all_df.columns]
                rep_df = all_df[cols]
                st.dataframe(rep_df, use_container_width=True, hide_index=True, height=320)
                b1, b2, b3 = st.columns(3)
                b1.download_button("Export CSV", rep_df.to_csv(index=False).encode("utf-8"), "sistecr_performance_report.csv", "text/csv", use_container_width=True)
                b2.download_button("Export Excel", dataframe_to_excel_bytes(rep_df, "College_Summary"), "sistecr_performance_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
                b3.download_button("Export PDF Report", dataframe_to_pdf_bytes("SISTec-R Executive Performance Report", meta, rep_df), "sistecr_performance_report.pdf", "application/pdf", use_container_width=True)

        with rt2:
            if int_df.empty and all_df.empty:
                st.info("No At-Risk or intervention records logged yet.")
            else:
                risk_only = all_df[all_df["category"] == "At Risk"] if not all_df.empty else pd.DataFrame()
                st.markdown(f"**At-Risk Students ({len(risk_only)})** &bull; **Mentoring Interventions ({len(int_df)})**")
                show_df = int_df if not int_df.empty else risk_only
                st.dataframe(show_df, use_container_width=True, hide_index=True, height=300)
                if not show_df.empty:
                    b1, b2 = st.columns(2)
                    b1.download_button("Export CSV", show_df.to_csv(index=False).encode("utf-8"), "sistecr_interventions_report.csv", "text/csv", use_container_width=True)
                    b2.download_button("Export PDF", dataframe_to_pdf_bytes("SISTec-R At-Risk & Interventions Report", meta, show_df), "sistecr_interventions_report.pdf", "application/pdf", use_container_width=True)

        with rt3:
            if preds_df.empty:
                st.info("No individual prediction snapshots logged yet.")
            else:
                st.dataframe(preds_df, use_container_width=True, hide_index=True, height=320)
                st.download_button("Export Predictions CSV", preds_df.to_csv(index=False).encode("utf-8"), "sistecr_prediction_history.csv", "text/csv")

    # -----------------------------------------------------
    # 8. AUDIT & ACTIVITY LOGS
    # -----------------------------------------------------
    elif current_tab == "Audit & Activity Logs":
        render_html(
            f"""
            <div class="page-title">{html.escape(c_name)} &middot; Audit &amp; Activity Logs</div>
            <div class="page-subtitle">Tamper-evident log of logins, logouts, account changes, assignments, policy threshold edits, and ML model training.</div>
            """
        )
        logs_df = repo.get_audit_logs_df(auth_ctx, limit=300)
        if logs_df.empty:
            st.info("No audit log events recorded yet.")
        else:
            f1, f2 = st.columns(2)
            acts = ["All Actions"] + sorted(logs_df["action"].unique().tolist())
            usrs = ["All Actors"] + sorted(logs_df["actor_username"].unique().tolist())
            sel_a = f1.selectbox("Filter Action", acts, key="p_log_act")
            sel_u = f2.selectbox("Filter Actor", usrs, key="p_log_usr")
            view_l = logs_df.copy()
            if sel_a != "All Actions":
                view_l = view_l[view_l["action"] == sel_a]
            if sel_u != "All Actors":
                view_l = view_l[view_l["actor_username"] == sel_u]

            with st.container(border=True):
                st.dataframe(view_l[["timestamp", "actor_username", "action", "details"]], use_container_width=True, hide_index=True, height=380)
                st.download_button("Export Audit Log CSV", view_l.to_csv(index=False).encode("utf-8"), "sistecr_audit_logs.csv", "text/csv")

    # -----------------------------------------------------
    # 9. SETTINGS
    # -----------------------------------------------------
    elif current_tab == "Settings":
        st.markdown('<div class="page-title">Settings &amp; System Governance</div>', unsafe_allow_html=True)
        st_col, st_acc, st_ml = st.tabs(["College Profile", "Principal Account Security", "ML & Thresholds Governance"])

        with st_col:
            profile = repo.get_college_profile(auth_ctx)
            with st.container(border=True):
                render_html(f'<div class="card-heading">Institution Profile &mdash; <code>{profile["college_code"]}</code> {status_pill_html(profile["status"])}</div>')
                p1, p2, p3 = st.columns(3)
                cn = p1.text_input("Institution Name", value=profile["college_name"], key="p_set_cname")
                ce = p2.text_input("Official Email", value=profile["email"], key="p_set_cemail")
                ca = p3.text_input("Campus Address", value=profile["address"], key="p_set_caddr")
                if st.button("Save College Profile", key="btn_p_set_col", type="primary"):
                    try:
                        upd = repo.update_own_college_profile(auth_ctx, cn, ce, ca)
                        st.session_state.user["college_name"] = upd["college_name"]
                        st.success(f"Updated college profile to '{upd['college_name']}'.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with st_acc:
            with st.container(border=True):
                render_html('<div class="card-heading">Change Principal Password</div>')
                cp = st.text_input("Current Password", type="password", key="p_sec_cur")
                np1 = st.text_input("New Password (min 8 chars)", type="password", key="p_sec_new")
                np2 = st.text_input("Confirm New Password", type="password", key="p_sec_cnf")
                if st.button("Update My Password", key="btn_p_sec_pwd", type="primary"):
                    ok, msg = repo.change_own_password(auth_ctx, cp, np1, np2)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

        with st_ml:
            ml_training_views.render_principal_thresholds_governance_tab(
                user=user,
                auth_ctx=auth_ctx,
                college_id=college_id,
                thresholds=thresholds,
                database=database,
                ml_engine=ml_engine,
            )

    render_html('<div class="footer-note">SISTec-R Principal Administration &bull; Student IDs are anonymised. Estimates support academic interventions.</div>')