"""
Phase G6 Faculty Performance Prediction Workspace (7 Functional Tabs) &
Read-Only Prediction Governance Views for HOD / Principal.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend import ml_explainer
from backend import ml_prediction_service as pred_svc
from backend import repositories as repo
from ui.shared import (
    chip_html,
    dataframe_to_excel_bytes,
    render_html,
    sanitize_df_for_spreadsheet,
)


def _kpi_card_html(title: str, value: Any, subtext: str = "", accent: str = "#1B2340") -> str:
    val_str = str(value)
    if len(val_str) > 22:
        num_style = f"color:{accent}; font-size:13.5px; line-height:1.3; word-break:break-word; overflow-wrap:anywhere;"
    elif len(val_str) >= 12:
        num_style = f"color:{accent}; font-size:17px; line-height:1.25; word-break:normal; overflow-wrap:break-word;"
    elif len(val_str) >= 6:
        num_style = f"color:{accent}; font-size:20px; line-height:1.2; word-break:normal;"
    else:
        num_style = f"color:{accent};"
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-title">{html.escape(str(title))}</div>'
        f'<div class="kpi-number" style="{num_style}">{html.escape(val_str)}</div>'
        f'<div class="kpi-subtext" style="font-size:11.5px; color:#64748B; margin-top:4px; overflow-wrap:anywhere;">{html.escape(str(subtext))}</div>'
        f'</div>'
    )


def _render_no_active_model_banner(res: dict[str, Any], nav_key_prefix: str = "pred_nav") -> None:
    st.error(f"**{pred_svc.NO_ACTIVE_MODEL_MSG}**")
    st.caption(
        f"Scope: `{res.get('scope_key', 'N/A')}` | Diagnostic: {res.get('reason', 'No model activated for this exact deployment scope.')}"
    )
    n1, n2, _ = st.columns([1.2, 1.4, 2.0])
    if n1.button("Go to Model Training", key=f"{nav_key_prefix}_to_train", use_container_width=True):
        st.session_state["active_tab"] = "Model Training"
        st.rerun()
    if n2.button("Manage Model Registry", key=f"{nav_key_prefix}_to_reg", use_container_width=True):
        st.session_state["active_tab"] = "Model Training"
        st.rerun()


def render_performance_prediction_view(
    user: dict,
    role: str,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    ml_engine,
):
    """Phase G6: Complete 7-Tab Faculty Performance Prediction & Evaluation Workspace."""
    st.markdown('<div class="page-title">Performance Prediction Workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Pre-examination AI performance predictions using active, scope-verified ML models to guide early academic support.</div>',
        unsafe_allow_html=True,
    )

    render_html(
        """
        <div class="info-strip">
            <strong>Academic Support Notice:</strong> Pre-exam predictions exclude target final examination marks and support
            timely instructional intervention. Predictions are probabilistic estimates — never guaranteed outcomes and never
            the basis for automated academic penalties. Global/Local SHAP &amp; Personalized What-If Analysis explain learned model associations only.
        </div>
        """
    )

    assign_df = repo.list_accessible_assignments_df(auth_ctx)
    if assign_df.empty:
        st.warning("No active Class & Subject assignments are linked to your Faculty account yet. Contact your HOD to receive subject assignments.")
        return

    sess_df = repo.list_academic_sessions_df(auth_ctx)
    sess_opts = (
        {f"{r['session_name']}{' (Current)' if r['is_current'] else ''}": int(r["session_id"]) for _, r in sess_df.iterrows()}
        if not sess_df.empty
        else {}
    )

    with st.container(border=True):
        render_html('<div class="card-heading">Authorized Academic Scope Selector</div>')
        cs_options = {
            f"{r['department_name']} · {r['class_name']} (Sem {r['semester']}, Sec {r['section']}) — {r['subject_name']} [{r['subject_code']}]": (
                int(r["class_id"]),
                int(r["subject_id"]),
                int(r["session_id"]),
            )
            for _, r in assign_df.iterrows()
        }
        sc1, sc2 = st.columns([1.8, 1.0])
        chosen_lbl = sc1.selectbox("Assigned Department / Class / Subject", list(cs_options.keys()), key="g6_scope_cs")
        sel_class_id, sel_subject_id, cls_sess_id = cs_options[chosen_lbl]

        if sess_opts:
            s_labels = list(sess_opts.keys())
            s_ids = list(sess_opts.values())
            cur_idx = s_ids.index(cls_sess_id) if cls_sess_id in s_ids else 0
            chosen_sess_lbl = sc2.selectbox("Prediction Academic Session", s_labels, index=cur_idx, key="g6_scope_sess")
            sel_session_id = sess_opts[chosen_sess_lbl]
        else:
            sel_session_id = cls_sess_id
            sc2.text_input("Prediction Session", value="Active Session", disabled=True)

    active_res = pred_svc.resolve_prediction_model(
        auth_ctx,
        class_id=sel_class_id,
        subject_id=sel_subject_id,
        session_id=sel_session_id,
    )
    scope_meta = active_res["scope"]

    if active_res["available"]:
        mr = active_res["model_record"]
        tr_sid = mr.get("training_session_id")
        dp_sid = mr.get("deployed_session_id")
        sess_note = (
            f"Trained Session #{tr_sid} -> Authorized Deployment Session #{dp_sid}"
            if tr_sid and dp_sid and tr_sid != dp_sid
            else f"Session: {scope_meta['session_name']}"
        )
        cal_lbl = "Calibrated Probabilities Available" if mr.get("probabilities_calibrated") else "Confidence: N/A (Uncalibrated Model)"
        st.success(
            f"**Active Verified Model:** `{mr['model_name']}` (`{mr['model_version']}`) | "
            f"**Dataset:** `{mr['dataset_reference']} v{mr['dataset_version']}` | **{sess_note}** | `{cal_lbl}`"
        )
    else:
        _render_no_active_model_banner(active_res, "g6_top")

    # Fetch scoped data once for overview, results, alerts, history & evaluation tabs
    preds_all_df = pred_svc.list_scoped_predictions_df(
        auth_ctx,
        class_id=sel_class_id,
        subject_id=sel_subject_id,
        session_id=sel_session_id,
    )
    roster_df = pred_svc.list_authorized_class_students_df(auth_ctx, sel_class_id, sel_subject_id)

    t1, t2, t3, t4, t5, t6, t7, t8, t9 = st.tabs([
        "1. Prediction Overview",
        "2. Single Student Prediction",
        "3. Batch Prediction",
        "4. Prediction Results",
        "5. Early Warning & Risk Alerts",
        "6. Prediction History",
        "7. Actual vs Predicted Performance",
        "8. Individual Prediction Explanation",
        "9. What-If Analysis & Academic Support",
    ])

    # =========================================================================
    # TAB 1: PREDICTION OVERVIEW
    # =========================================================================
    with t1:
        total_students = int(len(roster_df))
        uniq_eval = int(preds_all_df["student_code"].nunique()) if not preds_all_df.empty else 0
        total_events = int(len(preds_all_df))
        awaiting = max(0, total_students - uniq_eval)

        latest_per_stu = (
            preds_all_df.drop_duplicates(subset=["student_code"], keep="first")
            if not preds_all_df.empty
            else pd.DataFrame()
        )
        good_n = int((latest_per_stu["predicted_category"] == "Good").sum()) if not latest_per_stu.empty else 0
        avg_n = int((latest_per_stu["predicted_category"] == "Average").sum()) if not latest_per_stu.empty else 0
        risk_n = int((latest_per_stu["predicted_category"] == "At Risk").sum()) if not latest_per_stu.empty else 0
        pending_rev_n = int((preds_all_df["review_status"] == "Pending Review").sum()) if not preds_all_df.empty else 0
        avg_comp = f"{float(preds_all_df['feature_completeness_pct'].mean()):.1f}%" if not preds_all_df.empty else "N/A"
        latest_ts = str(preds_all_df.iloc[0]["created_at"])[:16] if not preds_all_df.empty else "None Yet"
        rel_lbl = (
            ("Calibrated" if active_res["model_record"].get("probabilities_calibrated") else "Uncalibrated (N/A Prob)")
            if active_res["available"]
            else "No Active ML Model"
        )

        st.caption(
            f"**Scope:** {scope_meta['department_name']} · {scope_meta['class_name']} (Sem {scope_meta['semester']} Sec {scope_meta['section']}) · "
            f"{scope_meta['subject_name']} ({scope_meta['subject_code']}) · Session `{scope_meta['session_name']}`"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(_kpi_card_html("Students in Scope", total_students, "Active class roster", "#1B2340"), unsafe_allow_html=True)
        k2.markdown(_kpi_card_html("Unique Students Evaluated", uniq_eval, f"{total_events} total prediction records", "#2563EB"), unsafe_allow_html=True)
        k3.markdown(_kpi_card_html("Students Awaiting Prediction", awaiting, "No prediction recorded yet", "#D97706" if awaiting > 0 else "#0D9488"), unsafe_allow_html=True)
        k4.markdown(_kpi_card_html("Latest Prediction", latest_ts, f"Completeness: {avg_comp}", "#1B2340"), unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(_kpi_card_html("Good (Latest / Student)", good_n, "Predicted Good standing", "#0D9488"), unsafe_allow_html=True)
        m2.markdown(_kpi_card_html("Average (Latest / Student)", avg_n, "Moderate support check", "#D97706"), unsafe_allow_html=True)
        m3.markdown(_kpi_card_html("At Risk (Latest / Student)", risk_n, f"Pending Reviews: {pending_rev_n}", "#B91C1C"), unsafe_allow_html=True)
        m4.markdown(
            _kpi_card_html(
                "Active Model & Reliability",
                active_res["model_record"]["model_version"] if active_res["available"] else "None Active",
                rel_lbl,
                "#0D9488" if active_res["available"] else "#64748B",
            ),
            unsafe_allow_html=True,
        )

        if preds_all_df.empty:
            st.info("No prediction records exist for this scope yet. Use Tab `2. Single Student Prediction` or `3. Batch Prediction` to evaluate students.")
        else:
            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                with st.container(border=True):
                    render_html('<div class="card-heading">Unique Student Category Distribution (Latest Event)</div>')
                    cat_df = latest_per_stu["predicted_category"].value_counts().reset_index()
                    cat_df.columns = ["Predicted Category", "Unique Students"]
                    fig_cat = px.pie(
                        cat_df,
                        names="Predicted Category",
                        values="Unique Students",
                        hole=0.48,
                        color="Predicted Category",
                        color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                        height=280,
                    )
                    fig_cat.update_layout(margin=dict(t=10, b=10, l=10, r=10))
                    st.plotly_chart(fig_cat, use_container_width=True, key="g6_ov_pie")
            with c_right:
                with st.container(border=True):
                    render_html('<div class="card-heading">Prediction Event Trend Over Time</div>')
                    trend = preds_all_df.groupby(["prediction_date", "predicted_category"]).size().reset_index(name="Predictions")
                    if len(trend["prediction_date"].unique()) >= 1:
                        fig_tr = px.bar(
                            trend,
                            x="prediction_date",
                            y="Predictions",
                            color="predicted_category",
                            barmode="stack",
                            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                            height=280,
                        )
                        fig_tr.update_layout(margin=dict(t=10, b=20, l=10, r=10), xaxis_title="Prediction Date")
                        st.plotly_chart(fig_tr, use_container_width=True, key="g6_ov_trend")
                    else:
                        st.info("Insufficient dates for prediction trend plot.")

    # =========================================================================
    # TAB 2: SINGLE STUDENT PREDICTION
    # =========================================================================
    with t2:
        with st.container(border=True):
            render_html('<div class="card-heading">Single Student Pre-Exam Prediction</div>')
            if not active_res["available"]:
                _render_no_active_model_banner(active_res, "g6_single")
            elif roster_df.empty:
                st.warning(f"No active students are enrolled in `{scope_meta['class_name']}` yet. Ask HOD to enroll students in Student Management first.")
            else:
                stu_opts = {
                    f"{r['student_code']} ({'Has Pre-Exam Record' if r['has_record'] else 'Enter Features'})": r
                    for _, r in roster_df.iterrows()
                }
                picked_stu_lbl = st.selectbox("Select Enrolled Student (Anonymised ID)", list(stu_opts.keys()), key="g6_single_stu")
                srow = stu_opts[picked_stu_lbl]

                def_att = float(srow["attendance"]) if pd.notna(srow["attendance"]) else 75.0
                def_i1 = float(srow["internal_1"]) if pd.notna(srow["internal_1"]) else 18.0
                def_i2 = float(srow["internal_2"]) if pd.notna(srow["internal_2"]) else 27.0
                def_asn = float(srow["assignment"]) if pd.notna(srow["assignment"]) else 7.5
                def_prac = float(srow["practical"]) if pd.notna(srow["practical"]) else 36.0
                def_prev = float(srow["previous_performance"]) if pd.notna(srow["previous_performance"]) else 68.0
                def_bk = int(srow["previous_backlogs"] or 0)

                f_cols = set(active_res["model_record"].get("feature_schema") or [])
                in1, in2, in3 = st.columns(3)
                in_att = in1.number_input("Attendance (%)", 0.0, 100.0, def_att, 0.5, key=f"g6_s_att_{srow['student_code']}")
                in_i1 = in2.number_input("Internal Test 1 (0-28)", 0.0, 28.0, def_i1, 0.5, key=f"g6_s_i1_{srow['student_code']}")
                in_i2 = in3.number_input("Internal Test 2 (0-42)", 0.0, 42.0, def_i2, 0.5, key=f"g6_s_i2_{srow['student_code']}")

                in4, in5, in6 = st.columns(3)
                in_asn = in4.number_input("Assignment (0-10)", 0.0, 10.0, def_asn, 0.5, key=f"g6_s_asn_{srow['student_code']}")
                in_prac = in5.number_input("Practical (0-50)", 0.0, 50.0, def_prac, 0.5, key=f"g6_s_prac_{srow['student_code']}")
                in_qz = (
                    in6.number_input("Quiz Marks (0-10, optional)", 0.0, 10.0, 7.0, 0.5, key=f"g6_s_qz_{srow['student_code']}")
                    if ("quiz_marks" in f_cols or "quiz_pct" in f_cols)
                    else None
                )

                in7, in8, in9 = st.columns(3)
                in_prev = in7.number_input("Previous Performance (%)", 0.0, 100.0, def_prev, 0.5, key=f"g6_s_prev_{srow['student_code']}")
                in_bk = in8.number_input("Previous Backlogs", 0, 25, def_bk, 1, key=f"g6_s_bk_{srow['student_code']}")
                in_exam = in9.text_input("Target Examination", value="End-Semester Examination", key="g6_s_exam")

                mr = active_res["model_record"]
                st.caption(
                    f"Model Preview: `{mr['model_name']}` (`{mr['model_version']}`) | Schema Features: `{', '.join(mr['feature_schema'])}` | "
                    f"Calibration: `{'Available' if mr['probabilities_calibrated'] else 'N/A (Uncalibrated)'}`"
                )

                if st.button("Generate Single Student Prediction", type="primary", key="g6_btn_single_pred"):
                    try:
                        feats = {
                            "attendance": in_att,
                            "internal_1": in_i1,
                            "internal_2": in_i2,
                            "assignment_marks": in_asn,
                            "practical_marks": in_prac,
                            "previous_performance": in_prev,
                            "previous_backlogs": in_bk,
                        }
                        if in_qz is not None:
                            feats["quiz_marks"] = in_qz
                        res_s = pred_svc.run_single_student_prediction(
                            auth_ctx,
                            class_id=sel_class_id,
                            subject_id=sel_subject_id,
                            session_id=sel_session_id,
                            student_id_or_code=str(srow["student_code"]),
                            features=feats,
                            target_exam=in_exam,
                            record_id=int(srow["record_id"]) if pd.notna(srow["record_id"]) else None,
                        )
                        st.session_state["g6_last_single_result"] = res_s
                        if res_s.get("success"):
                            st.success(f"Saved immutable prediction snapshot #{res_s['prediction_id']} for `{res_s['student_code']}`.")
                            st.rerun()
                        else:
                            st.warning(res_s.get("message", "Prediction could not be generated."))
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")

                last_res = st.session_state.get("g6_last_single_result")
                if last_res and last_res.get("success"):
                    with st.container(border=True):
                        render_html('<div class="card-heading">Generated Prediction Outcome Snapshot</div>')
                        r_l, r_r = st.columns(2, gap="medium")
                        with r_l:
                            st.markdown(f"**Student Reference:** `{last_res['student_code']}`", unsafe_allow_html=False)
                            render_html(f"<div>Predicted Category: {chip_html(last_res['predicted_category'])}</div>")
                            conf_txt = f"{last_res['confidence']:.1f}%" if last_res.get("confidence_available") else "N/A (Calibrated probabilities unavailable)"
                            exp_marks = f"{last_res['expected_final_marks']:.1f}" if last_res.get("expected_final_marks") is not None else "N/A (No evaluated regressor)"
                            st.markdown(
                                f"- **Confidence Availability:** `{conf_txt}`  \n"
                                f"- **Model Version:** `{last_res['model_name']} ({last_res['model_version']})`  \n"
                                f"- **Feature Completeness:** `{last_res['feature_completeness_pct']:.1f}%`  \n"
                                f"- **Optional Est. Final Marks:** `{exp_marks}`  \n"
                                f"- **Review Status:** `{last_res['review_status']}`  \n"
                                f"- **Timestamp / Cutoff:** `{last_res['prediction_timestamp']}`"
                            )
                        with r_r:
                            probs = last_res.get("probabilities")
                            if last_res.get("confidence_available") and isinstance(probs, dict) and probs:
                                p_df = pd.DataFrame([
                                    {"Category": c, "Probability (%)": float(probs.get(c, 0.0))}
                                    for c in ("Good", "Average", "At Risk")
                                ])
                                fig_p = px.bar(
                                    p_df, x="Probability (%)", y="Category", orientation="h", color="Category",
                                    text="Probability (%)",
                                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                                    height=200,
                                )
                                fig_p.update_layout(showlegend=False, xaxis_range=[0, 108], margin=dict(t=8, b=8, l=8, r=16))
                                fig_p.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                                st.plotly_chart(fig_p, use_container_width=True, key="g6_single_prob_bar")
                            else:
                                st.info("**Probability Breakdown: N/A** — Active model is uncalibrated; probability percentages are suppressed to prevent misleading confidence.")
                        if last_res.get("warnings"):
                            st.warning("Reliability / Limitations: " + " | ".join(last_res["warnings"]))

    # =========================================================================
    # TAB 3: BATCH PREDICTION
    # =========================================================================
    with t3:
        with st.container(border=True):
            render_html('<div class="card-heading">Batch Prediction (Pinned Model &amp; Idempotent Execution)</div>')
            tmpl_df = pred_svc.get_current_prediction_template_df(scope_meta)
            dl1, dl2, _ = st.columns([1.2, 1.2, 2.0])
            dl1.download_button(
                "Download Current Template (CSV)",
                data=sanitize_df_for_spreadsheet(tmpl_df).to_csv(index=False).encode("utf-8"),
                file_name=f"current_prediction_template_{scope_meta['subject_code']}.csv",
                mime="text/csv",
                key="g6_dl_tmpl_csv",
                use_container_width=True,
            )
            dl2.download_button(
                "Download Current Template (XLSX)",
                data=dataframe_to_excel_bytes(tmpl_df, "Prediction_Template"),
                file_name=f"current_prediction_template_{scope_meta['subject_code']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="g6_dl_tmpl_xlsx",
                use_container_width=True,
            )

            if not active_res["available"]:
                _render_no_active_model_banner(active_res, "g6_batch")
            else:
                b_src = st.radio(
                    "Input Data Source",
                    ["Upload Current CSV / Excel", "Load Existing Class Pre-Exam Records"],
                    horizontal=True,
                    key="g6_batch_src",
                )
                b_exam = st.text_input("Batch Target Examination", value="End-Semester Examination", key="g6_batch_exam")

                raw_batch_df = None
                src_type = "csv"
                src_name = "existing_class_records"
                payload_sig = ""

                if b_src == "Upload Current CSV / Excel":
                    up_b = st.file_uploader("Upload Current Student Pre-Exam File", type=["csv", "xlsx"], key="g6_batch_file")
                    if up_b is not None:
                        src_name = up_b.name
                        raw_bytes = up_b.getvalue()
                        if up_b.name.lower().endswith(".csv"):
                            raw_batch_df = pd.read_csv(io.BytesIO(raw_bytes))
                            src_type = "csv"
                        else:
                            raw_batch_df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
                            src_type = "xlsx"
                        payload_sig = hashlib.sha256(raw_bytes).hexdigest()[:16]
                else:
                    raw_batch_df = pred_svc.load_existing_records_for_batch(
                        auth_ctx, class_id=sel_class_id, subject_id=sel_subject_id, session_id=sel_session_id
                    )
                    src_type = "academic_records"
                    src_name = f"{scope_meta['class_name']}_{scope_meta['subject_code']}_records"
                    if not raw_batch_df.empty:
                        payload_sig = hashlib.sha256(raw_batch_df.to_csv(index=False).encode("utf-8")).hexdigest()[:16]
                    else:
                        st.info("No saved pre-exam academic records found for this class & subject yet.")

                if raw_batch_df is not None and not raw_batch_df.empty:
                    val_res = pred_svc.validate_prediction_batch_df(
                        auth_ctx,
                        raw_batch_df,
                        class_id=sel_class_id,
                        subject_id=sel_subject_id,
                        session_id=sel_session_id,
                        active_model_res=active_res,
                    )
                    vst = val_res["stats"]
                    st.markdown(
                        f"**Validation Preview:** Total=`{vst['total_rows']}` | Valid=`{vst['valid_rows']}` | "
                        f"Invalid=`{vst['invalid_rows']}` | Duplicates=`{vst['duplicate_rows']}` | Collisions=`{vst['collision_rows']}`"
                    )
                    for bw in val_res["warnings"]:
                        st.warning(bw)
                    for be in val_res["blocking_errors"]:
                        st.error(be)

                    if not val_res["errors_df"].empty:
                        st.error("Invalid / Rejected Rows Found (never silently discarded):")
                        st.dataframe(val_res["errors_df"], use_container_width=True, hide_index=True)
                        err_dl1, err_dl2, _ = st.columns([1.2, 1.2, 2.0])
                        err_dl1.download_button(
                            "Download Validation Errors (CSV)",
                            data=sanitize_df_for_spreadsheet(val_res["errors_df"]).to_csv(index=False).encode("utf-8"),
                            file_name="prediction_validation_errors.csv",
                            mime="text/csv",
                            key="g6_dl_err_csv",
                            use_container_width=True,
                        )
                        err_dl2.download_button(
                            "Download Validation Errors (XLSX)",
                            data=dataframe_to_excel_bytes(val_res["errors_df"], "Validation_Errors"),
                            file_name="prediction_validation_errors.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key="g6_dl_err_xlsx",
                            use_container_width=True,
                        )

                    if not val_res["valid_df"].empty:
                        with st.expander(f"Preview Validated Pre-Exam Rows ({len(val_res['valid_df'])})", expanded=False):
                            prev_cols = [c for c in ["student_code", "attendance", "internal_1", "internal_2", "assignment_marks", "practical_marks", "feature_completeness_pct"] if c in val_res["valid_df"].columns]
                            st.dataframe(val_res["valid_df"][prev_cols], use_container_width=True, hide_index=True)

                        mr = active_res["model_record"]
                        idem_key = f"{user['user_id']}:{sel_class_id}:{sel_subject_id}:{sel_session_id}:{mr['model_version']}:{b_exam}:{payload_sig}"
                        if st.button(f"Generate Batch Predictions ({len(val_res['valid_df'])} valid students)", type="primary", key="g6_btn_run_batch"):
                            prog = st.progress(20, text="Validating active pinned model and features...")
                            res_b = pred_svc.run_batch_student_prediction(
                                auth_ctx,
                                raw_batch_df,
                                class_id=sel_class_id,
                                subject_id=sel_subject_id,
                                session_id=sel_session_id,
                                target_exam=b_exam,
                                source_type=src_type,
                                file_name=src_name,
                                idempotency_key=idem_key,
                            )
                            prog.progress(100, text="Completed pinned batch prediction.")
                            st.session_state["g6_last_batch_res"] = res_b
                            if res_b.get("success"):
                                st.success(res_b["message"])
                                st.rerun()
                            else:
                                st.error(res_b.get("message", "Batch prediction failed."))

                last_b = st.session_state.get("g6_last_batch_res")
                if last_b and last_b.get("success"):
                    st.info(
                        f"**Last Batch Summary (`{last_b['batch_id']}`):** Model=`{last_b['model_name']} ({last_b['model_version']})` | "
                        f"Valid=`{last_b['valid_rows']}` | Invalid=`{last_b['invalid_rows']}` | "
                        f"Good=`{last_b['good_count']}` | Average=`{last_b['average_count']}` | At Risk=`{last_b['at_risk_count']}`"
                    )

    # =========================================================================
    # TAB 4: PREDICTION RESULTS
    # =========================================================================
    with t4:
        with st.container(border=True):
            render_html('<div class="card-heading">Searchable &amp; Filterable Prediction Results (Pre-Exam Estimates Only)</div>')
            scoped_all = pred_svc.list_scoped_predictions_df(auth_ctx)
            if scoped_all.empty:
                st.info("No prediction records exist across your authorized assignments yet.")
            else:
                f1, f2, f3, f4 = st.columns(4)
                fc_cat = f1.selectbox("Predicted Category", ["All", "Good", "Average", "At Risk"], key="g6_res_cat")
                fc_sess = f2.selectbox("Session", ["All"] + sorted(scoped_all["academic_session"].unique().tolist()), key="g6_res_sess")
                fc_cls = f3.selectbox("Class", ["All"] + sorted(scoped_all["class_name"].unique().tolist()), key="g6_res_cls")
                fc_sub = f4.selectbox("Subject", ["All"] + sorted(scoped_all["subject"].unique().tolist()), key="g6_res_sub")

                f5, f6, f7, f8 = st.columns(4)
                fc_ver = f5.selectbox("Model Version", ["All"] + sorted(scoped_all["model_version"].unique().tolist()), key="g6_res_ver")
                fc_rev = f6.selectbox("Review Status", ["All"] + pred_svc.REVIEW_STATUSES, key="g6_res_rev")
                fc_date = f7.selectbox("Prediction Date", ["All"] + sorted(scoped_all["prediction_date"].unique().tolist(), reverse=True), key="g6_res_dt")
                fc_q = f8.text_input("Search Student ID", placeholder="S-...", key="g6_res_q")

                flt_r = scoped_all.copy()
                if fc_cat != "All":
                    flt_r = flt_r[flt_r["predicted_category"] == fc_cat]
                if fc_sess != "All":
                    flt_r = flt_r[flt_r["academic_session"] == fc_sess]
                if fc_cls != "All":
                    flt_r = flt_r[flt_r["class_name"] == fc_cls]
                if fc_sub != "All":
                    flt_r = flt_r[flt_r["subject"] == fc_sub]
                if fc_ver != "All":
                    flt_r = flt_r[flt_r["model_version"] == fc_ver]
                if fc_rev != "All":
                    flt_r = flt_r[flt_r["review_status"] == fc_rev]
                if fc_date != "All":
                    flt_r = flt_r[flt_r["prediction_date"] == fc_date]
                if fc_q.strip():
                    flt_r = flt_r[flt_r["student_code"].str.lower().str.contains(fc_q.strip().lower(), na=False)]

                show_cols = [
                    "prediction_id", "student_code", "department", "class_name", "semester", "section", "subject",
                    "attendance", "predicted_category", "confidence_display", "feature_completeness_pct",
                    "model_version", "prediction_date", "review_status", "reliability_notes",
                ]
                disp_r = flt_r[[c for c in show_cols if c in flt_r.columns]]
                st.dataframe(disp_r, use_container_width=True, hide_index=True)

                if not flt_r.empty:
                    rc1, rc2 = st.columns(2, gap="medium")
                    with rc1:
                        fig_sc = px.scatter(
                            flt_r,
                            x="attendance",
                            y="feature_completeness_pct",
                            color="predicted_category",
                            hover_data=["student_code", "class_name", "subject", "model_version"],
                            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                            title="Attendance vs Completeness by Predicted Category",
                            height=270,
                        )
                        st.plotly_chart(fig_sc, use_container_width=True, key="g6_res_scatter")
                    with rc2:
                        sub_grp = flt_r.groupby(["subject", "predicted_category"]).size().reset_index(name="Count")
                        fig_sg = px.bar(
                            sub_grp,
                            x="subject",
                            y="Count",
                            color="predicted_category",
                            barmode="group",
                            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                            title="Subject-Wise Prediction Summary",
                            height=270,
                        )
                        st.plotly_chart(fig_sg, use_container_width=True, key="g6_res_subj_bar")

                    rep_dl = pred_svc.generate_prediction_report_downloads(
                        auth_ctx,
                        "Class Prediction Results Report",
                        disp_r,
                        {
                            "actor_name": user.get("full_name", user.get("username")),
                            "session": fc_sess,
                            "class_name": fc_cls,
                            "subject": fc_sub,
                            "model_version": fc_ver,
                            "dataset_source": "Pre-Exam Prediction Snapshots",
                        },
                    )
                    ed1, ed2, ed3 = st.columns(3)
                    ed1.download_button("Download Prediction Report (CSV)", rep_dl["csv"], "class_prediction_report.csv", "text/csv", key="g6_res_csv", use_container_width=True)
                    ed2.download_button("Download Prediction Report (Excel)", rep_dl["xlsx"], "class_prediction_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g6_res_xlsx", use_container_width=True)
                    ed3.download_button("Download Prediction Report (PDF)", rep_dl["pdf"], "class_prediction_report.pdf", "application/pdf", key="g6_res_pdf", use_container_width=True)

    # =========================================================================
    # TAB 5: EARLY WARNING & RISK ALERTS
    # =========================================================================
    with t5:
        with st.container(border=True):
            render_html('<div class="card-heading">Early Warning &amp; Supportive Academic Review Queue</div>')
            st.caption("Faculty review is required before assigning interventions. Alerts are deduplicated per prediction event and never trigger punitive actions.")
            alerts_df = preds_all_df[preds_all_df["predicted_category"].isin(["At Risk", "Average"])].copy() if not preds_all_df.empty else pd.DataFrame()
            if alerts_df.empty:
                st.info("Zero At-Risk or Average support alerts recorded for the selected scope yet.")
            else:
                a_cols = [
                    "prediction_id", "student_code", "predicted_category", "model_version", "feature_completeness_pct",
                    "review_status", "intervention_status", "reliability_notes", "main_reason", "created_at",
                ]
                st.dataframe(alerts_df[[c for c in a_cols if c in alerts_df.columns]], use_container_width=True, hide_index=True)

                pick_pid = st.selectbox(
                    "Select Prediction Alert to Review",
                    options=alerts_df["prediction_id"].tolist(),
                    format_func=lambda pid: (
                        f"Pred #{pid} | {alerts_df.loc[alerts_df['prediction_id'] == pid, 'student_code'].iloc[0]} — "
                        f"[{alerts_df.loc[alerts_df['prediction_id'] == pid, 'predicted_category'].iloc[0]}] "
                        f"({alerts_df.loc[alerts_df['prediction_id'] == pid, 'review_status'].iloc[0]})"
                    ),
                    key="g6_ew_pick",
                )
                sel_a = alerts_df[alerts_df["prediction_id"] == pick_pid].iloc[0]
                st.markdown(f"**Context:** `{sel_a['department']} · {sel_a['class_name']} · {sel_a['subject']}` | **Model:** `{sel_a['model_version']}`")
                st.markdown(f"**Support Note:** {sel_a['main_reason']}")

                rv_status = st.selectbox("Faculty Review Decision", pred_svc.REVIEW_STATUSES, index=1, key=f"g6_ew_stat_{pick_pid}")
                rv_notes = st.text_area("Faculty Review Notes", value=str(sel_a.get("review_notes") or ""), key=f"g6_ew_notes_{pick_pid}")
                create_iv = st.checkbox("Assign Supportive Academic Intervention / Mentoring Plan", key=f"g6_ew_mk_iv_{pick_pid}")
                iv_plan = st.text_input("Supportive Action Plan (required if assigning mentoring)", placeholder="e.g., Weekly tutorial & attendance check-in", key=f"g6_ew_plan_{pick_pid}") if create_iv else ""
                iv_fdate = st.text_input("Follow-up Target Date (YYYY-MM-DD)", placeholder="2026-12-20", key=f"g6_ew_fdt_{pick_pid}") if create_iv else ""

                if st.button("Save Review / Early-Warning Update", type="primary", key=f"g6_btn_ew_save_{pick_pid}"):
                    try:
                        pred_svc.review_prediction_and_alert(
                            auth_ctx,
                            int(pick_pid),
                            review_status=rv_status,
                            review_notes=rv_notes,
                            create_intervention=create_iv,
                            action_plan=iv_plan,
                            follow_up_date=iv_fdate,
                        )
                        st.success(f"Updated early-warning review for Prediction #{pick_pid}.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

                ew_dl = pred_svc.generate_prediction_report_downloads(
                    auth_ctx,
                    "Academic Support Review Report",
                    alerts_df[[c for c in a_cols if c in alerts_df.columns]],
                    {
                        "actor_name": user.get("full_name", user.get("username")),
                        "session": scope_meta["session_name"],
                        "class_name": scope_meta["class_name"],
                        "subject": scope_meta["subject_name"],
                        "model_version": active_res["model_record"]["model_version"] if active_res["available"] else "Multiple",
                        "dataset_source": "Early Warning Review Queue",
                    },
                )
                w1, w2, w3 = st.columns(3)
                w1.download_button("Support Review CSV", ew_dl["csv"], "academic_support_review.csv", "text/csv", key="g6_ew_csv", use_container_width=True)
                w2.download_button("Support Review Excel", ew_dl["xlsx"], "academic_support_review.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g6_ew_xlsx", use_container_width=True)
                w3.download_button("Support Review PDF", ew_dl["pdf"], "academic_support_review.pdf", "application/pdf", key="g6_ew_pdf", use_container_width=True)

    # =========================================================================
    # TAB 6: PREDICTION HISTORY
    # =========================================================================
    with t6:
        with st.container(border=True):
            render_html('<div class="card-heading">Immutable Prediction Snapshot History</div>')
            st.caption("Re-predictions append new versioned snapshots and never overwrite historical prediction records.")
            if preds_all_df.empty:
                st.info("No prediction snapshots recorded in this scope yet.")
            else:
                h_cols = [
                    "prediction_id", "batch_id", "student_code", "target_exam", "academic_session",
                    "model_id", "model_version", "dataset_version", "feature_schema_version", "target_policy_version",
                    "predicted_category", "confidence_display", "feature_completeness_pct",
                    "data_cutoff_at", "review_status", "created_at",
                ]
                hist_disp = preds_all_df[[c for c in h_cols if c in preds_all_df.columns]]
                st.dataframe(hist_disp, use_container_width=True, hide_index=True)

                if hist_disp["student_code"].nunique() >= 1:
                    sel_stu_h = st.selectbox(
                        "Inspect Student Longitudinal Snapshots (Same Subject & Scope)",
                        options=sorted(hist_disp["student_code"].unique().tolist()),
                        key="g6_hist_stu_pick",
                    )
                    stu_traj = hist_disp[hist_disp["student_code"] == sel_stu_h]
                    st.dataframe(stu_traj, use_container_width=True, hide_index=True)

                h_dl = pred_svc.generate_prediction_report_downloads(
                    auth_ctx,
                    "Prediction History Audit Report",
                    hist_disp,
                    {
                        "actor_name": user.get("full_name", user.get("username")),
                        "session": scope_meta["session_name"],
                        "class_name": scope_meta["class_name"],
                        "subject": scope_meta["subject_name"],
                        "model_version": "All Recorded Versions",
                        "dataset_source": "Immutable Prediction History",
                    },
                )
                hd1, hd2, hd3 = st.columns(3)
                hd1.download_button("Prediction History CSV", h_dl["csv"], "prediction_history_report.csv", "text/csv", key="g6_hist_csv", use_container_width=True)
                hd2.download_button("Prediction History Excel", h_dl["xlsx"], "prediction_history_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g6_hist_xlsx", use_container_width=True)
                hd3.download_button("Prediction History PDF", h_dl["pdf"], "prediction_history_report.pdf", "application/pdf", key="g6_hist_pdf", use_container_width=True)

    # =========================================================================
    # TAB 7: ACTUAL VS PREDICTED PERFORMANCE
    # =========================================================================
    with t7:
        with st.container(border=True):
            render_html('<div class="card-heading">Post-Examination Actual Outcomes vs Pre-Examination Predictions</div>')
            st.caption(
                "Record genuine final examination outcomes after exams conclude. Matches strictly against earlier predictions whose cutoff timestamp precedes the outcome date. "
                "Recording actual results never triggers automatic retraining or model activation."
            )

            ar_l, ar_r = st.columns(2, gap="medium")
            with ar_l:
                with st.container(border=True):
                    st.markdown("**Record Single Student Actual Exam Outcome**")
                    if roster_df.empty:
                        st.info("Enroll students in class before recording exam outcomes.")
                    else:
                        a_sid = st.selectbox("Student (Anonymised)", roster_df["student_code"].tolist(), key="g6_ar_sid")
                        a_marks = st.number_input("Final Exam Marks (0-100)", 0.0, 100.0, 72.0, 0.5, key="g6_ar_marks")
                        a_cat = st.selectbox("Verified Outcome Category (or Auto from Institutional Policy)", ["Auto (Policy Threshold)", "Good", "Average", "At Risk"], key="g6_ar_cat")
                        a_exam = st.text_input("Examination Identifier", value="End-Semester Examination", key="g6_ar_exam")
                        a_edate = st.text_input("Target Exam Date (optional YYYY-MM-DD for cutoff verification)", value="", placeholder="e.g., 2026-12-10", key="g6_ar_edate")
                        if st.button("Save Genuine Exam Outcome", type="primary", key="g6_btn_ar_save"):
                            try:
                                saved_ar = pred_svc.record_actual_outcome(
                                    auth_ctx,
                                    class_id=sel_class_id,
                                    subject_id=sel_subject_id,
                                    session_id=sel_session_id,
                                    student_id_or_code=a_sid,
                                    final_marks=a_marks,
                                    actual_category=None if a_cat.startswith("Auto") else a_cat,
                                    target_exam=a_exam,
                                    target_exam_date=a_edate.strip() or None,
                                )
                                st.success(f"Recorded genuine outcome #{saved_ar['result_id']} for `{saved_ar['student_code']}` -> `{saved_ar['actual_category']}`.")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

            with ar_r:
                with st.container(border=True):
                    from backend import upload_validator

                    st.markdown("**Import Batch Final Exam Outcomes (CSV / Excel)**")
                    at1, at2 = st.columns(2)
                    at1.download_button(
                        "Outcome Template (CSV)",
                        data=upload_validator.get_actual_outcome_template_bytes("csv"),
                        file_name="actual_outcomes_template.csv",
                        mime="text/csv",
                        use_container_width=True,
                        key="g6_ar_tpl_csv",
                    )
                    at2.download_button(
                        "Outcome Template (Excel)",
                        data=upload_validator.get_actual_outcome_template_bytes("xlsx"),
                        file_name="actual_outcomes_template.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        key="g6_ar_tpl_xlsx",
                    )
                    ar_file = st.file_uploader("Upload CSV/XLSX (Student_ID, Final_Marks, optional Performance_Label)", type=["csv", "xlsx"], key="g6_ar_file")
                    ar_b_exam = st.text_input("Batch Examination Identifier", value="End-Semester Examination", key="g6_ar_b_exam")
                    if ar_file is not None and st.button("Import Actual Outcomes", key="g6_btn_ar_imp"):
                        try:
                            ar_df = (
                                pd.read_csv(ar_file)
                                if ar_file.name.lower().endswith(".csv")
                                else pd.read_excel(ar_file, engine="openpyxl")
                            )
                            imp_res = pred_svc.import_actual_outcomes_df(
                                auth_ctx,
                                ar_df,
                                class_id=sel_class_id,
                                subject_id=sel_subject_id,
                                session_id=sel_session_id,
                                target_exam=ar_b_exam,
                            )
                            st.success(f"Recorded {imp_res['saved']} outcome(s).")
                            for e in imp_res["errors"][:10]:
                                st.warning(e)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            eval_pol = pred_svc.get_prediction_eval_policy(auth_ctx)
            sel_rule = eval_pol["selection_rule"]
            st.info(
                f"**Pre-Declared Institutional Evaluation Policy (Locked):** `{sel_rule}` — {eval_pol['description']}. "
                "(Cannot be toggled post-hoc by Faculty; configurable pre-evaluation only under Principal governance.)"
            )
            avp = pred_svc.evaluate_actual_vs_predicted(
                auth_ctx,
                class_id=sel_class_id,
                subject_id=sel_subject_id,
                session_id=sel_session_id,
                selection_rule=None,
            )
            for w in avp.get("warnings") or []:
                st.warning(w)

            if avp["metrics"] is None or avp["matched_df"].empty:
                st.info("No matched pre-examination predictions and post-examination actual outcomes available in this scope yet.")
            else:
                am = avp["metrics"]
                ak1, ak2, ak3, ak4, ak5 = st.columns(5)
                ak1.markdown(_kpi_card_html("Matched Sample Size", am["sample_count"], f"Correct: {am['correct_count']} | Wrong: {am['incorrect_count']}", "#1B2340"), unsafe_allow_html=True)
                ak2.markdown(_kpi_card_html("Post-Exam Accuracy", f"{am['accuracy']*100:.1f}%", am["selection_rule"], "#2563EB"), unsafe_allow_html=True)
                ak3.markdown(_kpi_card_html("Macro F1-Score", f"{am['macro_f1']*100:.1f}%", "Equal weight across 3 classes", "#0D9488"), unsafe_allow_html=True)
                ak4.markdown(_kpi_card_html("At-Risk Recall", f"{am['at_risk_recall']*100:.1f}%", "Early warning sensitivity", "#B91C1C"), unsafe_allow_html=True)
                ak5.markdown(_kpi_card_html("Incorrect Count", am["incorrect_count"], "Mismatched predictions", "#D97706"), unsafe_allow_html=True)

                cm_c, pr_c = st.columns(2, gap="medium")
                with cm_c:
                    fig_cm = px.imshow(
                        am["confusion_matrix"],
                        x=am["labels"],
                        y=am["labels"],
                        text_auto=True,
                        color_continuous_scale="Blues",
                        labels={"x": "Predicted (Pre-Exam)", "y": "Actual (Final Exam)"},
                        title="Actual vs Predicted Confusion Matrix",
                    )
                    fig_cm.update_layout(height=310, margin=dict(t=40, b=20, l=20, r=20))
                    st.plotly_chart(fig_cm, use_container_width=True, key="g6_ar_cm")
                with pr_c:
                    pc_rows = [
                        {
                            "Class": lbl,
                            "Precision": am["per_class"][lbl]["precision"],
                            "Recall": am["per_class"][lbl]["recall"],
                            "F1-Score": am["per_class"][lbl]["f1"],
                            "Support": am["per_class"][lbl]["support"],
                        }
                        for lbl in am["labels"]
                    ]
                    st.markdown("**Per-Class Post-Exam Metrics**")
                    st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)

                st.dataframe(avp["matched_df"], use_container_width=True, hide_index=True)

                av_dl = pred_svc.generate_prediction_report_downloads(
                    auth_ctx,
                    "Actual vs Predicted Evaluation Report",
                    avp["matched_df"],
                    {
                        "actor_name": user.get("full_name", user.get("username")),
                        "session": scope_meta["session_name"],
                        "class_name": scope_meta["class_name"],
                        "subject": scope_meta["subject_name"],
                        "model_version": active_res["model_record"]["model_version"] if active_res["available"] else "Recorded Versions",
                        "dataset_source": "Post-Exam Outcome Verification",
                    },
                )
                ad1, ad2, ad3 = st.columns(3)
                ad1.download_button("Actual vs Predicted CSV", av_dl["csv"], "actual_vs_predicted.csv", "text/csv", key="g6_av_csv", use_container_width=True)
                ad2.download_button("Actual vs Predicted Excel", av_dl["xlsx"], "actual_vs_predicted.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g6_av_xlsx", use_container_width=True)
                ad3.download_button("Actual vs Predicted PDF", av_dl["pdf"], "actual_vs_predicted.pdf", "application/pdf", key="g6_av_pdf", use_container_width=True)

    # =========================================================================
    # TAB 8: INDIVIDUAL PREDICTION EXPLANATION (Phase G7)
    # =========================================================================
    with t8:
        with st.container(border=True):
            render_html('<div class="card-heading">Local SHAP Explanation for Immutable Prediction Snapshot</div>')
            st.caption(
                "Explains each saved prediction strictly using the historical model version recorded at prediction time "
                "(never substitutes a newer active model). Reports learned statistical associations — not causation."
            )
            if preds_all_df.empty:
                st.info("No prediction snapshots recorded in this scope yet. Generate a Single or Batch prediction first.")
            else:
                e_c1, e_c2 = st.columns([2.2, 1.0])
                pick_exp_pid = e_c1.selectbox(
                    "Select Student Prediction Snapshot",
                    options=preds_all_df["prediction_id"].tolist(),
                    format_func=lambda pid: (
                        f"Pred #{pid} | {preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'student_code'].iloc[0]} — "
                        f"[{preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'predicted_category'].iloc[0]}] "
                        f"| {preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'model_version'].iloc[0]} "
                        f"({str(preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'created_at'].iloc[0])[:16]})"
                    ),
                    key="g7_exp_pid",
                )
                exp_cls_pick = e_c2.selectbox(
                    "Explained Output Class",
                    options=["At Risk", "Average", "Good"],
                    index=0,
                    key="g7_exp_cls",
                )

                expl = ml_explainer.explain_individual_prediction(
                    auth_ctx,
                    int(pick_exp_pid),
                    explained_class=exp_cls_pick,
                    persist=True,
                )

                if not expl.get("available"):
                    st.warning(expl.get("reason") or "Individual explanation is unavailable for this prediction snapshot.")
                else:
                    em1, em2, em3, em4 = st.columns(4)
                    em1.markdown(_kpi_card_html("Student & Class", expl["student_code"], f"{expl['subject_name']}", "#1B2340"), unsafe_allow_html=True)
                    em2.markdown(_kpi_card_html("Predicted Category", expl["predicted_category"], f"Snapshot #{expl['prediction_id']}", "#B91C1C" if expl["predicted_category"] == "At Risk" else ("#0D9488" if expl["predicted_category"] == "Good" else "#D97706")), unsafe_allow_html=True)
                    em3.markdown(_kpi_card_html("Historical Model Used", expl["model_version"], expl["explainer_method"], "#2563EB"), unsafe_allow_html=True)
                    em4.markdown(
                        _kpi_card_html(
                            "Additivity Audit",
                            f"{expl['base_value']:.3f} -> {expl['explained_output']:.3f}",
                            f"Delta={expl['additivity_delta']:.5f} ({expl['output_space']})",
                            "#0D9488" if expl["additivity_verified"] else "#D97706",
                        ),
                        unsafe_allow_html=True,
                    )

                    if expl.get("confidence_available") and expl.get("calibrated_probabilities"):
                        probs_str = " | ".join(f"{k}: {v:.1f}%" for k, v in expl["calibrated_probabilities"].items())
                        st.markdown(f"**Calibrated Probabilities:** `{probs_str}` | **Completeness:** `{expl['feature_completeness_pct']:.1f}%`")
                    else:
                        st.markdown(f"**Calibrated Probabilities:** `N/A (Uncalibrated Model)` | **Completeness:** `{expl['feature_completeness_pct']:.1f}%`")

                    if expl.get("reliability_warnings"):
                        st.warning("Reliability Warnings: " + " | ".join(expl["reliability_warnings"]))

                    st.info(expl["nlg_summary"])

                    c_df = pd.DataFrame(expl["contributions"])
                    wf_c, lb_c = st.columns(2, gap="medium")
                    with wf_c:
                        if not c_df.empty:
                            fig_wf = go.Figure(
                                go.Waterfall(
                                    name="SHAP",
                                    orientation="v",
                                    measure=["absolute"] + ["relative"] * len(c_df) + ["total"],
                                    x=["Background Base"] + c_df["label"].tolist() + [f"Model Output ({exp_cls_pick})"],
                                    y=[expl["base_value"]] + c_df["shap_value"].tolist() + [0.0],
                                    increasing={"marker": {"color": "#B91C1C"}},
                                    decreasing={"marker": {"color": "#2DD4A0"}},
                                    totals={"marker": {"color": "#1B2340"}},
                                )
                            )
                            fig_wf.update_layout(
                                title=f"SHAP Waterfall Plot (Target Class: {exp_cls_pick})",
                                height=320,
                                margin=dict(t=40, b=20, l=16, r=16),
                            )
                            st.plotly_chart(fig_wf, use_container_width=True, key=f"g7_wf_{pick_exp_pid}_{exp_cls_pick}")

                    with lb_c:
                        if not c_df.empty:
                            fig_lb = px.bar(
                                c_df.sort_values("shap_value"),
                                x="shap_value",
                                y="label",
                                orientation="h",
                                color="direction",
                                color_discrete_map={"Toward Class": "#B91C1C", "Away from Class": "#0D9488"},
                                title=f"Local Feature Contribution Breakdown ({exp_cls_pick})",
                                labels={"shap_value": f"SHAP Shift ({expl['output_space']})", "label": "Feature"},
                            )
                            fig_lb.add_vline(x=0.0, line_dash="dash", line_color="#64748B")
                            fig_lb.update_layout(height=320, margin=dict(t=40, b=20, l=16, r=16))
                            st.plotly_chart(fig_lb, use_container_width=True, key=f"g7_lb_{pick_exp_pid}_{exp_cls_pick}")

                    st.markdown("**Snapshot Features & Attribution Values**")
                    st.dataframe(
                        c_df[["label", "display_value", "shap_value", "direction"]].rename(
                            columns={"label": "Feature", "display_value": "Recorded Value", "shap_value": "SHAP Contribution", "direction": "Effect Direction"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    for lim in expl.get("limitations") or []:
                        st.caption(f"• {lim}")

                    exp_dl = ml_explainer.generate_xai_report_downloads(
                        auth_ctx,
                        "Individual Prediction Explanation Report",
                        c_df[["label", "display_value", "shap_value", "direction"]],
                        {
                            "actor_name": user.get("full_name", user.get("username")),
                            "session": expl["session_name"],
                            "class_name": expl["class_name"],
                            "subject": expl["subject_name"],
                            "model_version": expl["model_version"],
                            "explainer_method": expl["explainer_method"],
                        },
                    )
                    xe1, xe2, xe3 = st.columns(3)
                    xe1.download_button("Explanation CSV", exp_dl["csv"], "individual_explanation.csv", "text/csv", key="g7_exp_csv", use_container_width=True)
                    xe2.download_button("Explanation Excel", exp_dl["xlsx"], "individual_explanation.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g7_exp_xlsx", use_container_width=True)
                    xe3.download_button("Explanation PDF", exp_dl["pdf"], "individual_explanation.pdf", "application/pdf", key="g7_exp_pdf", use_container_width=True)

    # =========================================================================
    # TAB 9: WHAT-IF ANALYSIS & ACADEMIC SUPPORT (Phase G7)
    # =========================================================================
    with t9:
        with st.container(border=True):
            render_html('<div class="card-heading">Personalized What-If Scenario Simulator &amp; Academic Support Planning</div>')
            st.caption(
                "Simulates hypothetical changes strictly within institutional marks/attendance scales using the exact model version of the chosen snapshot. "
                "Immutable historical records (Previous Performance, Previous Backlogs, Student ID, Subject, Target Exam) remain locked."
            )
            if preds_all_df.empty:
                st.info("No prediction snapshots recorded in this scope yet. Generate a prediction first.")
            else:
                pick_wi_pid = st.selectbox(
                    "Select Prediction Snapshot for What-If Simulation",
                    options=preds_all_df["prediction_id"].tolist(),
                    format_func=lambda pid: (
                        f"Pred #{pid} | {preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'student_code'].iloc[0]} — "
                        f"[{preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'predicted_category'].iloc[0]}] "
                        f"({preds_all_df.loc[preds_all_df['prediction_id'] == pid, 'model_version'].iloc[0]})"
                    ),
                    key="g7_wi_pid",
                )
                sel_wi = preds_all_df[preds_all_df["prediction_id"] == pick_wi_pid].iloc[0]
                try:
                    snap_orig = json.loads(str(sel_wi.get("input_snapshot_json") or "{}"))
                except Exception:
                    snap_orig = {}

                st.markdown(
                    f"**Immutable Context (Locked):** Student `{sel_wi['student_code']}` | Subject `{sel_wi['subject']}` | "
                    f"Target Exam `{sel_wi['target_exam']}` | Previous Perf `{snap_orig.get('previous_performance', sel_wi.get('previous_performance', 'N/A'))}` | "
                    f"Previous Backlogs `{sel_wi.get('previous_backlogs', 0)}` | Model `{sel_wi['model_version']}`"
                )

                # Reset helper
                if st.button("Reset Inputs to Original Snapshot", key=f"g7_wi_reset_{pick_wi_pid}"):
                    for sk in ("att", "i1", "i2", "asn", "qz", "prac"):
                        st.session_state.pop(f"g7_wi_{sk}_{pick_wi_pid}", None)
                    st.session_state.pop("g7_last_wi_res", None)
                    st.rerun()

                wc1, wc2, wc3 = st.columns(3)
                wi_att = wc1.number_input("Hypothetical Attendance (%)", 0.0, 100.0, float(sel_wi["attendance"]), 0.5, key=f"g7_wi_att_{pick_wi_pid}")
                wi_i1 = wc2.number_input("Hypothetical Internal Test 1", 0.0, 100.0, float(sel_wi["internal_1"]), 0.5, key=f"g7_wi_i1_{pick_wi_pid}")
                wi_i2 = wc3.number_input("Hypothetical Internal Test 2", 0.0, 100.0, float(sel_wi["internal_2"]), 0.5, key=f"g7_wi_i2_{pick_wi_pid}")

                wc4, wc5, wc6 = st.columns(3)
                wi_asn = wc4.number_input("Hypothetical Assignment Marks", 0.0, 100.0, float(sel_wi["assignment"]), 0.5, key=f"g7_wi_asn_{pick_wi_pid}")
                cur_qz = float(sel_wi["quiz_marks"]) if pd.notna(sel_wi.get("quiz_marks")) else 0.0
                wi_qz = wc5.number_input("Hypothetical Quiz Marks", 0.0, 100.0, cur_qz, 0.5, key=f"g7_wi_qz_{pick_wi_pid}")
                wi_prac = wc6.number_input("Hypothetical Practical Marks", 0.0, 100.0, float(sel_wi["practical"]), 0.5, key=f"g7_wi_prac_{pick_wi_pid}")

                cc1, cc2, cc3 = st.columns([1.4, 1.0, 1.0])
                locked_feats = cc1.multiselect(
                    "Already Completed / Locked Assessments",
                    options=ml_explainer.MUTABLE_SCENARIO_FEATURES,
                    format_func=lambda f: ml_explainer.FEATURE_DISPLAY_NAMES.get(f, f),
                    default=[],
                    key=f"g7_wi_lock_{pick_wi_pid}",
                )
                rem_cls_pct = cc2.slider("Remaining Classes (%)", 5, 100, 100, 5, key=f"g7_wi_rem_{pick_wi_pid}")
                save_sc_chk = cc3.checkbox("Save Scenario to Audit Log", value=True, key=f"g7_wi_save_{pick_wi_pid}")
                sc_label = st.text_input("Scenario Label", value="Academic Support Scenario", key=f"g7_wi_lbl_{pick_wi_pid}")

                act_b1, act_b2, act_b3 = st.columns(3)
                if act_b1.button("Run Hypothetical Simulation", type="primary", key=f"g7_wi_run_{pick_wi_pid}", use_container_width=True):
                    mod_map = {
                        "attendance": wi_att,
                        "internal_1": wi_i1,
                        "internal_2": wi_i2,
                        "assignment_marks": wi_asn,
                        "practical_marks": wi_prac,
                    }
                    if pd.notna(sel_wi.get("quiz_marks")) or wi_qz > 0:
                        mod_map["quiz_marks"] = wi_qz
                    wi_res = ml_explainer.simulate_what_if_scenario(
                        auth_ctx,
                        int(pick_wi_pid),
                        mod_map,
                        locked_features=locked_feats,
                        remaining_classes_pct=float(rem_cls_pct),
                        scenario_label=sc_label,
                        save_scenario=save_sc_chk,
                    )
                    st.session_state["g7_last_wi_res"] = wi_res

                if act_b2.button("Find Feasible Path to Average", key=f"g7_wi_find_avg_{pick_wi_pid}", use_container_width=True):
                    st.session_state["g7_last_wi_search"] = ml_explainer.search_feasible_improvement_scenarios(
                        auth_ctx, int(pick_wi_pid), target_category="Average",
                        locked_features=locked_feats, remaining_classes_pct=float(rem_cls_pct),
                    )

                if act_b3.button("Find Feasible Path to Good", key=f"g7_wi_find_good_{pick_wi_pid}", use_container_width=True):
                    st.session_state["g7_last_wi_search"] = ml_explainer.search_feasible_improvement_scenarios(
                        auth_ctx, int(pick_wi_pid), target_category="Good",
                        locked_features=locked_feats, remaining_classes_pct=float(rem_cls_pct),
                    )

                wi_search = st.session_state.get("g7_last_wi_search")
                if wi_search:
                    if wi_search.get("found"):
                        st.success(wi_search["message"])
                        st.dataframe(pd.DataFrame(wi_search["scenarios"])[["target_achieved", "effort_score", "changes_summary"]], use_container_width=True, hide_index=True)
                    else:
                        st.info(wi_search.get("message") or wi_search.get("reason") or "No feasible path found.")

                wi_res = st.session_state.get("g7_last_wi_res")
                if wi_res and int(wi_res.get("prediction_id", -1)) == int(pick_wi_pid):
                    if not wi_res.get("available"):
                        st.error(wi_res.get("reason") or "What-If simulation could not run.")
                    else:
                        st.warning("**HYPOTHETICAL SIMULATION ONLY** — Compares original snapshot vs hypothetical adjustments using identical historical model version.")
                        w_o, w_h = st.columns(2, gap="medium")
                        with w_o:
                            render_html(f'<div class="white-card"><strong>Original Prediction:</strong> {chip_html(wi_res["original_category"])}<br/><span style="font-size:12.5px; color:#64748B;">Model: {html.escape(str(wi_res["model_version"]))}</span></div>')
                            if wi_res["probabilities_calibrated"]:
                                st.caption("Original Probs: " + " | ".join(f"{k}: {v:.1f}%" for k, v in wi_res["original_probabilities"].items()))
                            else:
                                st.caption("Original Probs: N/A (Uncalibrated)")
                        with w_h:
                            render_html(f'<div class="white-card"><strong>Hypothetical Outcome:</strong> {chip_html(wi_res["simulated_category"])}<br/><span style="font-size:12.5px; color:#64748B;">Completeness: {wi_res["completeness_pct"]:.1f}% | Status: {html.escape(wi_res["feasibility"]["status"])}</span></div>')
                            if wi_res["probabilities_calibrated"]:
                                st.caption("Simulated Probs: " + " | ".join(f"{k}: {v:.1f}% ({wi_res['probability_deltas'].get(k, 0):+.1f}%)" for k, v in wi_res["simulated_probabilities"].items()))
                            else:
                                st.caption("Simulated Probs: N/A (Uncalibrated)")

                        for fw in wi_res["feasibility"].get("warnings") or []:
                            st.warning(fw)

                        if wi_res["changed_features"]:
                            st.markdown("**Modified Pre-Exam Parameters**")
                            st.dataframe(pd.DataFrame(wi_res["changed_features"]), use_container_width=True, hide_index=True)

                        st.markdown("**Personalized Academic Support Recommendations (Supportive Only)**")
                        for rec_line in wi_res["recommendations"]:
                            st.markdown(f"- {rec_line}")

                        # Faculty-reviewed mentoring plan conversion with explicit confirmation
                        with st.expander("Convert Reviewed Academic Support Plan into Mentoring Intervention", expanded=False):
                            sg_goal = st.text_input(
                                "Target Support Goal *",
                                value=f"Improve readiness from {wi_res['original_category']} toward {wi_res['simulated_category']}",
                                key=f"g7_iv_goal_{pick_wi_pid}",
                            )
                            sg_plan = st.text_area(
                                "Faculty Action Plan *",
                                value="\n".join(wi_res["recommendations"][:3]),
                                key=f"g7_iv_plan_{pick_wi_pid}",
                            )
                            sg_fdt = st.text_input("Follow-up Date (YYYY-MM-DD)", value="2026-12-20", key=f"g7_iv_fdt_{pick_wi_pid}")
                            sg_conf = st.checkbox(
                                "I confirm I have reviewed these hypothetical support goals with Faculty judgement (required).",
                                value=False,
                                key=f"g7_iv_conf_{pick_wi_pid}",
                            )
                            if st.button("Save Reviewed Mentoring Intervention", type="primary", key=f"g7_iv_btn_{pick_wi_pid}"):
                                try:
                                    iv_created = ml_explainer.create_intervention_from_what_if(
                                        auth_ctx,
                                        int(pick_wi_pid),
                                        scenario_id=wi_res.get("scenario_id"),
                                        support_goal=sg_goal,
                                        action_plan=sg_plan,
                                        suggested_support=" | ".join(wi_res["recommendations"]),
                                        follow_up_date=sg_fdt,
                                        review_confirmed=sg_conf,
                                    )
                                    st.success(f"Saved Mentoring Intervention #{iv_created['intervention_id']} for Prediction #{pick_wi_pid}.")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(str(exc))

                        wi_exp_df = pd.DataFrame(wi_res["changed_features"]) if wi_res["changed_features"] else pd.DataFrame([{"Feature": "Baseline vs Simulation", "Original": wi_res["original_category"], "Hypothetical": wi_res["simulated_category"]}])
                        wi_dl = ml_explainer.generate_xai_report_downloads(
                            auth_ctx,
                            "What-If Scenario Comparison Report",
                            wi_exp_df,
                            {
                                "actor_name": user.get("full_name", user.get("username")),
                                "session": scope_meta["session_name"],
                                "class_name": scope_meta["class_name"],
                                "subject": scope_meta["subject_name"],
                                "model_version": str(wi_res["model_version"]),
                                "explainer_method": "Hypothetical Simulation (Same Model Version)",
                            },
                        )
                        wc_dl1, wc_dl2, wc_dl3 = st.columns(3)
                        wc_dl1.download_button("What-If Report CSV", wi_dl["csv"], "what_if_scenario.csv", "text/csv", key="g7_wi_csv", use_container_width=True)
                        wc_dl2.download_button("What-If Report Excel", wi_dl["xlsx"], "what_if_scenario.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="g7_wi_xlsx", use_container_width=True)
                        wc_dl3.download_button("What-If Report PDF", wi_dl["pdf"], "what_if_scenario.pdf", "application/pdf", key="g7_wi_pdf", use_container_width=True)

                sc_hist_df = ml_explainer.list_what_if_scenarios_df(auth_ctx, prediction_id=int(pick_wi_pid))
                if not sc_hist_df.empty:
                    st.markdown("**Saved Hypothetical Scenarios for This Snapshot**")
                    st.dataframe(sc_hist_df, use_container_width=True, hide_index=True)

    render_html('<div class="footer-note">Student IDs remain strictly pseudonymous. Pre-exam predictions guide early support and never trigger automated academic penalties.</div>')


def render_scoped_prediction_governance_summary(
    auth_ctx,
    *,
    role_scope: str = "hod",
    widget_prefix: str = "gov_g6",
) -> None:
    """
    Phase G6 Read-Only Prediction Analytics & Actual-vs-Predicted Summary
    for HOD (assigned department) and Principal (college-wide). Zero write/prediction controls.
    """
    preds_df = pred_svc.list_scoped_predictions_df(auth_ctx)
    avp = pred_svc.evaluate_actual_vs_predicted(auth_ctx)
    role_lbl = "Department-Scoped Read-Only Prediction Analytics" if role_scope == "hod" else "Institution-Wide Read-Only Prediction Oversight"
    st.info(f"**{role_lbl}:** Pre-exam prediction execution, early-warning reviews, and final exam entries are restricted strictly to authorized Faculty.")

    if preds_df.empty:
        st.info("No Phase G6 ML prediction snapshots have been recorded within this scope yet.")
        return

    uniq_stu = int(preds_df["student_code"].nunique())
    latest = preds_df.drop_duplicates(subset=["student_code", "subject_id"], keep="first")
    at_risk_n = int((latest["predicted_category"] == "At Risk").sum())
    iv_cov = int((latest["intervention_id"].notna()).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card_html("Unique Students Evaluated", uniq_stu, f"{len(preds_df)} prediction events", "#1B2340"), unsafe_allow_html=True)
    c2.markdown(_kpi_card_html("At-Risk Flags (Subject-Level)", at_risk_n, "Latest prediction per subject", "#B91C1C"), unsafe_allow_html=True)
    c3.markdown(_kpi_card_html("Mentoring Alerts Linked", iv_cov, "Deduplicated per prediction", "#0D9488"), unsafe_allow_html=True)
    if avp["metrics"]:
        c4.markdown(_kpi_card_html("Actual vs Predicted Acc.", f"{avp['metrics']['accuracy']*100:.1f}%", f"Matched n={avp['metrics']['sample_count']}", "#2563EB"), unsafe_allow_html=True)
    else:
        c4.markdown(_kpi_card_html("Actual vs Predicted Acc.", "N/A", "Awaiting post-exam outcomes", "#64748B"), unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        grp_col = "subject" if role_scope == "hod" else "department"
        grp = latest.groupby([grp_col, "predicted_category"]).size().reset_index(name="Count")
        fig_b = px.bar(
            grp, x=grp_col, y="Count", color="predicted_category", barmode="group",
            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
            title=f"{'Subject-Wise' if role_scope == 'hod' else 'Department-Wise'} Predicted Risk Distribution",
            height=280,
        )
        st.plotly_chart(fig_b, use_container_width=True, key=f"{widget_prefix}_risk_bar")
    with g2:
        cat_d = latest["predicted_category"].value_counts().reset_index()
        cat_d.columns = ["Predicted Category", "Count"]
        fig_p = px.pie(
            cat_d, names="Predicted Category", values="Count", hole=0.45,
            color="Predicted Category",
            color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
            title="Overall Category Distribution (Read-Only)",
            height=280,
        )
        st.plotly_chart(fig_p, use_container_width=True, key=f"{widget_prefix}_cat_pie")

    if avp["metrics"] and not avp["matched_df"].empty:
        st.markdown("**Post-Examination Actual vs Predicted Summary (Read-Only)**")
        st.dataframe(avp["matched_df"], use_container_width=True, hide_index=True)
