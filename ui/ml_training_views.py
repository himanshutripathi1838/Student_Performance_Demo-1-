import html
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend import ml_evaluation, ml_explainer, ml_pipeline, ml_preprocessing, ml_registry, ml_splitter, ml_trainer, ml_validation
from backend import repositories as repo
from backend.security import normalize_role
from ui.shared import render_html, status_pill_html


def _kpi_card_html(title: str, value: str | int | float, subtext: str, accent: str = "#1B2340") -> str:
    val_s = str(value)
    # Adaptive font sizing prevents awkward mid-word wrapping inside narrow KPI columns
    if len(val_s) >= 22:
        font_sz = "13.5px"
    elif len(val_s) >= 12:
        font_sz = "16.5px"
    elif len(val_s) >= 6:
        font_sz = "20px"
    else:
        font_sz = "25px"
    return (
        f'<div class="kpi-card" style="border-top:3px solid {accent};">'
        f'<div class="kpi-title">{html.escape(str(title))}</div>'
        f'<div class="kpi-number" style="color:{accent}; font-size:{font_sz}; word-break:break-word; overflow-wrap:anywhere;">{html.escape(val_s)}</div>'
        f'<div class="card-subtext" style="margin:0; overflow-wrap:anywhere;">{html.escape(str(subtext))}</div>'
        f"</div>"
    )


def _render_eda_dashboard(details: dict):
    """Render comprehensive dataset quality KPIs, warnings, class balance, histograms, and correlation heatmap."""
    eda = details.get("eda") or {}
    source_type = str(details.get("source_type") or "historical_upload")
    warnings = details.get("warnings") or []
    val_status = str(details.get("validation_status") or "passed")
    scales = details.get("scale_config") or ml_validation.DEFAULT_MARK_SCALES

    if source_type == "synthetic_demo":
        st.warning(
            "**SYNTHETIC DEMONSTRATION DATASET** — Generated purely for schema validation and UI testing. "
            "Do NOT interpret metrics from this dataset as real institutional predictive accuracy."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(_kpi_card_html("Valid Records", eda.get("valid_rows", 0), f"Total rows: {eda.get('total_rows', 0)}", "#0D9488"))
    with k2:
        render_html(_kpi_card_html("Duplicate Rows", eda.get("duplicate_rows", 0), "Skipped or deduplicated", "#B45309"))
    with k3:
        render_html(_kpi_card_html("Failed Rows", eda.get("failed_rows", 0), f"Status: {val_status}", "#B91C1C" if eda.get("failed_rows", 0) else "#1B2340"))
    with k4:
        render_html(_kpi_card_html("Completeness", f"{eda.get('feature_completeness_pct', 0)}%", "Pre-exam feature coverage", "#2563EB"))
    with k5:
        imb_ratio = eda.get("imbalance_ratio")
        imb_lbl = f"{imb_ratio}:1" if imb_ratio is not None else "N/A"
        render_html(_kpi_card_html("Imbalance Ratio", imb_lbl, "Imbalanced" if eda.get("is_imbalanced") else "Balanced", "#7C3AED"))

    if warnings:
        with st.container(border=True):
            render_html('<div class="card-heading">Validation Warnings &amp; Readiness Notices</div>')
            for w in warnings:
                st.warning(w)
    else:
        st.success("All validation checks passed without warnings.")

    # Row: Class Distribution + Missingness Summary
    c_left, c_right = st.columns([1.05, 1.25], gap="medium")
    with c_left:
        with st.container(border=True):
            render_html('<div class="card-heading">Target Class Distribution</div>')
            cls_counts = eda.get("class_counts") or {}
            cls_pcts = eda.get("class_percentages") or {}
            if cls_counts:
                dist_df = pd.DataFrame([
                    {"Category": lbl, "Count": int(cls_counts.get(lbl, 0)), "Share (%)": float(cls_pcts.get(lbl, 0.0))}
                    for lbl in ml_validation.CLASS_LABELS
                ])
                fig_cls = px.bar(
                    dist_df,
                    x="Category",
                    y="Count",
                    color="Category",
                    text="Share (%)",
                    color_discrete_map={"Good": "#0D9488", "Average": "#D97706", "At Risk": "#B91C1C"},
                )
                fig_cls.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_cls.update_layout(height=300, margin=dict(t=24, b=16, l=16, r=16), showlegend=False)
                st.plotly_chart(fig_cls, use_container_width=True, key=f"cls_bar_{details.get('dataset_id', 'preview')}")
            else:
                st.info("No class distribution data available.")

    with c_right:
        with st.container(border=True):
            render_html('<div class="card-heading">Feature Statistics &amp; IQR Outliers</div>')
            num_sum = eda.get("numeric_summary") or []
            if num_sum:
                st.dataframe(pd.DataFrame(num_sum), use_container_width=True, hide_index=True, height=300)
            else:
                st.info("No numeric summary statistics computed.")

    # Row: Interactive Feature Histogram + Correlation Heatmap
    preview_df = details.get("preview_df")
    corr_cols = eda.get("correlation_columns") or []
    corr_mat = eda.get("correlation_matrix") or []
    g_left, g_right = st.columns(2, gap="medium")

    with g_left:
        with st.container(border=True):
            render_html('<div class="card-heading">Feature Distribution by Performance Label</div>')
            if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
                hist_opts = [
                    c for c in ["attendance", "internal_1", "internal_2", "assignment_marks", "quiz_marks", "practical_marks", "previous_performance", "final_marks"]
                    if c in preview_df.columns and preview_df[c].notna().any()
                ]
                if hist_opts:
                    picked_feat = st.selectbox("Select Feature", hist_opts, key=f"hist_feat_{details.get('dataset_id', 'preview')}")
                    fig_hist = px.histogram(
                        preview_df.dropna(subset=[picked_feat]),
                        x=picked_feat,
                        color="performance_label",
                        nbins=16,
                        barmode="overlay",
                        color_discrete_map={"Good": "#0D9488", "Average": "#D97706", "At Risk": "#B91C1C"},
                    )
                    fig_hist.update_layout(height=320, margin=dict(t=20, b=16, l=16, r=16))
                    st.plotly_chart(fig_hist, use_container_width=True, key=f"hist_plot_{details.get('dataset_id', 'preview')}")
                else:
                    st.info("No populated numeric columns available for histogram.")
            else:
                st.info("Select a saved dataset to inspect feature distributions.")

    with g_right:
        with st.container(border=True):
            render_html('<div class="card-heading">Numerical Correlation Heatmap</div>')
            if corr_cols and corr_mat:
                fig_corr = px.imshow(
                    corr_mat,
                    x=corr_cols,
                    y=corr_cols,
                    zmin=-1.0,
                    zmax=1.0,
                    color_continuous_scale="RdBu_r",
                    text_auto=".2f",
                )
                fig_corr.update_layout(height=360, margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_corr, use_container_width=True, key=f"corr_plot_{details.get('dataset_id', 'preview')}")
            else:
                st.info("At least 2 non-constant numeric columns are required for correlation matrix.")

    # Preprocessing & Missingness Readiness Panel
    with st.container(border=True):
        render_html('<div class="card-heading">Column Missingness &amp; Preprocessing Pipeline Configuration</div>')
        p1, p2 = st.columns([1.15, 1.0], gap="medium")
        with p1:
            miss_dict = eda.get("missing_summary") or {}
            if miss_dict:
                miss_rows = [{"Column": k, "Missing Count": v["missing_count"], "Missing (%)": v["missing_pct"]} for k, v in miss_dict.items()]
                st.dataframe(pd.DataFrame(miss_rows), use_container_width=True, hide_index=True, height=220)
        with p2:
            st.markdown(
                f"""
**Fold-Safe Preprocessing Pipeline Summary (Ready for Phase G3)**
- **Separated Inputs:** `internal_1` (`0–{scales.get('internal_1_max', 28):g}`), `internal_2` (`0–{scales.get('internal_2_max', 42):g}`), `assignment_marks` (`0–{scales.get('assignment_max', 10):g}`), `quiz_marks` (`0–{scales.get('quiz_max', 10):g}`), `practical_marks` (`0–{scales.get('practical_max', 50):g}`).
- **Leakage Guard:** `Student_ID`, `Final_Marks`, `Performance_Label`, and prediction outputs are strictly excluded from feature columns.
- **Imputation & Scaling:** Median imputation (`keep_empty_features=True`) + `StandardScaler` applied **strictly inside training folds** for Logistic Regression, SVM, KNN, and Gaussian Naive Bayes; dense converter enabled for GaussianNB.
- **Sample Sufficiency Verdict:** {"Ready for stratified CV training" if int(eda.get("valid_rows", 0)) >= 15 else "Insufficient samples (< 15 valid rows)"}.
                """
            )


def _render_dataset_upload_and_registry_tab(user: dict, auth_ctx, college_id: int | None, thresholds: dict):
    """Tab 1: Templates, Synthetic Demo Generator, Scope & Scale Config, Upload & Validation, Versioned Registry."""
    scope_opts = ml_pipeline.get_faculty_ml_scope_options(auth_ctx)
    depts = scope_opts["departments"]
    sessions = scope_opts["sessions"]
    subjects = scope_opts["subjects"]

    # 1. Templates & Synthetic Demonstration Generator
    with st.container(border=True):
        render_html('<div class="card-heading">Step 1: Download Templates or Load Synthetic Demonstration Data</div>')
        render_html(
            '<div class="card-subtext">Historical training datasets keep Internal 1, Internal 2, Assignment, Quiz_Marks, and Practical strictly separate. '
            'Use the Current Prediction Template ONLY for unlabelled class scoring (Data Management).</div>'
        )
        t1, t2, t3 = st.columns(3, gap="medium")
        with t1:
            st.markdown("**Historical Labelled Template**")
            b1, b2 = st.columns(2)
            b1.download_button(
                "CSV Template",
                data=ml_validation.get_historical_training_template_bytes("csv"),
                file_name="historical_training_template.csv",
                mime="text/csv",
                use_container_width=True,
                key="ml_dl_hist_csv",
            )
            b2.download_button(
                "Excel Template",
                data=ml_validation.get_historical_training_template_bytes("xlsx"),
                file_name="historical_training_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="ml_dl_hist_xlsx",
            )
        with t2:
            st.markdown("**Current Prediction Template (Unlabelled)**")
            c1, c2 = st.columns(2)
            c1.download_button(
                "Pred CSV",
                data=ml_validation.get_current_prediction_template_bytes("csv"),
                file_name="current_prediction_template.csv",
                mime="text/csv",
                use_container_width=True,
                key="ml_dl_cur_csv",
            )
            c2.download_button(
                "Pred Excel",
                data=ml_validation.get_current_prediction_template_bytes("xlsx"),
                file_name="current_prediction_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="ml_dl_cur_xlsx",
            )
        with t3:
            st.markdown("**Synthetic Demonstration Dataset (120 rows)**")
            d1, d2 = st.columns(2)
            d1.download_button(
                "Demo CSV",
                data=ml_validation.get_synthetic_demo_historical_bytes("csv"),
                file_name="synthetic_demo_historical_only.csv",
                mime="text/csv",
                use_container_width=True,
                key="ml_dl_demo_csv",
            )
            if d2.button("Load Demo in Preview", use_container_width=True, key="ml_btn_load_demo"):
                def_dept = depts[0]["department_name"] if depts else "CSE"
                def_subj = subjects[0]["subject_name"] if subjects else "Machine Learning"
                def_sem = subjects[0]["semester"] if subjects else "5th"
                def_sess = sessions[0]["session_name"] if sessions else "2024-2025"
                def_yr = sessions[0]["academic_year"] if sessions else "2024-25"
                st.session_state["ml_g2_demo_df"] = ml_validation.generate_synthetic_demo_historical_df(
                    n_per_class=40,
                    department=def_dept,
                    subject=def_subj,
                    semester=def_sem,
                    academic_year=def_yr,
                    academic_session=def_sess,
                )
                st.session_state["ml_g2_demo_name"] = "synthetic_demo_historical_only.csv"

    # 2. Scope Selection, Mark Scales & Dataset Upload
    with st.container(border=True):
        render_html('<div class="card-heading">Step 2: Academic Scope, Mark Scales &amp; Historical Upload</div>')

        if not scope_opts["assignments"]:
            st.warning(
                "Your faculty account does not currently have assigned classes/subjects. "
                "Ask your HOD to assign at least one class & subject before saving scoped historical training datasets."
            )

        sc1, sc2, sc3, sc4 = st.columns(4)
        dept_labels = {d["department_id"]: f"{d['department_name']} ({d['department_code']})" for d in depts}
        sess_labels = {s["session_id"]: f"{s['session_name']}" for s in sessions}
        subj_labels = {s["subject_id"]: f"{s['subject_name']} ({s['subject_code']})" for s in subjects}

        sel_dept_id = sc1.selectbox(
            "Department Scope",
            options=list(dept_labels.keys()) if dept_labels else [None],
            format_func=lambda k: dept_labels.get(k, "Unassigned"),
            key="ml_g2_dept",
        )
        sel_sess_id = sc2.selectbox(
            "Academic Session",
            options=list(sess_labels.keys()) if sess_labels else [None],
            format_func=lambda k: sess_labels.get(k, "Active Session"),
            key="ml_g2_sess",
        )
        scoped_subjs = [s for s in subjects if sel_dept_id is None or s["department_id"] == sel_dept_id] or subjects
        scoped_subj_map = {s["subject_id"]: f"{s['subject_name']} ({s['subject_code']})" for s in scoped_subjs}
        sel_subj_id = sc3.selectbox(
            "Subject Scope",
            options=list(scoped_subj_map.keys()) if scoped_subj_map else [None],
            format_func=lambda k: scoped_subj_map.get(k, "General Subject"),
            key="ml_g2_subj",
        )
        ds_label = sc4.text_input("Dataset Version Tag / Name", value="Historical Cohort Batch", key="ml_g2_ds_label")

        with st.expander("Configure Institutional Mark Scales (if different from defaults)", expanded=False):
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            i1_max = m1.number_input("Internal 1 Max", 1.0, 200.0, 28.0, 1.0, key="ml_sc_i1")
            i2_max = m2.number_input("Internal 2 Max", 1.0, 200.0, 42.0, 1.0, key="ml_sc_i2")
            asn_max = m3.number_input("Assignment Max", 1.0, 200.0, 10.0, 1.0, key="ml_sc_asn")
            qz_max = m4.number_input("Quiz Max", 1.0, 200.0, 10.0, 1.0, key="ml_sc_qz")
            prac_max = m5.number_input("Practical Max", 1.0, 200.0, 50.0, 1.0, key="ml_sc_prac")
            fin_max = m6.number_input("Final Marks Max", 1.0, 500.0, 100.0, 1.0, key="ml_sc_fin")

        scale_cfg = {
            "internal_1_max": float(i1_max),
            "internal_2_max": float(i2_max),
            "assignment_max": float(asn_max),
            "quiz_max": float(qz_max),
            "practical_max": float(prac_max),
            "final_max": float(fin_max),
        }

        uploaded_file = st.file_uploader(
            "Upload Historical Labelled Cohort (.csv or .xlsx)",
            type=["csv", "xlsx", "xls"],
            key="ml_g2_uploader",
        )

        active_raw_df = None
        active_file_name = ""
        active_file_bytes = None
        source_mode = "historical_upload"

        if uploaded_file is not None:
            try:
                active_file_bytes = uploaded_file.getvalue()
                active_file_name = uploaded_file.name
                active_raw_df = ml_validation.read_uploaded_tabular_file(active_file_name, active_file_bytes)
                up_hash = ml_validation.compute_file_hash(file_bytes=active_file_bytes, df=active_raw_df)
                synth_info = ml_validation.detect_synthetic_dataset(active_raw_df, file_name=active_file_name)
                if synth_info["content_detected"]:
                    st.checkbox(
                        "Synthetic / Demonstration Dataset Detected from File Contents (blocked from production activation)",
                        value=True,
                        disabled=True,
                        key=f"ml_g2_mark_synth_locked_{up_hash[:12]}",
                    )
                    source_mode = "synthetic_demo"
                else:
                    is_synth_chk = st.checkbox(
                        "Mark as Synthetic / Demonstration Dataset (blocked from production activation)",
                        value=bool(synth_info["is_synthetic"]),
                        key=f"ml_g2_mark_synth_{up_hash[:12]}",
                    )
                    source_mode = "synthetic_demo" if is_synth_chk else "historical_upload"
            except Exception as exc:
                st.error(f"Could not read uploaded dataset: {exc}")
        elif "ml_g2_demo_df" in st.session_state:
            active_raw_df = st.session_state["ml_g2_demo_df"]
            active_file_name = st.session_state.get("ml_g2_demo_name", "synthetic_demo_historical_only.csv")
            source_mode = "synthetic_demo"
            st.warning("Previewing **SYNTHETIC DEMONSTRATION DATASET** (`synthetic_demo`). Dismiss or upload a real file anytime.")
            if st.button("Clear Synthetic Demo Preview", key="ml_btn_clear_demo"):
                st.session_state.pop("ml_g2_demo_df", None)
                st.session_state.pop("ml_g2_demo_name", None)
                st.rerun()

        if active_raw_df is not None:
            st.markdown(f"**Dataset Preview ({active_file_name} — {len(active_raw_df)} rows, showing first 12):**")
            st.dataframe(active_raw_df.head(12), use_container_width=True, hide_index=True)

            auto_map = ml_validation.detect_historical_column_mapping(list(active_raw_df.columns))
            col_choices = ["-- None --"] + list(active_raw_df.columns)
            custom_map = dict(auto_map)

            with st.expander("Column Mapping Verification (quiz_marks & internal_1/internal_2 kept separate)", expanded=False):
                map_keys = [
                    ("student_id", "Student ID"),
                    ("attendance", "Attendance (%)"),
                    ("internal_1", "Internal 1"),
                    ("internal_2", "Internal 2"),
                    ("assignment_marks", "Assignment Marks"),
                    ("quiz_marks", "Quiz Marks (Optional)"),
                    ("practical_marks", "Practical Marks"),
                    ("previous_performance", "Previous Performance (%)"),
                    ("previous_backlogs", "Previous Backlogs"),
                    ("final_marks", "Final Marks (Optional if labelled)"),
                    ("performance_label", "Performance Label"),
                ]
                mc_cols = st.columns(3)
                for idx, (m_k, m_lbl) in enumerate(map_keys):
                    cur_v = auto_map.get(m_k)
                    def_idx = col_choices.index(cur_v) if cur_v in col_choices else 0
                    picked = mc_cols[idx % 3].selectbox(m_lbl, col_choices, index=def_idx, key=f"ml_map_{m_k}")
                    custom_map[m_k] = None if picked == "-- None --" else picked

            sel_dept_obj = next((d for d in depts if d["department_id"] == sel_dept_id), None)
            sel_dept_name = sel_dept_obj["department_name"] if sel_dept_obj else ""
            sel_dept_code = sel_dept_obj["department_code"] if sel_dept_obj else ""
            sel_subj_obj = next((s for s in subjects if s["subject_id"] == sel_subj_id), None)
            sel_sess_obj = next((s for s in sessions if s["session_id"] == sel_sess_id), None)

            val_res = ml_validation.validate_historical_dataset(
                raw_df=active_raw_df,
                col_map=custom_map,
                thresholds=thresholds,
                scale_config=scale_cfg,
                expected_context={
                    "department_name": sel_dept_name if sel_dept_id else "",
                    "department_code": sel_dept_code if sel_dept_id else "",
                    "subject_name": sel_subj_obj["subject_name"] if sel_subj_obj else "",
                    "subject_code": sel_subj_obj["subject_code"] if sel_subj_obj else "",
                    "academic_session": sel_sess_obj["session_name"] if sel_sess_obj else "",
                    "semester": sel_subj_obj["semester"] if sel_subj_obj else "",
                    "academic_year": sel_sess_obj["academic_year"] if sel_sess_obj else "",
                },
                file_hash=ml_validation.compute_file_hash(file_bytes=active_file_bytes, df=active_raw_df),
                file_name=active_file_name,
            )
            if val_res.get("is_synthetic_detected"):
                source_mode = "synthetic_demo"
            st.session_state["ml_g2_last_preview_val"] = {
                "dataset_id": "preview",
                "source_type": source_mode,
                "validation_status": val_res["validation_status"],
                "warnings": val_res["warnings"],
                "eda": val_res["eda"],
                "scale_config": val_res["scale_config"],
                "preview_df": val_res["valid_df"].head(200),
            }

            if val_res["blocking_errors"]:
                for err_msg in val_res["blocking_errors"]:
                    st.error(err_msg)
                if not val_res["errors_df"].empty:
                    st.dataframe(val_res["errors_df"], use_container_width=True, hide_index=True)
            else:
                st.success(
                    f"Validation passed ({val_res['eda']['valid_rows']} valid rows). "
                    f"Class balance: {val_res['eda']['class_counts']}."
                )
                for w in val_res["warnings"]:
                    st.warning(w)

                save_disabled = not bool(scope_opts["assignments"])
                if st.button(
                    "Save Validated Historical Dataset Version",
                    type="primary",
                    disabled=save_disabled,
                    key="ml_g2_btn_save_ds",
                ):
                    try:
                        res = ml_pipeline.ingest_historical_labelled_dataset(
                            auth_ctx=auth_ctx,
                            file_name=active_file_name,
                            raw_df=active_raw_df,
                            dataset_label=ds_label,
                            department_id=sel_dept_id,
                            session_id=sel_sess_id,
                            subject_id=sel_subj_id,
                            semester=sel_subj_obj["semester"] if sel_subj_obj else None,
                            academic_year=sel_sess_obj["academic_year"] if sel_sess_obj else None,
                            scale_config=scale_cfg,
                            source_type=source_mode,
                            file_bytes=active_file_bytes,
                            col_map=custom_map,
                        )
                        if res["saved"]:
                            st.success(
                                f"Saved dataset #{res['dataset_id']} (Version {res['dataset_version']}) with {res['valid_count']} records "
                                f"(Good={res['good_count']}, Average={res['avg_count']}, At Risk={res['risk_count']}). Inspect Tab 2 for EDA & Validation details."
                            )
                            st.session_state.pop("ml_g2_demo_df", None)
                            st.rerun()
                        else:
                            for berr in res.get("blocking_errors", []):
                                st.error(berr)
                    except Exception as exc:
                        st.error(f"Dataset save failed: {exc}")

    # 3. Versioned Historical Training Dataset Registry
    with st.container(border=True):
        render_html('<div class="card-heading">Step 3: Stored Historical Training Datasets (Isolated Registry)</div>')
        ds_df = ml_pipeline.list_ml_training_datasets_df(auth_ctx, include_inactive=True)
        if ds_df.empty:
            st.info("No historical training datasets uploaded yet. Upload a CSV/XLSX cohort or test with the Synthetic Demonstration Dataset above.")
        else:
            disp_cols = [
                "dataset_id", "dataset_name", "dataset_version", "source_type", "provenance_confirmed",
                "department_name", "academic_session", "subject_name", "valid_row_count",
                "validation_status", "is_active", "uploaded_at",
            ]
            st.dataframe(ds_df[[c for c in disp_cols if c in ds_df.columns]], use_container_width=True, hide_index=True)

            act_c1, act_c2 = st.columns([2.2, 1.0])
            pick_ds_id = act_c1.selectbox(
                "Manage Dataset Status & Institutional Provenance",
                options=ds_df["dataset_id"].tolist(),
                format_func=lambda did: (
                    f"#{did} - {ds_df.loc[ds_df['dataset_id'] == did, 'dataset_name'].iloc[0]} "
                    f"(v{ds_df.loc[ds_df['dataset_id'] == did, 'dataset_version'].iloc[0]}, "
                    f"{'Active' if bool(ds_df.loc[ds_df['dataset_id'] == did, 'is_active'].iloc[0]) else 'Archived'})"
                ),
                key="ml_g2_manage_ds_id",
            )
            cur_row = ds_df.loc[ds_df["dataset_id"] == pick_ds_id].iloc[0]
            cur_active = bool(cur_row["is_active"])
            btn_lbl = "Archive Selected Dataset" if cur_active else "Restore Selected Dataset"
            if act_c2.button(btn_lbl, key="ml_g2_toggle_ds", use_container_width=True):
                try:
                    ml_pipeline.set_ml_training_dataset_active(auth_ctx, int(pick_ds_id), not cur_active)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            # Explicit Institutional Provenance Attestation (required before Phase G5 production eligibility)
            cur_src = str(cur_row.get("source_type") or "historical_upload")
            cur_prov = bool(cur_row.get("provenance_confirmed"))
            if cur_src == "synthetic_demo":
                st.caption("Provenance Gate: Synthetic demonstration datasets can NEVER receive institutional provenance confirmation.")
            else:
                p_c1, p_c2 = st.columns([2.2, 1.0])
                prov_note = p_c1.text_input(
                    "Institutional Provenance Verification Note",
                    value=str(cur_row.get("provenance_notes") or ""),
                    placeholder="e.g., Verified SISTec-R CSE-AIML 2024-25 End-Sem official university marksheet",
                    key=f"ml_prov_note_{pick_ds_id}",
                )
                prov_lbl = "Revoke Provenance Confirmation" if cur_prov else "Confirm Institutional Provenance"
                if p_c2.button(prov_lbl, key=f"ml_btn_prov_{pick_ds_id}", use_container_width=True):
                    try:
                        ml_pipeline.confirm_dataset_provenance(auth_ctx, int(pick_ds_id), confirmed=not cur_prov, notes=prov_note)
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
                st.caption(
                    f"Provenance Status: **{'CONFIRMED (' + str(cur_row.get('provenance_confirmed_at') or '') + ')' if cur_prov else 'UNCONFIRMED — Test/unverified cohorts remain blocked from production activation'}**"
                )


def _render_model_training_tab(user: dict, auth_ctx, college_id: int | None, thresholds: dict):
    """Tab 3: Full Phase G3 Interactive Model Training Workflow (10 Algorithms, Splitting, Tuning, Progress, Persistence)."""
    with st.container(border=True):
        render_html('<div class="card-heading">Step 1: Select Validated Historical Dataset &amp; Inspect Readiness</div>')
        ds_df = ml_pipeline.list_ml_training_datasets_df(auth_ctx, include_inactive=False)
        if ds_df.empty:
            st.warning("No active historical datasets found in your scope. Upload & validate a dataset in `1. Training Dataset` first.")
            return

        selected_did = st.selectbox(
            "Historical Dataset for Training",
            options=ds_df["dataset_id"].tolist(),
            format_func=lambda did: (
                f"#{did} - {ds_df.loc[ds_df['dataset_id'] == did, 'dataset_name'].iloc[0]} "
                f"(v{ds_df.loc[ds_df['dataset_id'] == did, 'dataset_version'].iloc[0]} | "
                f"{ds_df.loc[ds_df['dataset_id'] == did, 'source_type'].iloc[0]} | "
                f"{ds_df.loc[ds_df['dataset_id'] == did, 'valid_row_count'].iloc[0]} rows)"
            ),
            key="ml_g3_ds_pick",
        )

        details = ml_pipeline.get_ml_training_dataset_details(auth_ctx, int(selected_did))
        hist_df = ml_pipeline.get_historical_training_dataframe(college_id=college_id, dataset_id=int(selected_did))
        readiness = ml_splitter.assess_training_readiness(
            hist_df,
            source_type=details.get("source_type", "historical_upload"),
            scale_config=details.get("scale_config"),
        )

        is_synth = details.get("source_type") == "synthetic_demo"
        if is_synth:
            st.warning(
                "**SYNTHETIC DEMONSTRATION DATASET** — Permitted for testing the training pipeline ONLY. "
                "Trained synthetic candidates cannot be activated for real student predictions."
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_html(_kpi_card_html("Dataset Version", f"v{details['dataset_version']}", details["source_type"], "#1B2340"))
        with k2:
            render_html(_kpi_card_html("Total / Unique", f"{readiness['total_rows']} / {readiness['unique_students']}", "Records / Unique Students", "#2563EB"))
        with k3:
            cls_str = " / ".join(f"{k[:1]}:{v}" for k, v in readiness["class_counts"].items())
            render_html(_kpi_card_html("Class Balance", cls_str, "At Risk / Avg / Good", "#0D9488"))
        with k4:
            r_lvl = readiness["readiness_level"].upper()
            r_col = "#0D9488" if r_lvl == "READY" else ("#D97706" if r_lvl == "LIMITED" else "#B91C1C")
            render_html(_kpi_card_html("Training Readiness", r_lvl, "Prod Eligible" if readiness["production_eligible"] else "Non-Prod Candidate", r_col))
        with k5:
            fin_cnt = readiness["genuine_final_marks_count"]
            render_html(_kpi_card_html("Numeric Outcomes", fin_cnt, "Final_Marks present", "#7C3AED"))

        st.markdown(
            f"**Scope:** Department=`{details.get('department_name') or 'N/A'}` &bull; "
            f"Session=`{details.get('academic_session') or 'N/A'}` &bull; "
            f"Subject=`{details.get('subject_name') or 'N/A'}` &bull; "
            f"Validation=`{details.get('validation_status')}`"
        )
        st.caption(
            f"Available Pre-Exam Features ({len(readiness['available_features'])}): {', '.join(readiness['available_features'])} | "
            f"Target: Performance_Label | {ml_pipeline.get_labelling_policy_statement(thresholds)}"
        )
        for lim in readiness["limitations"]:
            st.info(lim)

    if readiness["readiness_level"] == "blocked":
        st.error("Training blocked for this dataset until minimum sample sufficiency (>= 15 rows across 2+ classes with >= 3 samples each) is met.")
        return

    with st.container(border=True):
        render_html('<div class="card-heading">Step 2: Configure Validation Split, Training Mode &amp; 10 Algorithms</div>')

        c1, c2, c3, c4 = st.columns(4)
        strat_opts = {
            "auto": "Auto (Recommended)",
            "chronological": "Chronological (Session-Ordered)",
            "student_grouped": "Student-Grouped (Leakage-Free)",
            "stratified": "Stratified Split",
        }
        sel_strat = c1.selectbox(
            "Validation Splitting Strategy",
            options=list(strat_opts.keys()),
            format_func=lambda k: strat_opts[k],
            key="ml_g3_split_strat",
        )
        mode_opts = {
            "quick": "Quick Training (Defaults + CV)",
            "advanced": "Advanced Training (Hyperparameter Tuning)",
        }
        sel_mode = c2.selectbox(
            "Training Mode",
            options=list(mode_opts.keys()),
            format_func=lambda k: mode_opts[k],
            key="ml_g3_train_mode",
        )
        imb_opts = {
            "class_weight": "Balanced Class Weights (Fold-Safe)",
            "random_oversample": "Minority Oversampling (Inside CV Folds)",
            "none": "None (Raw Distribution)",
        }
        sel_imb = c3.selectbox(
            "Class Imbalance Handling",
            options=list(imb_opts.keys()),
            format_func=lambda k: imb_opts[k],
            key="ml_g3_imb_strat",
        )
        use_cat_ctx = c4.checkbox(
            "Use Dept/Sem/Subject Context (when multi-group)",
            value=True,
            key="ml_g3_use_ctx",
        )

        st.markdown("**Select Classification Algorithms (10 Approved):**")

        def _sync_select_all():
            flag = bool(st.session_state.get("ml_g3_sel_all", True))
            for i in range(len(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS)):
                st.session_state[f"ml_g3_algo_{i}"] = flag

        select_all = st.checkbox(
            "Select All 10 Algorithms",
            value=True,
            key="ml_g3_sel_all",
            on_change=_sync_select_all,
        )
        a_left, a_right = st.columns(2)
        picked_algos: list[str] = []
        for idx, algo in enumerate(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS):
            k_box = f"ml_g3_algo_{idx}"
            if k_box not in st.session_state:
                st.session_state[k_box] = bool(select_all)
            target_col = a_left if idx < 5 else a_right
            if target_col.checkbox(algo, key=k_box):
                picked_algos.append(algo)

        is_running = bool(st.session_state.get("ml_g3_running", False))
        start_disabled = is_running or len(picked_algos) == 0
        if len(picked_algos) == 0:
            st.warning("Select at least one algorithm to start training.")

        st.caption(
            "Safety guarantee: Independent test rows remain untouched during CV, tuning, and candidate ranking. "
            "Trained candidate models save with is_active=False (never overwriting active production models automatically)."
        )
        run_clicked = st.button(
            f"Start Training ({len(picked_algos)} Algorithm{'s' if len(picked_algos) != 1 else ''})",
            type="primary",
            disabled=start_disabled,
            key="ml_g3_btn_start",
        )

        if run_clicked and not is_running:
            st.session_state["ml_g3_running"] = True
            prog_bar = st.progress(0.0, text="Preparing dataset partitions...")
            stat_line = st.empty()
            cnt_line = st.empty()
            live_tbl = st.empty()

            def _on_progress(ev: dict):
                tot = max(int(ev.get("total", 1)), 1)
                done_cnt = int(ev.get("completed", 0)) + int(ev.get("failed", 0)) + int(ev.get("skipped", 0))
                pct = min(1.0, done_cnt / tot)
                cur = ev.get("current_algorithm") or ""
                msg = ev.get("message") or ""
                prog_bar.progress(pct, text=msg)
                stat_line.markdown(f"**Current Stage:** `{cur or 'Splitting'}` — {msg}")
                cnt_line.markdown(
                    f"Completed: **{ev.get('completed', 0)}** | Failed: **{ev.get('failed', 0)}** | "
                    f"Skipped: **{ev.get('skipped', 0)}** | Elapsed: **{ev.get('elapsed_sec', 0.0):.1f}s**"
                )
                rows_live = ev.get("statuses") or []
                if rows_live:
                    live_tbl.dataframe(pd.DataFrame(rows_live), use_container_width=True, hide_index=True)

            try:
                bundle, summary_msg = ml_trainer.run_training_pipeline(
                    auth_ctx=auth_ctx,
                    dataset_id=int(selected_did),
                    selected_algorithms=picked_algos,
                    training_mode=sel_mode,
                    validation_strategy=sel_strat,
                    imbalance_strategy=sel_imb,
                    use_categorical_context=None if use_cat_ctx else False,
                    progress_callback=_on_progress,
                )
                if bundle is not None:
                    prog_bar.progress(1.0, text="Training completed.")
                    st.session_state["ml_g3_last_result"] = {
                        "training_id": bundle["training_id"],
                        "model_id": bundle["model_id"],
                        "summary_msg": summary_msg,
                    }
                    st.success(summary_msg)
                else:
                    st.error(summary_msg)
            except Exception as exc:
                st.error(f"Training run halted: {exc}")
            finally:
                st.session_state["ml_g3_running"] = False

    # Render latest persisted run summary cleanly across Streamlit reruns
    last_res = st.session_state.get("ml_g3_last_result")
    if last_res and last_res.get("training_id"):
        try:
            comp = ml_trainer.get_training_run_comparison(auth_ctx, int(last_res["training_id"]))
            with st.container(border=True):
                render_html('<div class="card-heading">Latest Training Run Summary &amp; Partition Audit</div>')
                sp = comp.get("split_details") or {}
                st.markdown(f"**Selected Split Strategy:** `{comp['validation_strategy']}` — {sp.get('reason', '')}")
                s1, s2, s3 = st.columns(3)
                s1.metric("Train Records (Unique)", f"{sp.get('train_count', 0)} ({sp.get('unique_students_train', 0)})")
                s2.metric("Validation Records (Unique)", f"{sp.get('val_count', 0)} ({sp.get('unique_students_val', 0)})")
                s3.metric("Indep. Test Records (Unique)", f"{sp.get('test_count', 0)} ({sp.get('unique_students_test', 0)})")
                st.caption(
                    f"Overlap Audits — Student(Train∩Val={sp.get('student_overlap_train_val', 0)}, "
                    f"Train∩Test={sp.get('student_overlap_train_test', 0)}, Val∩Test={sp.get('student_overlap_val_test', 0)}) | "
                    f"Session(Train∩Test={sp.get('session_overlap_train_test', 0)}) | "
                    f"Production Activation: **False (Candidate Saved)**"
                )
                ind_t = comp.get("independent_test") or {}
                st.info(
                    f"**Recommended Validation Candidate:** `{comp['selected_algorithm']}` (`model_id={comp['model_id']}`, status=`{comp['model_status']}`) | "
                    f"**Untouched Independent Test Macro-F1:** `{ind_t.get('macro_f1', 'N/A')}` | "
                    f"**At-Risk Recall (Test):** `{ind_t.get('at_risk_recall', 'N/A')}` | "
                    f"**Acceptance:** {comp['acceptance_notes']}"
                )
        except Exception:
            pass


def _render_algorithm_comparison_tab(auth_ctx):
    """Tab 4: Advanced Persisted 10-Algorithm Comparison Dashboard & Candidate Ranking Rationale (Phase G4)."""
    runs_df = ml_trainer.list_training_runs_df(auth_ctx)
    if runs_df.empty:
        with st.container(border=True):
            render_html('<div class="card-heading">10-Algorithm Evaluation &amp; Comparison</div>')
            st.info("No training runs have been executed yet. Open Tab `3. Model Training` to train and benchmark algorithms on a validated historical dataset.")
        return

    selected_tid = st.selectbox(
        "Select Training Run to Inspect",
        options=runs_df["training_id"].tolist(),
        format_func=lambda tid: (
            f"Run #{tid} | {runs_df.loc[runs_df['training_id'] == tid, 'selected_algorithm'].iloc[0]} | "
            f"{runs_df.loc[runs_df['training_id'] == tid, 'dataset_reference'].iloc[0]} | "
            f"Mode: {runs_df.loc[runs_df['training_id'] == tid, 'training_mode'].iloc[0]} | "
            f"{runs_df.loc[runs_df['training_id'] == tid, 'trained_at'].iloc[0]}"
        ),
        key="ml_g3_comp_pick",
    )

    comp = ml_evaluation.get_model_evaluation_report_data(auth_ctx, int(selected_tid))
    if comp["dataset_source_type"] == "synthetic_demo":
        st.warning(
            "**SYNTHETIC DEMONSTRATION RUN** — Metrics below come from synthetic demo data and must NOT be treated as real-world institutional accuracy. "
            "Synthetic models are permanently blocked from production activation."
        )
    elif not comp.get("provenance_confirmed"):
        st.info(
            "**Dataset Provenance Unconfirmed:** Even if statistical validation passes, production eligibility remains blocked until an authorized Faculty member confirms genuine institutional provenance in Tab 1."
        )

    eval_df = comp["evaluations_df"]
    val_sum = comp.get("validation_summary") or {}
    ind_test = comp.get("independent_test") or {}
    completed_algos = eval_df[eval_df["Status"] == "Completed"]["Algorithm"].tolist() if not eval_df.empty else []
    failed_algos = eval_df[eval_df["Status"] == "Failed"]["Algorithm"].tolist() if not eval_df.empty else []
    skipped_algos = eval_df[eval_df["Status"] == "Skipped"]["Algorithm"].tolist() if not eval_df.empty else []
    requested_algos = comp.get("algorithms_requested") or eval_df["Algorithm"].tolist()

    # Complete Run Metadata Strip (all Section 2 required fields)
    with st.container(border=True):
        render_html('<div class="card-heading">Training Run Audit Metadata &amp; Scope</div>')
        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f"**Training Run:** `#{comp['training_id']}`  \n"
            f"**Timestamp:** `{comp['trained_at']}`  \n"
            f"**Dataset & Version:** `{comp['dataset_reference']}` (v{comp.get('dataset_version') or 1})  \n"
            f"**Dataset Source Type:** `{comp['dataset_source_type']}`"
        )
        m2.markdown(
            f"**Validation Strategy:** `{comp['validation_strategy']}`  \n"
            f"**Selected Algorithms ({len(requested_algos)}):** {', '.join(requested_algos)}  \n"
            f"**Succeeded ({len(completed_algos)}):** {', '.join(completed_algos) or 'None'}"
        )
        m3.markdown(
            f"**Failed ({len(failed_algos)}):** {', '.join(failed_algos) or 'None'}  \n"
            f"**Skipped ({len(skipped_algos)}):** {', '.join(skipped_algos) or 'None'}  \n"
            f"**Recommended Candidate:** `{comp['selected_algorithm']}` (`{comp['model_version']}`)  \n"
            f"**Acceptance:** `{'PASSED' if comp['acceptance_passed'] else 'BLOCKED'}` | `is_active={comp['is_active']}`"
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(_kpi_card_html("Recommended Model", comp["selected_algorithm"], f"Model #{comp['model_id']} ({comp['training_mode']})", "#1B2340"))
    with k2:
        vmf1 = val_sum.get("macro_f1")
        render_html(_kpi_card_html("Validation Macro-F1", f"{vmf1*100:.1f}%" if vmf1 is not None else "N/A", f"Baseline: {(comp.get('baseline_macro_f1') or 0)*100:.1f}%", "#0D9488"))
    with k3:
        var_r = val_sum.get("at_risk_recall")
        var_p = val_sum.get("at_risk_precision")
        render_html(_kpi_card_html("Val At-Risk Recall", f"{var_r*100:.1f}%" if var_r is not None else "N/A", f"Precision: {var_p*100:.1f}%" if var_p is not None else "Precision: N/A", "#B45309"))
    with k4:
        it_f1 = ind_test.get("macro_f1")
        render_html(_kpi_card_html("Indep. Test Macro-F1", f"{it_f1*100:.1f}%" if it_f1 is not None else "N/A", f"Test n={ind_test.get('test_samples', 0)} (untouched)", "#2563EB"))
    with k5:
        elig_lbl = "ELIGIBLE (G5)" if comp.get("production_eligible") else ("PASSED / PROV PENDING" if comp["acceptance_passed"] else "BLOCKED")
        elig_col = "#0D9488" if comp.get("production_eligible") else ("#D97706" if comp["acceptance_passed"] else "#B91C1C")
        render_html(_kpi_card_html("Acceptance & Eligibility", elig_lbl, f"is_active={comp['is_active']}", elig_col))

    # Sortable 10-Algorithm Comparison Table
    with st.container(border=True):
        render_html('<div class="card-heading">Sortable 10-Algorithm Comparison Table (Validation / Cross-Validation Only)</div>')
        disp_cols = [
            "Algorithm", "Status", "Recommended", "Val Accuracy", "Balanced Accuracy",
            "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1",
            "At-Risk Precision", "At-Risk Recall", "CV Mean", "CV Std",
            "Train Macro-F1", "Duration (s)", "ROC-AUC (OvR)", "PR-AUC (At-Risk)", "Notes",
        ]
        st.dataframe(
            eval_df[[c for c in disp_cols if c in eval_df.columns]].fillna("N/A"),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "**Transparent Candidate Ranking & Anti-Leakage Tie-Breaking Policy:** Algorithms are ranked strictly on **Validation/CV metrics** "
            "(NEVER using Independent Test scores) in priority order: (1) `Validation Macro-F1` → (2) `At-Risk Recall` → (3) `Balanced Accuracy` → "
            "(4) `At-Risk Precision` → (5) lower `CV Std` stability → (6) lower Train-vs-Val overfitting gap. "
            f"**Acceptance Result:** {comp['acceptance_notes']}"
        )

    # 6 Interactive Plotly Comparison Charts
    done_df = eval_df[eval_df["Status"] == "Completed"].copy() if not eval_df.empty else pd.DataFrame()
    if not done_df.empty:
        ct1, ct2, ct3 = st.tabs([
            "Accuracy, Macro-F1 & At-Risk Recall",
            "Duration & Cross-Validation Stability",
            "Training vs Validation Overfit Check",
        ])
        with ct1:
            g1, g2, g3 = st.columns(3)
            with g1:
                fig_acc = px.bar(
                    done_df.melt(id_vars=["Algorithm"], value_vars=["Val Accuracy", "Balanced Accuracy"], var_name="Metric", value_name="Score"),
                    x="Algorithm", y="Score", color="Metric", barmode="group", range_y=[0.0, 1.05],
                    title="Accuracy & Balanced Accuracy",
                )
                fig_acc.update_layout(height=330, margin=dict(t=40, b=30, l=12, r=12), xaxis_tickangle=-35)
                st.plotly_chart(fig_acc, use_container_width=True, key=f"g4_acc_bar_{comp['training_id']}")
            with g2:
                fig_f1 = px.bar(
                    done_df.melt(id_vars=["Algorithm"], value_vars=["Macro F1", "Weighted F1"], var_name="Metric", value_name="Score"),
                    x="Algorithm", y="Score", color="Metric", barmode="group", range_y=[0.0, 1.05],
                    title="Macro F1 vs Weighted F1",
                )
                fig_f1.update_layout(height=330, margin=dict(t=40, b=30, l=12, r=12), xaxis_tickangle=-35)
                st.plotly_chart(fig_f1, use_container_width=True, key=f"g4_f1_bar_{comp['training_id']}")
            with g3:
                fig_ar = px.bar(
                    done_df.melt(id_vars=["Algorithm"], value_vars=["At-Risk Recall", "At-Risk Precision"], var_name="Metric", value_name="Score"),
                    x="Algorithm", y="Score", color="Metric", barmode="group", range_y=[0.0, 1.05],
                    title="At-Risk Recall & Precision",
                )
                fig_ar.update_layout(height=330, margin=dict(t=40, b=30, l=12, r=12), xaxis_tickangle=-35)
                st.plotly_chart(fig_ar, use_container_width=True, key=f"g4_ar_bar_{comp['training_id']}")

        with ct2:
            d1, d2 = st.columns(2)
            with d1:
                fig_dur = px.bar(
                    done_df.sort_values("Duration (s)", ascending=True),
                    x="Duration (s)", y="Algorithm", orientation="h",
                    title="Fit Duration Comparison (Seconds)",
                )
                fig_dur.update_layout(height=340, margin=dict(t=40, b=20, l=16, r=16))
                st.plotly_chart(fig_dur, use_container_width=True, key=f"g4_dur_bar_{comp['training_id']}")
            with d2:
                cv_df = done_df[done_df["CV Mean"].notna()].copy()
                if not cv_df.empty:
                    fig_cv = px.bar(
                        cv_df,
                        x="Algorithm",
                        y="CV Mean",
                        error_y="CV Std" if "CV Std" in cv_df.columns else None,
                        range_y=[0.0, 1.08],
                        title="Cross-Validation Mean Macro-F1 (± Std Dev)",
                    )
                    fig_cv.update_layout(height=340, margin=dict(t=40, b=30, l=16, r=16), xaxis_tickangle=-30)
                    st.plotly_chart(fig_cv, use_container_width=True, key=f"g4_cv_stab_{comp['training_id']}")
                else:
                    st.info("Cross-validation stability data unavailable for this run.")

        with ct3:
            tv_df = done_df[done_df["Train Macro-F1"].notna()].copy()
            if not tv_df.empty:
                fig_tv = px.bar(
                    tv_df.melt(id_vars=["Algorithm"], value_vars=["Train Macro-F1", "Macro F1"], var_name="Partition", value_name="Macro-F1"),
                    x="Algorithm", y="Macro-F1", color="Partition", barmode="group", range_y=[0.0, 1.05],
                    title="Training vs Validation Macro-F1 (Overfitting Gap Inspection)",
                )
                fig_tv.update_layout(height=340, margin=dict(t=40, b=30, l=16, r=16), xaxis_tickangle=-30)
                st.plotly_chart(fig_tv, use_container_width=True, key=f"g4_tv_bar_{comp['training_id']}")
            else:
                st.info("Training-partition scores were not recorded for this legacy run.")

    # Quick Untouched Independent Test Summary Card
    with st.container(border=True):
        render_html('<div class="card-heading">Selected Candidate — Hyperparameters &amp; Independent Test Snapshot</div>')
        i1, i2 = st.columns(2, gap="medium")
        with i1:
            cm = ind_test.get("confusion_matrix") or []
            if cm:
                fig_cm = px.imshow(
                    cm, x=ml_validation.CLASS_LABELS, y=ml_validation.CLASS_LABELS,
                    text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual"},
                )
                fig_cm.update_layout(height=290, margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_cm, use_container_width=True, key=f"g3_test_cm_{comp['training_id']}")
            else:
                st.info("Independent test confusion matrix unavailable.")
        with i2:
            st.markdown(f"**Best Algorithm:** `{comp['selected_algorithm']}` (`{comp['model_version']}`)")
            st.markdown(f"**Independent Test Accuracy:** `{ind_test.get('accuracy', 'N/A')}` | **Balanced Accuracy:** `{ind_test.get('balanced_accuracy', 'N/A')}`")
            st.markdown(f"**Independent Test Macro-F1:** `{ind_test.get('macro_f1', 'N/A')}` | **At-Risk Recall:** `{ind_test.get('at_risk_recall', 'N/A')}`")
            sel_row = eval_df[eval_df["Algorithm"] == comp["selected_algorithm"]]
            if not sel_row.empty:
                st.markdown("**Recorded Hyperparameters:**")
                st.json(sel_row.iloc[0]["Hyperparameters"] or {"default": "standard reproducible defaults"})
            reg_m = comp.get("regressor") or {}
            st.caption(f"Auxiliary Regressor Status: {reg_m.get('status', 'skipped')} (R2={reg_m.get('r2', 'N/A')}, MAE={reg_m.get('mae', 'N/A')})")
            st.caption("Open Tab `5. Model Evaluation` for deep ROC/PR curves, calibration diagnostics, learning curves, feature importance, group analysis & PDF/Excel exports.")


def render_model_evaluation_workspace(auth_ctx, *, read_only_role: str = "faculty", widget_prefix: str = "ml_g4"):
    """
    Reusable Phase G4 Model Evaluation Workspace (Sections 3, 4, 5, 6 & 7).
    Honors Faculty / HOD (department read-only) / Principal (college-wide read-only) scopes.
    """
    runs_df = ml_trainer.list_training_runs_df(auth_ctx)
    if runs_df.empty:
        with st.container(border=True):
            render_html('<div class="card-heading">Phase G4 Model Evaluation &amp; Diagnostics</div>')
            st.info("No completed training runs available within your authorized scope yet.")
        return

    selected_tid = st.selectbox(
        "Select Training Run for Deep Evaluation",
        options=runs_df["training_id"].tolist(),
        format_func=lambda tid: (
            f"Run #{tid} | {runs_df.loc[runs_df['training_id'] == tid, 'selected_algorithm'].iloc[0]} | "
            f"{runs_df.loc[runs_df['training_id'] == tid, 'dataset_reference'].iloc[0]} | "
            f"{runs_df.loc[runs_df['training_id'] == tid, 'trained_at'].iloc[0]}"
        ),
        key=f"{widget_prefix}_eval_pick",
    )
    ev = ml_evaluation.get_model_evaluation_report_data(auth_ctx, int(selected_tid))
    artifacts = ev.get("artifacts") or {}
    val_sum = ev.get("validation_summary") or {}
    ind = ev.get("independent_test") or {}
    split_d = ev.get("split_details") or {}
    eval_df = ev["evaluations_df"]

    if ev["dataset_source_type"] == "synthetic_demo":
        st.error(
            "**SYNTHETIC DEMONSTRATION RUN — NON-PRODUCTION:** Metrics below come from synthetic test data. "
            "Perfect synthetic accuracy does NOT confer production eligibility; export files carry a synthetic watermark."
        )
    elif not ev.get("provenance_confirmed"):
        st.warning(
            "**UNCONFIRMED PROVENANCE:** This dataset has not yet received Faculty institutional provenance attestation in Tab 1 "
            "(test/unverified datasets cannot advance to Phase G5 production activation)."
        )

    # Downloadable Model Evaluation Reports (Faculty Section 6)
    if read_only_role == "faculty":
        with st.container(border=True):
            render_html('<div class="card-heading">Export Auditable Evaluation Reports</div>')
            d1, d2, d3 = st.columns(3)
            slug = f"sistecr_run_{ev['training_id']}_{ev['model_version']}"
            d1.download_button(
                "Download PDF Evaluation Report",
                data=ml_evaluation.generate_model_evaluation_pdf_bytes(ev),
                file_name=f"{slug}_evaluation.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"{widget_prefix}_dl_pdf",
            )
            d2.download_button(
                "Download Excel Comparison Report",
                data=ml_evaluation.generate_algorithm_comparison_excel_bytes(ev),
                file_name=f"{slug}_comparison.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"{widget_prefix}_dl_xlsx",
            )
            d3.download_button(
                "Download CSV Evaluation Metrics",
                data=ml_evaluation.generate_evaluation_csv_bytes(ev),
                file_name=f"{slug}_metrics.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{widget_prefix}_dl_csv",
            )
    else:
        st.caption(
            f"Read-Only ML Governance Scope ({'Department-Scoped HOD View' if read_only_role == 'hod' else 'College-Wide Principal Oversight'}): "
            "Model training, dataset ingestion, provenance confirmation, and activation controls belong strictly to Faculty/Phase G5 governance."
        )

    # A. Performance Overview
    with st.container(border=True):
        render_html('<div class="card-heading">A. Performance Overview &amp; Partition Separation</div>')
        c1, c2, c3, c4, c5 = st.columns(5)
        tr_f1 = val_sum.get("train_macro_f1")
        va_f1 = val_sum.get("macro_f1")
        cv_f1 = val_sum.get("cv_macro_f1")
        te_f1 = ind.get("macro_f1")
        c1.markdown(_kpi_card_html("Selected Algorithm", ev["selected_algorithm"], f"{ev['model_version']}", "#1B2340"), unsafe_allow_html=True)
        c2.markdown(_kpi_card_html("Train Macro-F1", f"{tr_f1*100:.1f}%" if tr_f1 is not None else "N/A", f"n={split_d.get('train_count', 'N/A')}", "#475569"), unsafe_allow_html=True)
        c3.markdown(_kpi_card_html("Val / CV Macro-F1", f"{va_f1*100:.1f}%" if va_f1 is not None else "N/A", f"CV Mean: {f'{cv_f1*100:.1f}%' if cv_f1 is not None else 'N/A'}", "#0D9488"), unsafe_allow_html=True)
        c4.markdown(_kpi_card_html("Indep. Test Macro-F1", f"{te_f1*100:.1f}%" if te_f1 is not None else "N/A", f"Untouched n={ind.get('test_samples', 0)}", "#2563EB"), unsafe_allow_html=True)
        conf_lbl = "Calibrated" if ev["probabilities_calibrated"] else "N/A (Uncalibrated)"
        conf_col = "#0D9488" if ev["probabilities_calibrated"] else "#D97706"
        c5.markdown(_kpi_card_html("Confidence Availability", conf_lbl, f"Status: {ev['model_status']}", conf_col), unsafe_allow_html=True)

        st.markdown(
            f"**Dataset:** `{ev['dataset_reference']}` (Source: `{ev['dataset_source_type']}`) | "
            f"**Split Strategy:** `{ev['validation_strategy']}` (`Train={split_d.get('train_count', 'N/A')}, Val={split_d.get('val_count', 'N/A')}, Test={split_d.get('test_count', 'N/A')}`) | "
            f"**Class Balance:** `{ev.get('dataset_class_distribution') or {}}` | "
            f"**Production Active:** `{ev['is_active']}`"
        )

    # B. Classification Report + C. Confusion Matrix & Misclassification Analysis
    b_col, c_col = st.columns([1.0, 1.35], gap="medium")
    with b_col:
        with st.container(border=True):
            render_html('<div class="card-heading">B. Classification Report</div>')
            split_choice = st.radio(
                "Evaluation Partition",
                ["Independent Test (Untouched)", "Validation / CV"],
                horizontal=True,
                key=f"{widget_prefix}_cls_part",
            )
            src_m = ind if split_choice.startswith("Independent") else val_sum
            per_cls = src_m.get("per_class") or {}
            rep_rows = []
            for lbl in ml_validation.CLASS_LABELS:
                cm_r = per_cls.get(lbl, {})
                rep_rows.append({
                    "Class": lbl,
                    "Precision": cm_r.get("precision", "N/A"),
                    "Recall": cm_r.get("recall", "N/A"),
                    "F1-Score": cm_r.get("f1", "N/A"),
                    "Support": cm_r.get("support", 0),
                })
            tot_sup = sum(int(r["Support"]) for r in rep_rows if isinstance(r["Support"], (int, float)))
            rep_rows.append({
                "Class": "Macro Average",
                "Precision": src_m.get("macro_precision", "N/A"),
                "Recall": src_m.get("macro_recall", "N/A"),
                "F1-Score": src_m.get("macro_f1", "N/A"),
                "Support": tot_sup,
            })
            rep_rows.append({
                "Class": "Weighted Average",
                "Precision": "N/A",
                "Recall": src_m.get("accuracy", "N/A"),
                "F1-Score": src_m.get("weighted_f1", "N/A"),
                "Support": tot_sup,
            })
            st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

    with c_col:
        with st.container(border=True):
            render_html('<div class="card-heading">C. Confusion Matrix &amp; Misclassification Analysis</div>')
            cm_key = "test_confusion" if split_choice.startswith("Independent") else "validation_confusion"
            cm_info = artifacts.get(cm_key)
            if not cm_info and src_m.get("confusion_matrix"):
                cm_info = ml_evaluation.compute_misclassification_analysis(src_m["confusion_matrix"])
            if cm_info:
                hm1, hm2 = st.columns(2)
                fig_raw = px.imshow(
                    cm_info["raw_matrix"], x=ml_validation.CLASS_LABELS, y=ml_validation.CLASS_LABELS,
                    text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual"}, title="Raw Counts",
                )
                fig_raw.update_layout(height=270, margin=dict(t=36, b=16, l=16, r=16))
                hm1.plotly_chart(fig_raw, use_container_width=True, key=f"{widget_prefix}_cm_raw_{cm_key}")

                fig_norm = px.imshow(
                    cm_info["normalized_pct_matrix"], x=ml_validation.CLASS_LABELS, y=ml_validation.CLASS_LABELS,
                    text_auto=".1f", color_continuous_scale="Teal",
                    labels={"x": "Predicted", "y": "Actual"}, title="Row-Normalized (%)",
                )
                fig_norm.update_layout(height=270, margin=dict(t=36, b=16, l=16, r=16))
                hm2.plotly_chart(fig_norm, use_container_width=True, key=f"{widget_prefix}_cm_norm_{cm_key}")

                st.markdown(
                    f"**Correct:** `{cm_info['correct_count']}/{cm_info['total_samples']}` | "
                    f"**Incorrect:** `{cm_info['incorrect_count']}` | "
                    f"**At-Risk False Negatives:** `{cm_info['at_risk_fn_total']}` "
                    f"(`{cm_info['at_risk_fn_to_average']}` predicted Average, `{cm_info['at_risk_fn_to_good']}` predicted Good) | "
                    f"**At-Risk False Positives:** `{cm_info['at_risk_fp_total']}`"
                )
                st.caption(cm_info["academic_significance"])
            else:
                st.info("Confusion matrix unavailable for this partition.")

    # D. ROC-AUC & E. Precision-Recall Curves
    d_col, e_col = st.columns(2, gap="medium")
    curves_data = artifacts.get("test_curves") if split_choice.startswith("Independent") else artifacts.get("validation_curves")
    with d_col:
        with st.container(border=True):
            render_html('<div class="card-heading">D. Multiclass One-vs-Rest ROC-AUC Analysis</div>')
            if curves_data and curves_data.get("available"):
                fig_roc = go.Figure()
                for lbl, clr in (("At Risk", "#B91C1C"), ("Average", "#D97706"), ("Good", "#0D9488")):
                    cd = (curves_data.get("roc_curves") or {}).get(lbl) or {}
                    if cd.get("available"):
                        fig_roc.add_trace(go.Scatter(x=cd["fpr"], y=cd["tpr"], mode="lines", name=f"{lbl} (AUC={cd['auc']})", line=dict(color=clr, width=2.2)))
                if curves_data.get("micro_roc_curve"):
                    mc = curves_data["micro_roc_curve"]
                    fig_roc.add_trace(go.Scatter(x=mc["fpr"], y=mc["tpr"], mode="lines", name=f"Micro-Avg (AUC={curves_data.get('micro_roc_auc')})", line=dict(color="#2563EB", dash="dot", width=2)))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#94A3B8", dash="dash")))
                fig_roc.update_layout(height=320, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_roc, use_container_width=True, key=f"{widget_prefix}_roc_{split_choice[:4]}")
                st.caption(
                    f"Macro-Average ROC-AUC: `{curves_data.get('macro_roc_auc') if curves_data.get('macro_roc_auc') is not None else 'N/A'}` | "
                    f"Micro-Average ROC-AUC: `{curves_data.get('micro_roc_auc') if curves_data.get('micro_roc_auc') is not None else 'N/A'}`"
                )
            else:
                st.info(
                    f"ROC-AUC curves: **N/A** ({(curves_data or {}).get('reason', 'Genuine per-sample ROC curve data unavailable without retraining or uncalibrated scores.')})"
                )

    with e_col:
        with st.container(border=True):
            render_html('<div class="card-heading">E. Precision-Recall Curves &amp; At-Risk Average Precision</div>')
            if curves_data and curves_data.get("available"):
                fig_pr = go.Figure()
                for lbl, clr in (("At Risk", "#B91C1C"), ("Average", "#D97706"), ("Good", "#0D9488")):
                    pd_c = (curves_data.get("pr_curves") or {}).get(lbl) or {}
                    if pd_c.get("available"):
                        fig_pr.add_trace(go.Scatter(x=pd_c["recall"], y=pd_c["precision"], mode="lines", name=f"{lbl} (AP={pd_c['ap']})", line=dict(color=clr, width=2.8 if lbl == "At Risk" else 2.0)))
                fig_pr.update_layout(height=320, xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1.02], yaxis_range=[0, 1.05], margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_pr, use_container_width=True, key=f"{widget_prefix}_pr_{split_choice[:4]}")
                ar_ap = curves_data.get("at_risk_average_precision")
                st.caption(
                    f"**At-Risk Average Precision (AP):** `{ar_ap if ar_ap is not None else 'N/A'}` | "
                    f"Macro Average Precision: `{curves_data.get('macro_average_precision') if curves_data.get('macro_average_precision') is not None else 'N/A'}`"
                )
            else:
                st.info(
                    f"Precision-Recall curves: **N/A** ({(curves_data or {}).get('reason', 'Genuine Precision-Recall curve data unavailable.')})"
                )

    # F. Cross-Validation & Learning Curves + G. Calibration & Reliability
    f_col, g_col = st.columns(2, gap="medium")
    with f_col:
        with st.container(border=True):
            render_html('<div class="card-heading">F. Cross-Validation Stability &amp; Learning Curves (Train/Val Only)</div>')
            sel_ev_row = eval_df[eval_df["Algorithm"] == ev["selected_algorithm"]]
            fold_scores = sel_ev_row.iloc[0]["CV Fold Scores"] if (not sel_ev_row.empty and "CV Fold Scores" in sel_ev_row.columns) else []
            if fold_scores:
                f_df = pd.DataFrame({"Fold": [f"Fold {i+1}" for i in range(len(fold_scores))], "Macro-F1": fold_scores})
                fig_folds = px.bar(f_df, x="Fold", y="Macro-F1", range_y=[0, 1.05], title=f"CV Fold Scores (Mean={val_sum.get('cv_macro_f1')}, Std={val_sum.get('cv_std')})")
                fig_folds.update_layout(height=230, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_folds, use_container_width=True, key=f"{widget_prefix}_cv_folds")
            else:
                st.info("Per-fold CV scores unavailable for this run.")

            lc = artifacts.get("learning_curves") or {}
            if lc.get("available"):
                fig_lc = go.Figure()
                fig_lc.add_trace(go.Scatter(x=lc["train_sizes"], y=lc["train_scores_mean"], mode="lines+markers", name="Training Macro-F1", line=dict(color="#1B2340")))
                fig_lc.add_trace(go.Scatter(x=lc["train_sizes"], y=lc["val_scores_mean"], mode="lines+markers", name="CV Validation Macro-F1", line=dict(color="#0D9488")))
                fig_lc.update_layout(height=250, xaxis_title="Training Subset Size", yaxis_title="Macro-F1", yaxis_range=[0, 1.05], title="Learning Curve (Zero Test Leakage)", margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_lc, use_container_width=True, key=f"{widget_prefix}_lc")
                st.caption(f"Fit Diagnosis: **{lc.get('diagnosis')}**")
            else:
                st.info(f"Learning Curve: {lc.get('reason', 'Unavailable (legacy or < 12 training rows).')}")

    with g_col:
        with st.container(border=True):
            render_html('<div class="card-heading">G. Probability Calibration &amp; Reliability Diagnostics</div>')
            cal_info = artifacts.get("calibration_reliability") or {}
            st.markdown(
                f"**Confidence Availability:** `{cal_info.get('confidence_status', 'Available' if ev['probabilities_calibrated'] else 'N/A')}`  \n"
                f"**Calibration Strategy:** `{cal_info.get('calibration_strategy', 'N/A')}`  \n"
                f"**Calibration Sample Count:** `{cal_info.get('calibration_samples', 'N/A')}` (min class=`{cal_info.get('calibration_min_class', 'N/A')}`)  \n"
                f"**Brier Score:** `{cal_info.get('brier_score') if cal_info.get('brier_score') is not None else 'N/A'}` | "
                f"**Log Loss:** `{cal_info.get('log_loss') if cal_info.get('log_loss') is not None else 'N/A'}`"
            )
            if cal_info.get("available") and cal_info.get("curves"):
                fig_cal = go.Figure()
                fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(color="#94A3B8", dash="dash")))
                for lbl, clr in (("At Risk", "#B91C1C"), ("Average", "#D97706"), ("Good", "#0D9488")):
                    cc = (cal_info.get("curves") or {}).get(lbl) or {}
                    if cc.get("available"):
                        fig_cal.add_trace(go.Scatter(x=cc["mean_predicted"], y=cc["fraction_positive"], mode="lines+markers", name=lbl, line=dict(color=clr)))
                fig_cal.update_layout(height=280, xaxis_title="Mean Predicted Probability", yaxis_title="Observed Fraction Positive", margin=dict(t=24, b=20, l=20, r=20))
                st.plotly_chart(fig_cal, use_container_width=True, key=f"{widget_prefix}_cal")
            else:
                st.warning(cal_info.get("note") or "Calibrated probabilities unavailable; confidence scores are displayed as N/A with no fabricated percentages.")
            st.caption(cal_info.get("reliability_caveat") or "Meeting the minimum calibration sample floor does NOT guarantee trustworthy probability estimates.")

    # Section 4: Initial Feature Importance & Section 5: Academic Group Performance Analysis
    fi_col, grp_col = st.columns(2, gap="medium")
    with fi_col:
        with st.container(border=True):
            render_html('<div class="card-heading">Initial Feature Importance (Pre-Exam Indicators)</div>')
            fi = artifacts.get("feature_importance") or {}
            st.caption(f"Native Method: {fi.get('native_method', 'N/A')}")
            nat_rows = fi.get("native_importances") or []
            perm_rows = fi.get("permutation_importances") or []
            if nat_rows:
                fig_fi = px.bar(
                    pd.DataFrame(nat_rows).sort_values("importance", ascending=True),
                    x="importance", y="feature", orientation="h", color="direction",
                    title="Model-Appropriate Feature Importance",
                )
                fig_fi.update_layout(height=270, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_fi, use_container_width=True, key=f"{widget_prefix}_fi_nat")
            if perm_rows:
                st.dataframe(pd.DataFrame(perm_rows), use_container_width=True, hide_index=True)
            elif fi.get("permutation_note"):
                st.info(fi["permutation_note"])
            st.caption(fi.get("statistical_notice") or "Statistical associations only — not causal proof. Full global/local SHAP & What-If Analysis unlock in Phase G7.")

    with grp_col:
        with st.container(border=True):
            render_html('<div class="card-heading">Academic Group Slice Performance (Small-Group Protected)</div>')
            ga = artifacts.get("group_analysis") or {}
            grp_rows = ga.get("rows") or []
            if grp_rows:
                st.dataframe(pd.DataFrame(grp_rows).fillna("Suppressed / N/A"), use_container_width=True, hide_index=True)
            else:
                st.info("No academic subgroup metadata recorded for this evaluation slice.")
            st.caption(ga.get("fairness_notice") or "Subgroups below n=5 are suppressed to prevent unreliable estimates. Sensitive demographics are never used as default features.")

    # H. Model Reliability, Uncertainty & Limitations
    with st.container(border=True):
        render_html('<div class="card-heading">H. Model Reliability, Uncertainty Intervals &amp; Limitations</div>')
        uncer = artifacts.get("uncertainty_intervals") or {}
        if uncer.get("warning"):
            st.warning(uncer["warning"])
        st.markdown(
            f"- **Dataset Provenance:** `{'Confirmed Institutional Records' if ev.get('provenance_confirmed') else 'Unconfirmed — Cannot Promote to Production'}` | Source Type: `{ev['dataset_source_type']}`  \n"
            f"- **Baseline Comparison:** Validation Macro-F1 `{val_sum.get('macro_f1', 'N/A')}` vs Stratified Naive Baseline `{ev.get('baseline_macro_f1', 'N/A')}`  \n"
            f"- **Independent Test Sample Size:** `n={ind.get('test_samples', 0)}` | Accuracy 95% Wilson CI: `{uncer.get('accuracy_ci_95', 'N/A')}` | Macro-F1 95% Bootstrap CI: `{uncer.get('macro_f1_ci_95', 'N/A')}`  \n"
            f"- **Anti-Leakage Audit:** `student_overlap_train_test={split_d.get('student_overlap_train_test', 'N/A')}`, `student_overlap_train_val={split_d.get('student_overlap_train_val', 'N/A')}` (Post-exam `Final_Marks` strictly excluded from predictive inputs)  \n"
            f"- **Missing Feature Rates:** `{ev.get('dataset_missing_summary') or {}}`  \n"
            f"- **Acceptance Gate:** `{'PASSED' if ev['acceptance_passed'] else 'BLOCKED'}` — {ev['acceptance_notes']}  \n"
            f"- **Production Activation Policy:** `is_active={ev['is_active']}` (Manual activation & rollback managed in Tab 6; synthetic models can never activate regardless of accuracy)."
        )

    # I. Global Explainable AI (SHAP) Section (Phase G7)
    _render_global_xai_section(
        auth_ctx,
        selected_ev=ev,
        all_runs_df=runs_df,
        widget_prefix=f"{widget_prefix}_gxai",
    )


def _render_global_xai_section(
    auth_ctx,
    *,
    selected_ev: dict,
    all_runs_df: pd.DataFrame,
    widget_prefix: str = "gxai",
) -> None:
    """Render Global Explainable AI (SHAP) inside Model Evaluation Tab 5 (no raw PII exposure)."""
    with st.container(border=True):
        render_html('<div class="card-heading">I. Global Explainable AI (SHAP Attribution &amp; Model Behavior)</div>')
        st.caption(
            "Computes verified SHAP attributions across anonymized training cohort slices (zero student identifiers exposed and zero independent test-set tuning leakage)."
        )
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.0, 1.0, 1.4])
        exp_cls = ctrl1.selectbox(
            "Explained Output Class",
            options=["At Risk", "Average", "Good"],
            index=0,
            key=f"{widget_prefix}_cls",
        )
        max_n = ctrl2.slider("Sample Cap", 10, 80, 40, 10, key=f"{widget_prefix}_maxn")
        want_inter = ctrl3.checkbox(
            "Compute Interactions (Tree models)",
            value=False,
            key=f"{widget_prefix}_inter",
        )
        cmp_opts = {}
        if all_runs_df is not None and not all_runs_df.empty:
            for _, rr in all_runs_df.iterrows():
                mid = int(rr["model_id"])
                if mid != int(selected_ev["model_id"]):
                    m_ver = rr.get("model_version") or f"Run #{rr.get('training_id', mid)}"
                    m_alg = rr.get("selected_algorithm") or rr.get("model_name") or "Model"
                    cmp_opts[f"{m_ver} ({m_alg})"] = mid
        cmp_picks = ctrl4.multiselect(
            "Compare Compatible Versions",
            options=list(cmp_opts.keys()),
            default=[],
            key=f"{widget_prefix}_cmp",
        )
        cmp_ids = [cmp_opts[k] for k in cmp_picks]

        with st.spinner("Computing Global SHAP attributions..."):
            gx = ml_explainer.compute_global_shap_explanation(
                auth_ctx,
                int(selected_ev["model_id"]),
                explained_class=exp_cls,
                max_samples=int(max_n),
                include_interactions=bool(want_inter),
                compare_model_ids=cmp_ids,
            )

        if not gx.get("available"):
            st.warning(gx.get("reason") or "Global SHAP explanation is unavailable for this model artifact.")
            return

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.markdown(_kpi_card_html("Explainer Method", gx["explainer_method"], f"Algo: {gx['algorithm']}", "#1B2340"), unsafe_allow_html=True)
        mk2.markdown(_kpi_card_html("Output Space", gx["output_space"].replace("_", " ").title(), "Calibrated" if gx["probabilities_calibrated"] else "Uncalibrated", "#2563EB"), unsafe_allow_html=True)
        mk3.markdown(_kpi_card_html("Explained Sample Size", gx["explained_sample_size"], gx["background_strategy"][:45], "#0D9488"), unsafe_allow_html=True)
        mk4.markdown(_kpi_card_html("Additivity Audit", "Verified" if gx["additivity_verified"] else "Check Delta", f"Max delta: {gx['max_additivity_delta']}", "#0D9488" if gx["additivity_verified"] else "#D97706"), unsafe_allow_html=True)

        imp_df = pd.DataFrame(gx["importance_rows"])
        g_left, g_right = st.columns(2, gap="medium")
        with g_left:
            if not imp_df.empty:
                fig_bar = px.bar(
                    imp_df.sort_values("mean_abs_shap", ascending=True),
                    x="mean_abs_shap",
                    y="label",
                    orientation="h",
                    color="mean_signed_shap",
                    color_continuous_scale=["#2563EB", "#94A3B8", "#B91C1C"],
                    title=f"Global Mean |SHAP| Importance ({exp_cls})",
                    labels={"mean_abs_shap": "Mean |SHAP|", "label": "Academic Feature", "mean_signed_shap": "Mean Signed Shift"},
                )
                fig_bar.update_layout(height=300, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_bar, use_container_width=True, key=f"{widget_prefix}_bar")

        with g_right:
            cs_map = gx.get("class_specific_importance") or {}
            if cs_map:
                cs_rows = [
                    {"Feature": f_lbl, "Class": cls_lbl, "Mean |SHAP|": val}
                    for cls_lbl, fmap in cs_map.items()
                    for f_lbl, val in fmap.items()
                ]
                fig_cs = px.bar(
                    pd.DataFrame(cs_rows),
                    x="Feature",
                    y="Mean |SHAP|",
                    color="Class",
                    barmode="group",
                    color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                    title="Class-Specific Feature Importance (Good vs Average vs At Risk)",
                )
                fig_cs.update_layout(height=300, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_cs, use_container_width=True, key=f"{widget_prefix}_clsimp")

        b_col, h_col = st.columns(2, gap="medium")
        with b_col:
            bw_pts = gx.get("beeswarm_points") or []
            if bw_pts:
                bw_df = pd.DataFrame(bw_pts)
                feat_order = imp_df.sort_values("mean_abs_shap", ascending=True)["label"].tolist() if not imp_df.empty else sorted(bw_df["label"].unique().tolist())
                y_map = {lbl: idx_y for idx_y, lbl in enumerate(feat_order)}
                rng_j = [(hash(f"{r['label']}_{i}") % 100 - 50) * 0.004 for i, r in enumerate(bw_pts)]
                y_coords = [y_map.get(r["label"], 0) + rng_j[i] for i, r in enumerate(bw_pts)]
                fig_bw = go.Figure(
                    go.Scatter(
                        x=[r["shap_value"] for r in bw_pts],
                        y=y_coords,
                        mode="markers",
                        marker=dict(
                            size=7,
                            opacity=0.82,
                            color=[float(r.get("norm_value", 0.5)) for r in bw_pts],
                            colorscale=[[0.0, "#2563EB"], [0.5, "#94A3B8"], [1.0, "#B91C1C"]],
                            colorbar=dict(title="Feature Level", tickvals=[0.0, 1.0], ticktext=["Low", "High"]),
                        ),
                        text=[f"{r['label']}: {r['feature_value']} (SHAP={r['shap_value']:+.4f})" for r in bw_pts],
                        hoverinfo="text",
                    )
                )
                fig_bw.add_vline(x=0.0, line_dash="dash", line_color="#64748B")
                fig_bw.update_layout(
                    title=f"SHAP Summary / Beeswarm Plot ({exp_cls})",
                    xaxis_title=f"SHAP contribution ({gx['output_space']})",
                    yaxis=dict(tickvals=list(range(len(feat_order))), ticktext=feat_order),
                    height=320,
                    margin=dict(t=36, b=16, l=16, r=16),
                )
                st.plotly_chart(fig_bw, use_container_width=True, key=f"{widget_prefix}_beeswarm")

        with h_col:
            hm_rows = gx.get("heatmap_rows") or []
            if hm_rows:
                hm_df = pd.DataFrame(hm_rows).set_index("sample_slot")
                fig_hm = px.imshow(
                    hm_df.T,
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    color_continuous_midpoint=0.0,
                    title=f"Anonymized Sample SHAP Contribution Heatmap ({exp_cls})",
                    labels={"x": "Anonymized Sample Slot", "y": "Feature", "color": "SHAP"},
                )
                fig_hm.update_layout(height=320, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_hm, use_container_width=True, key=f"{widget_prefix}_heat")

        d_col, i_col = st.columns(2, gap="medium")
        with d_col:
            dep_map = gx.get("dependence_data") or {}
            if dep_map:
                dep_feat = st.selectbox("Feature Dependence Plot", list(dep_map.keys()), key=f"{widget_prefix}_dep_sel")
                d_entry = dep_map[dep_feat]
                fig_dep = px.scatter(
                    x=d_entry["values"],
                    y=d_entry["shap_values"],
                    title=f"SHAP Dependence: {dep_feat} ({exp_cls})",
                    labels={"x": dep_feat, "y": f"SHAP Value ({exp_cls})"},
                    color=d_entry["shap_values"],
                    color_continuous_scale="RdBu_r",
                    color_continuous_midpoint=0.0,
                )
                fig_dep.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
                fig_dep.update_layout(height=280, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_dep, use_container_width=True, key=f"{widget_prefix}_dep")

        with i_col:
            imat = gx.get("interaction_matrix")
            if imat is not None:
                feats_lbl = gx.get("interaction_features") or []
                fig_iv = px.imshow(
                    imat,
                    x=feats_lbl,
                    y=feats_lbl,
                    text_auto=".3f",
                    color_continuous_scale="Blues",
                    title="TreeExplainer Feature Interaction Strengths",
                )
                fig_iv.update_layout(height=320, margin=dict(t=36, b=16, l=16, r=16))
                st.plotly_chart(fig_iv, use_container_width=True, key=f"{widget_prefix}_inter_hm")
            else:
                st.info(gx.get("interaction_note") or "Enable Tree Interactions above (supported for Decision Tree, Random Forest, XGBoost).")

        v_rows = gx.get("version_comparison_rows") or []
        if v_rows:
            fig_vc = px.bar(
                pd.DataFrame(v_rows),
                x="feature",
                y="mean_abs_shap",
                color="model_label",
                barmode="group",
                title=f"Cross-Version Global Feature Importance Comparison ({exp_cls})",
            )
            fig_vc.update_layout(height=290, margin=dict(t=36, b=16, l=16, r=16))
            st.plotly_chart(fig_vc, use_container_width=True, key=f"{widget_prefix}_vcomp")

        for lim in gx.get("limitations") or []:
            st.caption(f"• {lim}")

        if not imp_df.empty:
            gx_dl = ml_explainer.generate_xai_report_downloads(
                auth_ctx,
                "Global Model Explainability Report",
                imp_df,
                {
                    "session": selected_ev.get("academic_session", "Historical Scope"),
                    "subject": selected_ev.get("subject_name", "All Subjects"),
                    "model_version": f"{gx['algorithm']} ({gx['model_version']})",
                    "explainer_method": gx["explainer_method"],
                },
            )
            xd1, xd2, xd3 = st.columns(3)
            xd1.download_button("Global XAI CSV", gx_dl["csv"], "global_xai_report.csv", "text/csv", key=f"{widget_prefix}_csv", use_container_width=True)
            xd2.download_button("Global XAI Excel", gx_dl["xlsx"], "global_xai_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{widget_prefix}_xlsx", use_container_width=True)
            xd3.download_button("Global XAI PDF", gx_dl["pdf"], "global_xai_report.pdf", "application/pdf", key=f"{widget_prefix}_pdf", use_container_width=True)


def render_model_registry_workspace(
    auth_ctx,
    *,
    read_only: bool = False,
    widget_prefix: str = "fac_g5",
):
    """
    Phase G5 Authoritative Model Registry, Lifecycle Management, Atomic Activation,
    Same-Scope Rollback & Artifact Governance Workspace.
    - Faculty (`read_only=False`): full lifecycle controls restricted to authorized scope.
    - Principal / HOD (`read_only=True`): strictly read-only governance oversight.
    """
    ui_ver_key = f"{widget_prefix}_ui_ver"
    ui_ver = int(st.session_state.get(ui_ver_key, 0))
    verify_flag = st.checkbox(
        "Run live SHA-256 & artifact deserialization checks across stored bundles",
        value=True,
        key=f"{widget_prefix}_verify_sha",
    )
    inv = ml_registry.get_registry_inventory(auth_ctx, verify_artifacts=verify_flag)
    counts = inv["counts"]
    items = inv["items"]
    inv_df = inv["inventory_df"]
    active_models = inv["active_models"]
    hist_df = ml_registry.list_activation_history_df(auth_ctx)

    rt1, rt2, rt3, rt4, rt5, rt6 = st.tabs([
        "1. Registry Overview",
        "2. Active Models",
        "3. Registered Models",
        "4. Version Comparison",
        "5. Activation & Rollback History",
        "6. Model Integrity & Governance",
    ])

    with rt1:
        r1 = st.columns(4)
        r1[0].markdown(_kpi_card_html("Total Models", counts["total"], "Registered in scope", "#1B2340"), unsafe_allow_html=True)
        r1[1].markdown(_kpi_card_html("Eligible Models", counts["eligible"], "Ready for activation", "#0D9488"), unsafe_allow_html=True)
        r1[2].markdown(_kpi_card_html("Active Models", counts["active"], "Live scoped models", "#2563EB"), unsafe_allow_html=True)
        r1[3].markdown(_kpi_card_html("Inactive / Candidate", counts["inactive"] + counts["candidate"], "Awaiting activation", "#475569"), unsafe_allow_html=True)

        r2 = st.columns(4)
        r2[0].markdown(_kpi_card_html("Blocked Models", counts["blocked"], "Synthetic / unreliable / policy", "#B91C1C"), unsafe_allow_html=True)
        r2[1].markdown(_kpi_card_html("Archived Models", counts["archived"], "Reversibly retired", "#64748B"), unsafe_allow_html=True)
        r2[2].markdown(_kpi_card_html("Latest Training", str(inv["latest_training_date"])[:16], "Most recent run", "#1B2340"), unsafe_allow_html=True)
        r2[3].markdown(_kpi_card_html("Active Version", str(inv["current_active_version"]), "Scope-isolated ML model", "#0D9488" if active_models else "#64748B"), unsafe_allow_html=True)

        if not inv["department_summary_df"].empty:
            with st.container(border=True):
                render_html('<div class="card-heading">Department-Wise Model Governance Summary</div>')
                st.dataframe(inv["department_summary_df"], use_container_width=True, hide_index=True)

    with rt2:
        with st.container(border=True):
            render_html('<div class="card-heading">Active Production ML Models (Scope-Isolated)</div>')
            if not active_models:
                st.info(
                    "**No Active ML Model:** No trained ML model is currently activated for production use in this scope. "
                    "Institutional Policy Baseline rules remain separate and are never presented as a trained ML model."
                )
            else:
                for am in active_models:
                    with st.container(border=True):
                        st.markdown(f"### `{am['model_name']}` (`{am['model_version']}`) — Deployed Scope `{am['deployment_scope_key']}`")
                        c_a, c_b, c_c = st.columns(3)
                        c_a.markdown(
                            f"**Model ID / Run ID:** `#{am['model_id']}` / `#{am.get('training_id')}`  \n"
                            f"**Dataset:** `{am['dataset_name']}` (v{am['dataset_version']})  \n"
                            f"**Owner:** `{am['owner_name']}`  \n"
                            f"**Department / Subject:** `{am['department']}` / `{am['subject']}`"
                        )
                        c_b.markdown(
                            f"**Historical Training Session:** `{am['academic_session']}`  \n"
                            f"**Deployed Academic Session:** `{am['deployed_session']}`  \n"
                            f"**Validation Strategy:** `{am['validation_strategy']}`  \n"
                            f"**Val Macro-F1:** `{am['val_macro_f1']}` | **Test Macro-F1:** `{am['test_macro_f1']}`  \n"
                            f"**At-Risk Recall (Test):** `{am['test_at_risk_recall']}`"
                        )
                        c_c.markdown(
                            f"**Calibration:** `{am['calibration_status']}`  \n"
                            f"**Activated At:** `{am['activated_at']}`  \n"
                            f"**Activated By:** `{am['activated_by']}`  \n"
                            f"**Acceptance Status:** `{'PASSED' if am['acceptance_passed'] else 'BLOCKED'}`"
                        )
                        st.caption(f"Feature Schema ({am['feature_schema_version']}): {', '.join(am['feature_schema'])} | Target: {am['target_definition']}")
                        if not read_only:
                            with st.expander(f"Deactivate Active Model #{am['model_id']} ({am['model_version']})", expanded=False):
                                deact_reason = st.text_input("Deactivation Reason (Required)", key=f"{widget_prefix}_deact_rsn_{am['model_id']}")
                                deact_chk = st.checkbox(
                                    f"Confirm deactivation of active model #{am['model_id']} for scope `{am['scope_key']}`",
                                    key=f"{widget_prefix}_deact_chk_{am['model_id']}",
                                )
                                if st.button("Confirm Deactivation", key=f"{widget_prefix}_btn_deact_{am['model_id']}"):
                                    try:
                                        ml_registry.deactivate_model(auth_ctx, am["model_id"], deact_reason, confirm=deact_chk)
                                        st.session_state[ui_ver_key] = ui_ver + 1
                                        st.success(f"Model #{am['model_id']} deactivated cleanly.")
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(str(exc))

    with rt3:
        with st.container(border=True):
            render_html('<div class="card-heading">Searchable &amp; Filterable Registered Model Inventory</div>')
            if inv_df.empty:
                st.info("No ML candidate models registered yet. Train a historical dataset in Tab 3 (`3. Model Training`) first.")
            else:
                f1, f2, f3, f4 = st.columns(4)
                f_algo = f1.selectbox("Algorithm", ["All"] + sorted(inv_df["model_name"].unique().tolist()), key=f"{widget_prefix}_f_algo")
                f_dept = f2.selectbox("Department", ["All"] + sorted(inv_df["department"].unique().tolist()), key=f"{widget_prefix}_f_dept")
                f_subj = f3.selectbox("Subject", ["All"] + sorted(inv_df["subject"].unique().tolist()), key=f"{widget_prefix}_f_subj")
                f_sess = f4.selectbox("Session", ["All"] + sorted(inv_df["academic_session"].astype(str).unique().tolist()), key=f"{widget_prefix}_f_sess")

                f5, f6, f7, f8 = st.columns(4)
                f_src = f5.selectbox("Dataset Source", ["All"] + sorted(inv_df["dataset_source_type"].unique().tolist()), key=f"{widget_prefix}_f_src")
                f_stat = f6.selectbox("Lifecycle Status", ["All"] + sorted(inv_df["normalized_status"].unique().tolist()), key=f"{widget_prefix}_f_stat")
                f_acc = f7.selectbox("Acceptance Status", ["All", "PASSED", "BLOCKED"], key=f"{widget_prefix}_f_acc")
                f_search = f8.text_input("Search Version / Date", placeholder="v2026... or YYYY-MM-DD", key=f"{widget_prefix}_f_q")

                flt = inv_df.copy()
                if f_algo != "All":
                    flt = flt[flt["model_name"] == f_algo]
                if f_dept != "All":
                    flt = flt[flt["department"] == f_dept]
                if f_subj != "All":
                    flt = flt[flt["subject"] == f_subj]
                if f_sess != "All":
                    flt = flt[flt["academic_session"].astype(str) == f_sess]
                if f_src != "All":
                    flt = flt[flt["dataset_source_type"] == f_src]
                if f_stat != "All":
                    flt = flt[flt["normalized_status"] == f_stat]
                if f_acc != "All":
                    flt = flt[flt["acceptance_passed"] == (f_acc == "PASSED")]
                if f_search.strip():
                    q_l = f_search.strip().lower()
                    flt = flt[
                        flt["model_version"].astype(str).str.lower().str.contains(q_l, na=False)
                        | flt["created_at"].astype(str).str.lower().str.contains(q_l, na=False)
                    ]

                show_cols = [
                    "model_id", "model_name", "model_version", "normalized_status", "is_active",
                    "dataset_name", "dataset_version", "dataset_source_type", "provenance_confirmed",
                    "department", "subject", "academic_session", "val_macro_f1", "test_macro_f1",
                    "test_at_risk_recall", "acceptance_passed", "evidence_tier", "created_at",
                ]
                st.dataframe(flt[[c for c in show_cols if c in flt.columns]].fillna("N/A"), use_container_width=True, hide_index=True)

                if not flt.empty:
                    flt_ids = flt["model_id"].tolist()
                    prev_pick = st.session_state.get(f"{widget_prefix}_saved_mid")
                    pick_idx = flt_ids.index(prev_pick) if prev_pick in flt_ids else 0
                    pick_mid = st.selectbox(
                        "Inspect Model Lifecycle & Blocking Details",
                        options=flt_ids,
                        index=pick_idx,
                        format_func=lambda mid: (
                            f"Model #{mid} | {flt.loc[flt['model_id'] == mid, 'model_name'].iloc[0]} "
                            f"({flt.loc[flt['model_id'] == mid, 'model_version'].iloc[0]}) — "
                            f"[{flt.loc[flt['model_id'] == mid, 'normalized_status'].iloc[0]}]"
                        ),
                        key=f"{widget_prefix}_pick_mid_{ui_ver}",
                    )
                    st.session_state[f"{widget_prefix}_saved_mid"] = int(pick_mid)
                    sel_it = next(x for x in items if x["model_id"] == int(pick_mid))
                    if sel_it["blocking_reasons"]:
                        st.error("**Production Activation Blocked:** " + " | ".join(sel_it["blocking_reasons"]))
                    else:
                        st.success("All production eligibility, 3-class evaluation support, provenance, schema/policy, and SHA-256 artifact checks PASSED.")
                        ev_tier = str(sel_it.get("evidence_tier") or "")
                        if ev_tier.startswith("Limited"):
                            st.warning(f"**Institutional Evidence Sufficiency:** `{ev_tier}` — Technically eligible for pilot/monitored advising only; gather larger longitudinal cohorts (`>=120` rows, `>=30` test samples) before institutional reliance.")
                        elif ev_tier:
                            st.info(f"**Institutional Evidence Sufficiency:** `{ev_tier}`")

                    if not read_only:
                        a_col, b_col = st.columns(2, gap="medium")
                        with a_col:
                            if sel_it["eligible"] and not sel_it["is_active"] and not sel_it["is_archived"]:
                                with st.container(border=True):
                                    render_html('<div class="card-heading">Manual Model Activation Preview &amp; Confirmation</div>')
                                    cur_same_scope = [x for x in active_models if x["scope_key"] == sel_it["scope_key"]]
                                    cur_lbl = (
                                        f"#{cur_same_scope[0]['model_id']} {cur_same_scope[0]['model_name']} ({cur_same_scope[0]['model_version']})"
                                        if cur_same_scope
                                        else "None currently active for this scope"
                                    )
                                    st.markdown(
                                        f"- **Current Active (Exact Scope):** `{cur_lbl}`  \n"
                                        f"- **Proposed Model:** `#{sel_it['model_id']} {sel_it['model_name']}` (`{sel_it['model_version']}`)  \n"
                                        f"- **Dataset & Scope:** `{sel_it['dataset_name']} v{sel_it['dataset_version']}` | `{sel_it['scope_key']}`  \n"
                                        f"- **Metrics:** Val Macro-F1=`{sel_it['val_macro_f1']}` | Indep Test Macro-F1=`{sel_it['test_macro_f1']}` | At-Risk Recall=`{sel_it['test_at_risk_recall']}`  \n"
                                        f"- **Calibration & Integrity:** `{sel_it['calibration_status']}` | SHA-256 Match=`{sel_it['sha256_match']}`  \n"
                                        f"- **Consequence:** Atomically activates this model strictly for `{sel_it['scope_key']}` and deactivates only any previous model in that exact scope."
                                    )
                                    sess_df = repo.list_academic_sessions_df(auth_ctx)
                                    deploy_sess_id = sel_it.get("deployed_session_id") or sel_it.get("session_id")
                                    if not sess_df.empty:
                                        s_opts = {
                                            f"{sr['session_name']}{' (Current)' if sr['is_current'] else ''}": int(sr["session_id"])
                                            for _, sr in sess_df.iterrows()
                                        }
                                        s_labels = list(s_opts.keys())
                                        s_ids = list(s_opts.values())
                                        def_s_idx = s_ids.index(deploy_sess_id) if deploy_sess_id in s_ids else 0
                                        picked_dsess_lbl = st.selectbox(
                                            "Target Prediction Academic Session (Training Session Remains Immutable)",
                                            s_labels,
                                            index=def_s_idx,
                                            key=f"{widget_prefix}_deploy_sess_{pick_mid}",
                                        )
                                        deploy_sess_id = s_opts[picked_dsess_lbl]

                                    act_reason = st.text_input("Activation Reason (Required)", key=f"{widget_prefix}_act_rsn_{pick_mid}")
                                    act_conf = st.checkbox(
                                        f"I confirm activating Model #{pick_mid} ({sel_it['model_version']}) for production predictions in this exact scope.",
                                        key=f"{widget_prefix}_act_chk_{pick_mid}",
                                    )
                                    if st.button("Activate Eligible Model", type="primary", key=f"{widget_prefix}_btn_act_{pick_mid}"):
                                        try:
                                            ml_registry.activate_model(
                                                auth_ctx, int(pick_mid), act_reason, confirm=act_conf, target_session_id=deploy_sess_id
                                            )
                                            st.session_state[ui_ver_key] = ui_ver + 1
                                            st.success(f"Activated Model #{pick_mid} atomically for scope `{sel_it['scope_key']}`.")
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))
                        with b_col:
                            with st.container(border=True):
                                render_html('<div class="card-heading">Archive / Restore Lifecycle Action</div>')
                                if sel_it["is_active"]:
                                    st.info("Active models cannot be archived directly. Deactivate the model in Sub-tab `2. Active Models` first.")
                                elif sel_it["is_archived"]:
                                    rest_rsn = st.text_input("Restore Reason (Required)", key=f"{widget_prefix}_rest_rsn_{pick_mid}")
                                    rest_chk = st.checkbox("Confirm restoring archived model (remains inactive / does not auto-activate)", key=f"{widget_prefix}_rest_chk_{pick_mid}")
                                    if st.button("Restore Archived Model", key=f"{widget_prefix}_btn_rest_{pick_mid}"):
                                        try:
                                            ml_registry.restore_archived_model(auth_ctx, int(pick_mid), rest_rsn, confirm=rest_chk)
                                            st.session_state[ui_ver_key] = ui_ver + 1
                                            st.success(f"Restored Model #{pick_mid} as inactive (not activated).")
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))
                                else:
                                    arch_rsn = st.text_input("Archive Reason (Required)", key=f"{widget_prefix}_arch_rsn_{pick_mid}")
                                    arch_chk = st.checkbox("Confirm retiring this inactive/blocked model to Archived status", key=f"{widget_prefix}_arch_chk_{pick_mid}")
                                    if st.button("Archive Model", key=f"{widget_prefix}_btn_arch_{pick_mid}"):
                                        try:
                                            ml_registry.archive_model(auth_ctx, int(pick_mid), arch_rsn, confirm=arch_chk)
                                            st.session_state[ui_ver_key] = ui_ver + 1
                                            st.success(f"Archived Model #{pick_mid} cleanly.")
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))

    with rt4:
        with st.container(border=True):
            render_html('<div class="card-heading">Model Version Comparison Across Training Runs</div>')
            if not items:
                st.info("No registered models available for comparison yet.")
            else:
                default_ids = [it["model_id"] for it in items[: min(3, len(items))]]
                chosen_ids = st.multiselect(
                    "Select Model Versions to Compare",
                    options=[it["model_id"] for it in items],
                    default=default_ids,
                    format_func=lambda mid: (
                        f"#{mid} — {next(x['model_name'] for x in items if x['model_id'] == mid)} "
                        f"({next(x['model_version'] for x in items if x['model_id'] == mid)})"
                    ),
                    key=f"{widget_prefix}_ver_cmp_ids",
                )
                if chosen_ids:
                    vc = ml_registry.compare_model_versions(auth_ctx, chosen_ids)
                    if not vc["directly_comparable"]:
                        st.warning(vc["comparability_note"])
                    else:
                        st.success(vc["comparability_note"])
                    st.dataframe(vc["rows_df"], use_container_width=True, hide_index=True)

    with rt5:
        with st.container(border=True):
            render_html('<div class="card-heading">Activation, Rollback &amp; Lifecycle Audit History</div>')
            if hist_df.empty:
                st.info("No activation, rollback, deactivation, or archive events recorded yet.")
            else:
                st.dataframe(hist_df, use_container_width=True, hide_index=True)

            if not read_only:
                rb_cands = [it for it in items if it.get("rollback_eligible")]
                st.markdown("#### Rollback to Previously Activated Same-Scope Model")
                if not rb_cands:
                    st.info("No previously activated, still-eligible inactive model versions available for rollback.")
                else:
                    rb_mid = st.selectbox(
                        "Select Eligible Previous Version to Restore",
                        options=[it["model_id"] for it in rb_cands],
                        format_func=lambda mid: (
                            f"Model #{mid} | {next(x['model_name'] for x in rb_cands if x['model_id'] == mid)} "
                            f"({next(x['model_version'] for x in rb_cands if x['model_id'] == mid)}) | "
                            f"Prev Activated: {next(x['activated_at'] for x in rb_cands if x['model_id'] == mid)} | "
                            f"Val F1={next(x['val_macro_f1'] for x in rb_cands if x['model_id'] == mid)}"
                        ),
                        key=f"{widget_prefix}_rb_pick",
                    )
                    rb_rsn = st.text_input("Rollback Reason (Required)", key=f"{widget_prefix}_rb_rsn")
                    rb_chk = st.checkbox("Confirm rolling back active model in this exact scope to the selected verified version", key=f"{widget_prefix}_rb_chk")
                    if st.button("Execute Verified Rollback", type="primary", key=f"{widget_prefix}_btn_rb"):
                        try:
                            ml_registry.rollback_model(auth_ctx, int(rb_mid), rb_rsn, confirm=rb_chk)
                            st.session_state[ui_ver_key] = ui_ver + 1
                            st.success(f"Rolled back scope cleanly to Model #{rb_mid}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

    with rt6:
        with st.container(border=True):
            render_html('<div class="card-heading">Model Artifact Integrity &amp; Provenance Governance</div>')
            if not items:
                st.info("No model artifacts registered yet.")
            else:
                sec_rows = [
                    {
                        "Model ID": it["model_id"],
                        "Version": it["model_version"],
                        "Scope Key": it["scope_key"],
                        "Status": it["normalized_status"],
                        "SHA-256 Valid": it["sha256_match"],
                        "Artifact Valid": it["artifact_valid"],
                        "Checksum (Prefix)": (it["artifact_sha256"] or "N/A")[:16],
                        "Size (Bytes)": it["artifact_size_bytes"] or "N/A",
                        "Schema Ver": it["feature_schema_version"],
                        "Policy Ver": it["target_policy_version"] or "Legacy",
                        "Provenance Confirmed": it["provenance_confirmed"],
                        "Diagnostics": it["artifact_reason"] if not it["artifact_valid"] else ("; ".join(it["blocking_reasons"]) or "All 15 gates passed"),
                    }
                    for it in items
                ]
                st.dataframe(pd.DataFrame(sec_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Security Guarantee: All production model loads enforce strict trusted directory containment, SHA-256 checksum matching, "
                "dataset provenance checks, and policy version verification. Public downloads never expose raw `.joblib` artifacts or student records."
            )


def render_faculty_model_training_view(
    user: dict,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
):
    """Faculty-exclusive Model Training portal (Phase G2 Tabs 1-2, Phase G3 Tabs 3-4, Phase G4 Tab 4 Upgrade + Tab 5)."""
    st.markdown('<div class="page-title">ML Model Training &amp; Dataset Lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">SISTec-R Faculty ML Workspace &bull; Validated historical datasets, scientific splitting, 10-algorithm training, and unbiased evaluation.</div>',
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "1. Training Dataset",
        "2. Data Analysis & Validation",
        "3. Model Training",
        "4. Algorithm Comparison",
        "5. Model Evaluation",
        "6. Model Registry & Management",
    ])

    with t1:
        _render_dataset_upload_and_registry_tab(user, auth_ctx, college_id, thresholds)

    with t2:
        ds_df = ml_pipeline.list_ml_training_datasets_df(auth_ctx, include_inactive=False)
        if not ds_df.empty:
            selected_did = st.selectbox(
                "Inspect Stored Historical Dataset",
                options=ds_df["dataset_id"].tolist(),
                format_func=lambda did: (
                    f"#{did} - {ds_df.loc[ds_df['dataset_id'] == did, 'dataset_name'].iloc[0]} "
                    f"(v{ds_df.loc[ds_df['dataset_id'] == did, 'dataset_version'].iloc[0]}, "
                    f"{ds_df.loc[ds_df['dataset_id'] == did, 'valid_row_count'].iloc[0]} rows)"
                ),
                key="ml_g2_eda_pick",
            )
            try:
                details = ml_pipeline.get_ml_training_dataset_details(auth_ctx, int(selected_did))
                _render_eda_dashboard(details)
            except Exception as exc:
                st.error(f"Could not load dataset analysis: {exc}")
        elif "ml_g2_last_preview_val" in st.session_state:
            st.info("Showing live validation & EDA preview from your current unstored upload in Tab 1:")
            _render_eda_dashboard(st.session_state["ml_g2_last_preview_val"])
        else:
            st.info("No saved historical dataset yet. Upload a CSV/XLSX cohort or load the Synthetic Demo in Tab 1 (`1. Training Dataset`) to inspect data quality and EDA charts.")

    with t3:
        _render_model_training_tab(user, auth_ctx, college_id, thresholds)

    with t4:
        _render_algorithm_comparison_tab(auth_ctx)

    with t5:
        render_model_evaluation_workspace(auth_ctx, read_only_role="faculty", widget_prefix="fac_g4")

    with t6:
        render_model_registry_workspace(auth_ctx, read_only=False, widget_prefix="fac_g5")


def render_principal_thresholds_governance_tab(
    user: dict,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    ml_engine,
):
    """
    Principal Governance Tab: Academic threshold policy configuration + strictly READ-ONLY ML oversight.
    Direct dataset uploads, model training execution, and class marks/actuals entry belong exclusively to Faculty.
    """
    with st.container(border=True):
        render_html('<div class="card-heading">Institutional Academic Labelling Threshold Policy (SISTec-R)</div>')
        render_html(
            '<div class="card-subtext">Configure institutional Good / Average / At Risk score &amp; attendance cutoffs. '
            'Thresholds take effect across validation consistency checks, faculty risk triggers, and predictive alerts.</div>'
        )
        t1, t2 = st.columns(2)
        with t1:
            n_good_score = st.number_input("Good Score Minimum (%)", 50.0, 95.0, float(thresholds.get("good_score", 75.0)), 1.0, key="p_th_gs")
            n_good_att = st.number_input("Good Attendance Minimum (%)", 50.0, 95.0, float(thresholds.get("good_att", 75.0)), 1.0, key="p_th_ga")
        with t2:
            n_risk_score = st.number_input("At Risk Score Cutoff (< %)", 20.0, 75.0, float(thresholds.get("risk_score", 50.0)), 1.0, key="p_th_rs")
            n_risk_att = st.number_input("At Risk Attendance Cutoff (< %)", 20.0, 80.0, float(thresholds.get("risk_att", 60.0)), 1.0, key="p_th_ra")

        if st.button("Save Institutional Threshold Policy", type="primary", key="p_btn_save_th"):
            if n_risk_score >= n_good_score or n_risk_att >= n_good_att:
                st.error("At Risk cutoffs must remain strictly lower than Good minimums.")
            else:
                try:
                    repo.update_college_thresholds(auth_ctx, n_risk_att, n_risk_score, n_good_att, n_good_score)
                    st.success("Institutional labelling thresholds saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with st.container(border=True):
        render_html('<div class="card-heading">ML Role Governance &amp; Read-Only Institutional Oversight</div>')
        st.info(
            "Per SISTec-R Role Separation Policy, **Historical Training Dataset Ingestion**, **10-Algorithm Model Training**, "
            "and **Actual Exam Outcome Recording** are restricted exclusively to authorized **Faculty**. "
            "Below is a read-only summary of institutional datasets and registered models."
        )
        r_ds = ml_pipeline.list_ml_training_datasets_df(auth_ctx, include_inactive=False)
        r_mods = ml_pipeline.list_registered_models_df(auth_ctx)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Stored Historical Datasets ({len(r_ds)})**")
            if r_ds.empty:
                st.caption("No historical training datasets uploaded by faculty yet.")
            else:
                show_cols = [c for c in ["dataset_id", "dataset_name", "dataset_version", "department_name", "subject_name", "valid_row_count", "validation_status"] if c in r_ds.columns]
                st.dataframe(r_ds[show_cols], use_container_width=True, hide_index=True)
        with c2:
            st.markdown(f"**Registered ML Models ({len(r_mods)})**")
            if r_mods.empty:
                st.caption("No ML models registered yet.")
            else:
                st.dataframe(r_mods, use_container_width=True, hide_index=True)


def render_ml_and_thresholds_tab(user, auth_ctx, college_id, thresholds, database, ml_engine):
    """Backward-compatible dispatcher honoring strict Faculty vs Principal separation."""
    role = normalize_role(user.get("role", ""))
    if role == "faculty":
        render_faculty_model_training_view(user, auth_ctx, college_id, thresholds)
    elif role == "college_admin":
        render_principal_thresholds_governance_tab(user, auth_ctx, college_id, thresholds, database, ml_engine)
    else:
        st.warning("Access denied: ML workspace requires Faculty or Principal governance authorization.")
