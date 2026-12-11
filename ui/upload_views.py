from datetime import date
import pandas as pd
import streamlit as st
from backend import ml_pipeline
from backend import repositories as repo
from backend import upload_validator
from ui.shared import chip_html, render_html


def _render_sample_template_block(key_prefix: str = "dm"):
    with st.container(border=True):
        render_html('<div class="card-heading">Download Sample Templates & Column Rules</div>')
        render_html(
            '<div class="card-subtext">Current pre-exam academic uploads exclude final examination marks as prediction features. '
            'Historical labelled cohorts for supervised model training are uploaded separately by authorized Faculty under Model Training.</div>'
        )
        rules_df = pd.DataFrame([
            {"Column": "Student_ID", "Requirement": "Required", "Valid Range / Format": "Alphanumeric ID (auto-anonymised)", "Notes": "No blanks or duplicates"},
            {"Column": "Attendance", "Requirement": "Required", "Valid Range / Format": "0 – 100 (%)", "Notes": "Percentage sign optional"},
            {"Column": "Internal_1", "Requirement": "Required", "Valid Range / Format": "0 – 28", "Notes": "Mid-sem / Internal Test 1"},
            {"Column": "Internal_2", "Requirement": "Required", "Valid Range / Format": "0 – 42", "Notes": "Mid-sem / Internal Test 2"},
            {"Column": "Assignment", "Requirement": "Required", "Valid Range / Format": "0 – 10", "Notes": "Continuous assignments / quiz"},
            {"Column": "Practical", "Requirement": "Required", "Valid Range / Format": "0 – 50", "Notes": "Lab / practical / viva marks"},
            {"Column": "Previous_Performance", "Requirement": "Optional", "Valid Range / Format": "0 – 100 (%)", "Notes": "Prior semester aggregate %"},
            {"Column": "Previous_Backlogs", "Requirement": "Optional", "Valid Range / Format": "Integer 0 – 20", "Notes": "Count of active prior backlogs"},
        ])
        st.dataframe(rules_df, use_container_width=True, hide_index=True)

        st.markdown("**Sample Class Dataset Preview**")
        st.dataframe(upload_validator.generate_sample_template_df(), use_container_width=True, hide_index=True)

        t1, t2, t3, t4 = st.columns(4)
        with t1:
            st.download_button(
                "Class Template (CSV)",
                data=upload_validator.get_sample_template_bytes("csv"),
                file_name="class_upload_template.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{key_prefix}_dl_cls_csv",
            )
        with t2:
            st.download_button(
                "Class Template (Excel)",
                data=upload_validator.get_sample_template_bytes("xlsx"),
                file_name="class_upload_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"{key_prefix}_dl_cls_xlsx",
            )
        with t3:
            st.download_button(
                "Attendance Template (CSV)",
                data=upload_validator.get_attendance_template_bytes("csv"),
                file_name="attendance_import_template.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{key_prefix}_dl_att_csv",
            )
        with t4:
            st.download_button(
                "Attendance Template (Excel)",
                data=upload_validator.get_attendance_template_bytes("xlsx"),
                file_name="attendance_import_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"{key_prefix}_dl_att_xlsx",
            )

        e1, e2, _ = st.columns([1.2, 1.2, 2.4])
        with e1:
            st.download_button(
                "Enrollment Template (CSV)",
                data=upload_validator.get_student_enrollment_template_bytes("csv"),
                file_name="student_enrollment_template.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{key_prefix}_dl_enr_csv",
            )
        with e2:
            st.download_button(
                "Enrollment Template (Excel)",
                data=upload_validator.get_student_enrollment_template_bytes("xlsx"),
                file_name="student_enrollment_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"{key_prefix}_dl_enr_xlsx",
            )


def _render_upload_academic_dataset_subsection(
    user: dict,
    role: str,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    ml_engine,
    render_class_prediction_fn,
    show_inline_template_download: bool = True,
):
    if show_inline_template_download:
        with st.container(border=True):
            render_html('<div class="card-heading">Step 1: Sample Pre-Exam Template (Quick Download)</div>')
            render_html(
                '<div class="card-subtext">Required pre-exam columns: Student_ID, Attendance (0–100), Internal_1 (0–28), Internal_2 (0–42), Assignment (0–10), Practical (0–50). Optional: Previous_Performance, Previous_Backlogs.</div>'
            )
            t_col1, t_col2, _ = st.columns([1.2, 1.2, 2.6])
            with t_col1:
                st.download_button(
                    "Download Sample CSV",
                    data=upload_validator.get_sample_template_bytes("csv"),
                    file_name="class_upload_template.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="btn_dl_tmpl_csv",
                )
            with t_col2:
                st.download_button(
                    "Download Sample Excel (.xlsx)",
                    data=upload_validator.get_sample_template_bytes("xlsx"),
                    file_name="class_upload_template.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    key="btn_dl_tmpl_xlsx",
                )

    with st.container(border=True):
        render_html('<div class="card-heading">Target Class, Upload & Column Mapping</div>')
        sel_class_id = None
        sel_subject_id = None
        class_input = ""
        subj_input = ""
        subj_code = ""
        sem_input = ""
        can_upload = True

        if role == "faculty":
            assign_df = repo.list_accessible_assignments_df(auth_ctx)
            if assign_df.empty:
                can_upload = False
                st.warning(
                    "No classes or subjects have been assigned to your faculty account yet. "
                    "Sign in as your College Admin -> open 'Academic Setup' -> create Department, Course, Academic Session, Class & Subject -> "
                    "and assign a Class + Subject to you. The upload dropzone below will unlock automatically."
                )
            else:
                s1, s2, s3 = st.columns(3)
                course_list = assign_df["course_name"].unique().tolist()
                sel_crs = s1.selectbox("Assigned Course", course_list, key="fac_up_course")
                df_c = assign_df[assign_df["course_name"] == sel_crs]

                sess_list = df_c["session_name"].unique().tolist()
                sel_sess = s2.selectbox("Academic Session", sess_list, key="fac_up_sess")
                df_s = df_c[df_c["session_name"] == sel_sess]

                sem_list = df_s["semester"].unique().tolist()
                sel_sem = s3.selectbox("Semester", sem_list, key="fac_up_sem")
                df_sm = df_s[df_s["semester"] == sel_sem]

                s4, s5 = st.columns(2)
                cls_map = {f"{r['class_name']} (Sec {r['section']})": int(r["class_id"]) for _, r in df_sm.iterrows()}
                sel_cls_lbl = s4.selectbox("Class & Section", list(cls_map.keys()), key="fac_up_cls")
                sel_class_id = cls_map[sel_cls_lbl]
                df_cl = df_sm[df_sm["class_id"] == sel_class_id]

                sub_map = {f"{r['subject_name']} [{r['subject_code']}]": int(r["subject_id"]) for _, r in df_cl.iterrows()}
                sel_sub_lbl = s5.selectbox("Subject", list(sub_map.keys()), key="fac_up_subj")
                sel_subject_id = sub_map[sel_sub_lbl]

                picked_row = df_cl[df_cl["subject_id"] == sel_subject_id].iloc[0]
                class_input = str(picked_row["class_name"])
                subj_input = str(picked_row["subject_name"])
                subj_code = str(picked_row["subject_code"])
                sem_input = str(picked_row["semester"])
        else:
            col_classes = repo.list_class_groups_df(auth_ctx)
            col_subjects = repo.list_subjects_df(auth_ctx)
            use_existing = False
            if not col_classes.empty and not col_subjects.empty:
                use_existing = st.checkbox("Select from registered college Classes & Subjects", value=True, key="adm_use_reg_cls")
            if use_existing:
                a1, a2 = st.columns(2)
                cls_opts = {
                    f"{r['class_name']} — {r['course_name']} ({r['semester']}, Sec {r['section']}, {r['session_name']})": r
                    for _, r in col_classes.iterrows()
                }
                sub_opts = {
                    f"{r['subject_name']} [{r['subject_code']}] ({r['semester']})": r
                    for _, r in col_subjects.iterrows()
                }
                c_pick = a1.selectbox("Registered Class & Section", list(cls_opts.keys()), key="adm_up_cls")
                s_pick = a2.selectbox("Registered Subject", list(sub_opts.keys()), key="adm_up_sub")
                crow = cls_opts[c_pick]
                srow = sub_opts[s_pick]
                sel_class_id = int(crow["class_id"])
                sel_subject_id = int(srow["subject_id"])
                class_input = str(crow["class_name"])
                subj_input = str(srow["subject_name"])
                subj_code = str(srow["subject_code"])
                sem_input = str(crow["semester"])
            else:
                c1, c2, c3 = st.columns(3)
                class_input = c1.text_input("Class Name / Section", placeholder="e.g., CSE-AIML Sec-A", key="adm_free_cls")
                subj_input = c2.text_input("Subject Name / Code", placeholder="e.g., AL-405 Machine Learning", key="adm_free_sub")
                sem_input = c3.text_input("Semester", placeholder="e.g., 4th Sem", key="adm_free_sem")

        up_file = st.file_uploader(
            "Upload Student Pre-Exam Sheet (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
            key="class_upload_file",
            disabled=not can_upload,
            help="Select your assigned class & subject above first." if not can_upload else "Upload CSV or Excel (.xlsx/.xls) pre-exam dataset.",
        )
        replace_chk = st.checkbox(
            "Replace prior saved upload if I already uploaded this exact Class + Subject + Semester",
            value=True,
            disabled=not can_upload,
            key="chk_replace_existing",
        )
        if not can_upload:
            st.button(
                "1. Validate & Save Academic Data",
                type="primary",
                key="btn_save_valid_cls_disabled",
                disabled=True,
            )

        if up_file is not None and can_upload:
            try:
                file_sig = f"{up_file.name}:{up_file.size}:{sel_class_id}:{sel_subject_id}"
                if st.session_state.get("upload_file_sig") != file_sig:
                    st.session_state["upload_file_sig"] = file_sig
                    st.session_state.pop("upload_edited_df", None)

                edited_override = st.session_state.get("upload_edited_df")
                if edited_override is not None:
                    working_df = edited_override.copy()
                    auto_map = upload_validator.detect_column_mapping(working_df.columns.tolist())
                    using_inline_edits = True
                else:
                    working_df = ml_engine.load_raw_dataframe(up_file)
                    auto_map = upload_validator.detect_column_mapping(working_df.columns.tolist())
                    using_inline_edits = False

                # Critical ML Rule Check: inform if current final exam column appears in unlabelled class upload
                final_exam_cols = [
                    str(c) for c in working_df.columns
                    if any(tok in str(c).lower() for tok in ("final_exam", "final exam", "final_marks", "end_sem", "semester_result"))
                ]
                if final_exam_cols:
                    st.warning(
                        f"ML Policy Notice: Column(s) {final_exam_cols} resemble final exam marks and are excluded from pre-exam prediction inputs. "
                        "Supervised model training uses approved historical labelled data separately under ML & Thresholds."
                    )

                with st.expander("File Preview (First 10 Rows)", expanded=True):
                    st.caption(f"Detected {len(working_df)} rows x {len(working_df.columns)} columns: {', '.join(map(str, working_df.columns))}")
                    st.dataframe(working_df.head(10), use_container_width=True, hide_index=True)

                with st.expander("Column Auto-Detection & Manual Mapping", expanded=False):
                    cols_opts = ["-- None --"] + [str(c) for c in working_df.columns.tolist()]

                    def idx_of(val):
                        return cols_opts.index(str(val)) if val in cols_opts else 0

                    mc1, mc2, mc3 = st.columns(3)
                    with mc1:
                        m_sid = st.selectbox("Student ID / Enrollment *", cols_opts, index=idx_of(auto_map["student_id"]), key="map_sid")
                        m_att = st.selectbox("Attendance (%) *", cols_opts, index=idx_of(auto_map["attendance"]), key="map_att")
                        m_prev = st.selectbox("Previous Performance (%) [opt]", cols_opts, index=idx_of(auto_map["previous_performance"]), key="map_prev")
                        m_scls = st.selectbox("Sheet Class Check [opt]", cols_opts, index=idx_of(auto_map["sheet_class"]), key="map_scls")
                    with mc2:
                        m_i1 = st.selectbox("Internal Test 1 (28) *", cols_opts, index=idx_of(auto_map["internal_1"]), key="map_i1")
                        m_i2 = st.selectbox("Internal Test 2 (42) *", cols_opts, index=idx_of(auto_map["internal_2"]), key="map_i2")
                        m_bk = st.selectbox("Previous Backlogs [opt]", cols_opts, index=idx_of(auto_map["previous_backlogs"]), key="map_bk")
                        m_ssub = st.selectbox("Sheet Subject Check [opt]", cols_opts, index=idx_of(auto_map["sheet_subject"]), key="map_ssub")
                    with mc3:
                        m_asn = st.selectbox("Assignment (10) *", cols_opts, index=idx_of(auto_map["assignment"]), key="map_asn")
                        m_prac = st.selectbox("Practical / Viva (50) *", cols_opts, index=idx_of(auto_map["practical"]), key="map_prac")
                        m_scol = st.selectbox("Sheet College Check [opt]", cols_opts, index=idx_of(auto_map["sheet_college"]), key="map_scol")

                    col_map = {
                        "student_id": None if m_sid == "-- None --" else m_sid,
                        "attendance": None if m_att == "-- None --" else m_att,
                        "internal_1": None if m_i1 == "-- None --" else m_i1,
                        "internal_2": None if m_i2 == "-- None --" else m_i2,
                        "assignment": None if m_asn == "-- None --" else m_asn,
                        "practical": None if m_prac == "-- None --" else m_prac,
                        "previous_performance": None if m_prev == "-- None --" else m_prev,
                        "previous_backlogs": None if m_bk == "-- None --" else m_bk,
                        "exam_marks": None,
                        "sheet_class": None if m_scls == "-- None --" else m_scls,
                        "sheet_subject": None if m_ssub == "-- None --" else m_ssub,
                        "sheet_college": None if m_scol == "-- None --" else m_scol,
                    }

                val_res = upload_validator.validate_and_prepare_records(
                    raw_df=working_df,
                    col_map=col_map,
                    classify_fn=ml_engine.classify_student_record,
                    auth_ctx=auth_ctx,
                    expected_college_id=college_id,
                    expected_class_id=sel_class_id,
                    expected_subject_id=sel_subject_id,
                    expected_class_name=class_input,
                    expected_subject_name=subj_input,
                    expected_subject_code=subj_code,
                )

                stats = val_res["stats"]
                v1, v2, v3, v4 = st.columns(4)
                with v1:
                    render_html(f'<div class="kpi-card"><div class="kpi-title">Total rows</div><div class="kpi-number">{stats["total_rows"]}</div></div>')
                with v2:
                    render_html(f'<div class="kpi-card"><div class="kpi-title">Valid rows</div><div class="kpi-number" style="color:#065F46;">{stats["valid_rows"]}</div></div>')
                with v3:
                    render_html(f'<div class="kpi-card"><div class="kpi-title">Invalid / Failed</div><div class="kpi-number" style="color:#B91C1C;">{stats["failed_rows"]}</div></div>')
                with v4:
                    render_html(f'<div class="kpi-card"><div class="kpi-title">Duplicates</div><div class="kpi-number">{stats["duplicate_rows"]}</div></div>')

                if val_res["authorization_errors"]:
                    for aerr in val_res["authorization_errors"]:
                        st.error(f"Authorization Error: {aerr}")

                if val_res["missing_required_columns"]:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(val_res["missing_required_columns"])
                        + ". Adjust mapping above or use the downloadable sample template."
                    )

                errors_df = val_res["errors_df"]
                allow_save_valid = val_res["is_valid"]

                if not errors_df.empty:
                    st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
                    st.error(
                        f"Validation found {len(errors_df)} issue(s) across {stats['failed_rows']} row(s). Review row-wise messages below."
                    )
                    st.dataframe(errors_df, use_container_width=True, hide_index=True)

                    dl_err_col, reset_col = st.columns([1.4, 1.4])
                    with dl_err_col:
                        st.download_button(
                            "Download Failed Rows Report (CSV)",
                            data=errors_df.to_csv(index=False).encode("utf-8"),
                            file_name="upload_validation_errors.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="btn_dl_val_errs",
                        )
                    if using_inline_edits:
                        with reset_col:
                            if st.button("Revert Inline Edits to Uploaded File", key="btn_revert_edits", use_container_width=True):
                                st.session_state.pop("upload_edited_df", None)
                                st.rerun()

                    with st.expander("Fix failed values inline & re-validate", expanded=True):
                        st.caption("Edit invalid or missing values below and click 'Re-validate Edited Rows'.")
                        edited_df = st.data_editor(
                            val_res["editable_raw_df"],
                            use_container_width=True,
                            num_rows="dynamic",
                            key=f"editor_{file_sig}",
                        )
                        if st.button("Re-validate Edited Rows", key="btn_revalidate_edits", type="secondary"):
                            st.session_state["upload_edited_df"] = edited_df
                            st.rerun()

                    if not val_res["valid_df"].empty and not val_res["authorization_errors"] and not val_res["missing_required_columns"]:
                        allow_save_valid = st.checkbox(
                            f"Proceed excluding the {stats['failed_rows']} failed row(s) and save only the {stats['valid_rows']} validated row(s)",
                            value=False,
                            key="chk_partial_valid_save",
                        )

                valid_df = val_res["valid_df"]
                if allow_save_valid and not valid_df.empty:
                    st.markdown(
                        f'<div class="info-strip"><strong>Action 1 Ready:</strong> {len(valid_df)} validated pre-exam student records ready to save cleanly (without automatic model training or prediction overwriting).</div>',
                        unsafe_allow_html=True,
                    )
                    prev_cols = [c for c in ["student_id", "attendance", "internal_1", "internal_2", "assignment", "practical", "previous_performance", "previous_backlogs"] if c in valid_df.columns]
                    st.dataframe(valid_df[prev_cols].head(10), use_container_width=True, hide_index=True)

                    if st.button("1. Validate & Save Academic Data", type="primary", key="btn_save_valid_cls"):
                        if not class_input.strip() or not subj_input.strip() or not sem_input.strip():
                            st.error("Class Name, Subject Name, and Semester are all required.")
                        else:
                            ds_id = database.save_uploaded_dataset(
                                up_file.name,
                                class_input.strip(),
                                subj_input.strip(),
                                sem_input.strip(),
                                user["username"],
                                valid_df,
                                replace_existing=replace_chk,
                                auth_ctx=auth_ctx,
                                class_id=sel_class_id,
                                subject_id=sel_subject_id,
                                generate_predictions=False,
                            )
                            st.session_state["selected_class_ds_id"] = ds_id
                            st.session_state["dm_saved_upload_id"] = ds_id
                            st.session_state.pop("upload_edited_df", None)
                            st.success(
                                f"Saved pre-exam academic records (#{ds_id} — {class_input.strip()} / {subj_input.strip()}, {len(valid_df)} students). "
                                "Use '2. Generate Predictions' below whenever ready to run predictions."
                            )
                            st.rerun()
                elif stats["failed_rows"] > 0 and not errors_df.empty:
                    if st.button("Log Failed Upload Audit Record", key="btn_log_failed_up", type="secondary"):
                        repo.record_failed_upload_attempt(
                            auth_ctx,
                            up_file.name,
                            sel_class_id,
                            sel_subject_id,
                            stats["total_rows"],
                            f"valid={stats['valid_rows']}, failed={stats['failed_rows']}, duplicates={stats['duplicate_rows']}",
                        )
                        st.info("Logged validation failure in audit trail.")
            except Exception as ex:
                st.error(f"Could not process uploaded file: {ex}")

    # Clearly Separated Workflow Action 2: Generate Predictions on Saved Academic Datasets
    with st.container(border=True):
        render_html('<div class="card-heading">Step 2: Generate Predictions for Saved Academic Data</div>')
        render_html(
            '<div class="card-subtext">Run predictions separately using approved historical ML models (or Institutional Policy Baseline if no historical model is active). Unlabelled current uploads never trigger automatic model training.</div>'
        )
        scope_user = None if role == "admin" else user["username"]
        saved_ds = database.get_datasets(uploaded_by=scope_user, auth_ctx=auth_ctx)
        if saved_ds.empty:
            st.info("No saved academic uploads yet. Complete Action 1 above first.")
            return

        active_model_rec = ml_pipeline.get_active_model_record(college_id=college_id)
        if active_model_rec:
            st.caption(
                f"Scoped Production ML Model Active: {active_model_rec['model_name']} ({active_model_rec['model_version']}) | "
                f"Dataset: {active_model_rec['training_dataset_reference']} — For full G6 AI predictions, open Performance Prediction."
            )
        else:
            st.caption("No active ML model currently enabled in registry — use Performance Prediction after activating a verified model (or score policy indicators below).")

        ds_options = {
            f"#{r['id']} — {r['class_name']} | {r['subject']} ({r['semester']}) [{r['row_count']} students]": int(r["id"])
            for _, r in saved_ds.iterrows()
        }
        opt_labels = list(ds_options.keys())
        opt_ids = list(ds_options.values())
        saved_pick = st.session_state.get("dm_saved_upload_id") or st.session_state.get("selected_class_ds_id")
        default_idx = opt_ids.index(saved_pick) if saved_pick in opt_ids else 0

        chosen_label = st.selectbox("Select Saved Academic Dataset", opt_labels, index=default_idx, key="dm_pred_ds_select")
        chosen_ds_id = ds_options[chosen_label]

        if st.button("2. Generate Predictions", type="primary", key=f"dm_btn_gen_pred_{chosen_ds_id}"):
            res_pred = database.generate_predictions_for_upload(
                chosen_ds_id,
                ml_pipeline.apply_active_model_or_policy,
                auth_ctx=auth_ctx,
            )
            st.session_state["selected_class_ds_id"] = chosen_ds_id
            st.success(
                f"Generated {res_pred['count']} predictions using {res_pred['model_name']} ({res_pred['model_version']}): "
                f"Good={res_pred['good_count']}, Average={res_pred['avg_count']}, At Risk={res_pred['risk_count']}."
            )
            st.rerun()

        ds_meta_rows = saved_ds[saved_ds["id"] == chosen_ds_id]
        ds_meta = ds_meta_rows.iloc[0] if not ds_meta_rows.empty else None
        ds_students = database.get_students(dataset_id=chosen_ds_id, auth_ctx=auth_ctx)
        if not ds_students.empty:
            render_class_prediction_fn(ds_students, ds_meta, thresholds, f"up_{chosen_ds_id}")


def _render_marks_entry_subsection(user: dict, role: str, auth_ctx, database, ml_engine):
    render_html('<div class="card-heading" style="margin-bottom:6px;">Enter / Update Pre-Exam Assessment Marks</div>')
    scope_user = None if role == "admin" else user["username"]
    my_ds = database.get_datasets(uploaded_by=scope_user, auth_ctx=auth_ctx)

    if my_ds.empty:
        st.info("No saved class datasets yet. Upload an academic dataset first under 'Upload Academic Dataset'.")
        return

    ds_opts = {f"#{r['id']} — {r['class_name']} | {r['subject']} ({r['semester']})": int(r["id"]) for _, r in my_ds.iterrows()}
    sel_ds_label = st.selectbox("Select Class & Subject Dataset", list(ds_opts.keys()), key="dm_marks_ds_sel")
    active_ds_id = ds_opts[sel_ds_label]
    ds_students = database.get_students(dataset_id=active_ds_id, auth_ctx=auth_ctx).sort_values("student_id")

    if ds_students.empty:
        st.info("No student records found in this upload.")
        return

    with st.container(border=True):
        st.markdown('<div class="card-heading">Update Individual Student Marks (Pre-Exam Components)</div>', unsafe_allow_html=True)
        sid_m = st.selectbox("Select Student ID (Anonymised)", ds_students["student_id"].tolist(), key="dm_marks_sid")
        crow = ds_students[ds_students["student_id"] == sid_m].iloc[0]
        mc1, mc2 = st.columns(2)
        with mc1:
            u_i1 = st.number_input("Internal Test 1 (out of 28)", 0.0, 28.0, float(crow["internal_1"]), 0.5, key="dm_u_i1")
            u_asn = st.number_input("Assignment Score (out of 10)", 0.0, 10.0, float(crow["assignment"]), 0.5, key="dm_u_asn")
        with mc2:
            u_i2 = st.number_input("Internal Test 2 (out of 42)", 0.0, 42.0, float(crow["internal_2"]), 0.5, key="dm_u_i2")
            u_prac = st.number_input("Practical Marks (out of 50)", 0.0, 50.0, float(crow["practical"]), 0.5, key="dm_u_prac")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Marks & Update Academic Summary", type="primary", key="dm_save_marks_btn", use_container_width=True):
                upd = database.update_student_marks(
                    active_ds_id, sid_m, u_i1, u_i2, u_asn, u_prac, 0.0,
                    user["full_name"], ml_engine.classify_student_record, auth_ctx=auth_ctx,
                )
                if upd:
                    st.success(f"Updated pre-exam marks for {upd['student_id']}: Academic summary = {upd['overall_score']}% ({upd['category']}).")
                    st.rerun()
        with b2:
            if st.button("Generate Updated Predictions for Class", type="secondary", key="dm_marks_gen_pred_btn", use_container_width=True):
                res_p = database.generate_predictions_for_upload(active_ds_id, ml_pipeline.apply_active_model_or_policy, auth_ctx=auth_ctx)
                st.success(f"Refreshed predictions for {res_p['count']} students ({res_p['model_version']}).")
                st.rerun()

    with st.container(border=True):
        st.markdown('<div class="card-heading">Current Class Marks Overview</div>', unsafe_allow_html=True)
        disp = ds_students[["student_id", "attendance", "internal_1", "internal_2", "internal_marks", "assignment", "practical", "overall_score", "category"]].rename(
            columns={
                "student_id": "Student ID",
                "attendance": "Attendance %",
                "internal_1": "Internal 1",
                "internal_2": "Internal 2",
                "internal_marks": "Internals /70",
                "assignment": "Assignment /10",
                "practical": "Practical /50",
                "overall_score": "Overall %",
                "category": "Category",
            }
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)


def _render_attendance_import_subsection(user: dict, role: str, auth_ctx, database, ml_engine):
    render_html('<div class="card-heading" style="margin-bottom:6px;">Attendance Import & Bulk Class Attendance</div>')
    scope_user = None if role == "admin" else user["username"]
    my_ds = database.get_datasets(uploaded_by=scope_user, auth_ctx=auth_ctx)

    if my_ds.empty:
        st.info("No saved class datasets yet. Upload an academic dataset first under 'Upload Academic Dataset'.")
        return

    ds_opts = {f"#{r['id']} — {r['class_name']} | {r['subject']} ({r['semester']})": int(r["id"]) for _, r in my_ds.iterrows()}
    sel_ds_label = st.selectbox("Select Class & Subject Dataset", list(ds_opts.keys()), key="dm_att_ds_sel")
    active_ds_id = ds_opts[sel_ds_label]
    ds_students = database.get_students(dataset_id=active_ds_id, auth_ctx=auth_ctx).sort_values("student_id")

    att_mode = st.radio(
        "Choose Attendance Workflow",
        ["Import Attendance CSV / Excel Sheet", "Mark Class Bulk Attendance (Present / Absent)"],
        horizontal=True,
        key="dm_att_mode_radio",
    )

    if att_mode == "Import Attendance CSV / Excel Sheet":
        with st.container(border=True):
            st.markdown('<div class="card-heading">Upload Attendance Sheet (CSV / Excel)</div>', unsafe_allow_html=True)
            st.caption("Include columns: Student_ID and either Attendance (%) [0–100] OR Status [Present / Absent].")
            c_dt, c_dl = st.columns([1.4, 1.4])
            imp_date = c_dt.date_input("Session / Effective Date", value=date.today(), key="dm_att_imp_date")
            c_dl.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            c_dl.download_button(
                "Download Attendance Template (CSV)",
                data=upload_validator.get_attendance_template_bytes("csv"),
                file_name="attendance_import_template.csv",
                mime="text/csv",
                use_container_width=True,
                key="dm_att_tmpl_btn",
            )
            att_file = st.file_uploader("Upload Attendance File", type=["csv", "xlsx", "xls"], key="dm_att_file_up")
            if att_file is not None:
                try:
                    att_raw = ml_engine.load_raw_dataframe(att_file)
                    st.dataframe(att_raw.head(10), use_container_width=True, hide_index=True)
                    if st.button("Validate & Import Attendance", type="primary", key="dm_att_imp_submit"):
                        res_imp = repo.import_bulk_attendance_sheet(
                            auth_ctx, active_ds_id, str(imp_date), att_raw, ml_engine.classify_student_record
                        )
                        if res_imp["updated"] > 0:
                            st.success(f"Imported attendance updates for {res_imp['updated']} student(s).")
                        if res_imp["failed"] > 0 and not res_imp["errors_df"].empty:
                            st.warning(f"{res_imp['failed']} row(s) reported validation errors:")
                            st.dataframe(res_imp["errors_df"], use_container_width=True, hide_index=True)
                        elif res_imp["updated"] > 0:
                            st.rerun()
                except Exception as exc:
                    st.error(f"Could not read attendance sheet: {exc}")
    else:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Mark Bulk Class Attendance</div>', unsafe_allow_html=True)
            att_c1, att_c2, att_c3 = st.columns([1.2, 1.2, 1.4])
            att_date = att_c1.date_input("Session Date", value=date.today(), key="dm_bulk_att_date")
            mark_all = att_c2.checkbox("Set all to Present", value=True, key="dm_bulk_mark_all")
            att_search = att_c3.text_input("Filter Student ID (optional)", placeholder="Search e.g. S-4A", key="dm_att_stu_search")

            att_view = ds_students
            if att_search.strip():
                att_view = ds_students[ds_students["student_id"].str.contains(att_search.strip(), case=False, na=False)]

            st.caption(f"Showing {len(att_view)} of {len(ds_students)} students in class.")
            att_records = []
            for _, row in att_view.iterrows():
                ca, cb, cc, cd = st.columns([1.2, 1.1, 1.1, 1.4])
                ca.markdown(f"**{row['student_id']}**")
                cb.write(f"Att: {row['attendance']}%")
                cc.markdown(chip_html(row["category"], small=True), unsafe_allow_html=True)
                st_choice = cd.selectbox(
                    "Status",
                    ["Present", "Absent"],
                    index=0 if mark_all else 1,
                    key=f"dm_att_{active_ds_id}_{row['student_id']}",
                    label_visibility="collapsed",
                )
                att_records.append((row["student_id"], st_choice))
            if st.button("Submit Bulk Attendance", type="primary", key="dm_submit_bulk_att"):
                cnt = database.record_bulk_attendance(
                    active_ds_id, str(att_date), att_records, user["full_name"], ml_engine.classify_student_record, auth_ctx=auth_ctx
                )
                st.success(f"Updated attendance for {cnt} students.")
                st.rerun()


def _render_upload_history_subsection(auth_ctx, database):
    with st.container(border=True):
        render_html('<div class="card-heading">Authorized Upload History & Prediction Readiness</div>')
        hist_df = repo.get_faculty_upload_history_df(auth_ctx)
        if hist_df.empty:
            st.info("No upload attempts recorded yet for your authorized scope.")
            return

        c1, c2 = st.columns(2)
        stat_opts = ["All"] + sorted(hist_df["upload_status"].dropna().unique().tolist())
        sel_stat = c1.selectbox("Filter by Upload Status", stat_opts, key="dm_hist_status_f")
        subj_opts = ["All"] + sorted([s for s in hist_df["subject_name"].dropna().unique().tolist() if s])
        sel_subj = c2.selectbox("Filter by Subject", subj_opts, key="dm_hist_subj_f")

        view = hist_df.copy()
        if sel_stat != "All":
            view = view[view["upload_status"] == sel_stat]
        if sel_subj != "All":
            view = view[view["subject_name"] == sel_subj]

        disp = view[
            ["upload_id", "file_name", "class_name", "subject_name", "upload_status", "row_count", "good_count", "avg_count", "risk_count", "prediction_status", "prediction_count", "uploaded_at"]
        ].rename(
            columns={
                "upload_id": "Upload #",
                "file_name": "File",
                "class_name": "Class",
                "subject_name": "Subject",
                "upload_status": "Status",
                "row_count": "Rows",
                "good_count": "Good",
                "avg_count": "Avg",
                "risk_count": "At Risk",
                "prediction_status": "Prediction Status",
                "prediction_count": "Predictions",
                "uploaded_at": "Uploaded At",
            }
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)

        processed_rows = view[view["upload_status"] == "processed"]
        if not processed_rows.empty:
            p_opts = {
                f"#{int(r['upload_id'])} — {r['file_name']} ({r['class_name']} / {r['subject_name']}) [{r['prediction_status']}]": int(r["upload_id"])
                for _, r in processed_rows.iterrows()
            }
            p_pick = st.selectbox("Run / Refresh Predictions from History", list(p_opts.keys()), key="dm_hist_pred_pick")
            if st.button("Generate Predictions for Selected History Upload", type="primary", key="dm_hist_gen_btn"):
                res_p = database.generate_predictions_for_upload(
                    p_opts[p_pick],
                    ml_pipeline.apply_active_model_or_policy,
                    auth_ctx=auth_ctx,
                )
                st.success(f"Generated {res_p['count']} predictions ({res_p['model_name']} - {res_p['model_version']}).")
                st.rerun()


def render_data_management_hub(
    user: dict,
    role: str,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    ml_engine,
    render_class_prediction_fn,
):
    """Phase 4 Faculty Data Management Hub with 5 organized subsections."""
    st.markdown('<div class="page-title">Data Management</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Upload and validate pre-exam datasets, update student marks, import attendance, review upload history, and download sample templates.</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Upload Academic Dataset",
        "2. Enter / Update Marks",
        "3. Attendance Import",
        "4. Upload History",
        "5. Download Sample Template",
    ])

    with tab1:
        _render_upload_academic_dataset_subsection(
            user=user,
            role=role,
            auth_ctx=auth_ctx,
            college_id=college_id,
            thresholds=thresholds,
            database=database,
            ml_engine=ml_engine,
            render_class_prediction_fn=render_class_prediction_fn,
            show_inline_template_download=False,
        )
    with tab2:
        _render_marks_entry_subsection(user, role, auth_ctx, database, ml_engine)
    with tab3:
        _render_attendance_import_subsection(user, role, auth_ctx, database, ml_engine)
    with tab4:
        _render_upload_history_subsection(auth_ctx, database)
    with tab5:
        _render_sample_template_block(key_prefix="dm_tab5")

    render_html('<div class="footer-note">Student IDs are anonymised. Current pre-exam records never auto-train supervised ML models.</div>')


def render_upload_tab(
    user: dict,
    role: str,
    auth_ctx,
    college_id: int | None,
    thresholds: dict,
    database,
    ml_engine,
    render_class_prediction_fn,
):
    """Preserved Admin Portal Upload Class Data tab (separated Save Academic Data + Generate Predictions)."""
    st.markdown('<div class="page-title">Upload class data & generate predictions</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Select target class and subject, validate pre-exam inputs, save academic records, and run predictions separately.</div>',
        unsafe_allow_html=True,
    )
    _render_upload_academic_dataset_subsection(
        user=user,
        role=role,
        auth_ctx=auth_ctx,
        college_id=college_id,
        thresholds=thresholds,
        database=database,
        ml_engine=ml_engine,
        render_class_prediction_fn=render_class_prediction_fn,
        show_inline_template_download=True,
    )
    render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')
