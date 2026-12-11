import re
from sqlalchemy import inspect, text
from backend.db import get_engine, get_session
from backend.models import (
    AcademicCalendarEvent,
    AcademicRecord,
    AcademicSession,
    AttendanceLog,
    AuditLog,
    Base,
    ClassGroup,
    College,
    CollegeSetting,
    Course,
    Department,
    ExamPolicy,
    FacultyAssignment,
    Intervention,
    MLAlgorithmEvaluation,
    MLModelRegistry,
    MLTrainingDataset,
    MLTrainingRecord,
    MarksLog,
    ModelActivationHistory,
    Prediction,
    SemesterConfig,
    Student,
    Subject,
    TrainingHistory,
    Upload,
    User,
    utcnow_str,
)
from backend.security import anonymize_student_code, normalize_role


DEFAULT_THRESHOLDS = {
    "risk_att_threshold": 60.0,
    "risk_score_threshold": 50.0,
    "good_att_threshold": 75.0,
    "good_score_threshold": 75.0,
}


def ensure_default_college_settings(session, college_id: int):
    now = utcnow_str()
    existing = {
        row.key
        for row in session.query(CollegeSetting).filter(CollegeSetting.college_id == college_id).all()
    }
    for k, v in DEFAULT_THRESHOLDS.items():
        if k not in existing:
            session.add(CollegeSetting(college_id=college_id, key=k, value=v, updated_at=now))


def _needs_legacy_migration(engine) -> bool:
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    if "colleges" in tables and "academic_records" in tables and "users" in tables:
        user_cols = {c["name"] for c in insp.get_columns("users")}
        if "user_id" in user_cols and "college_id" in user_cols:
            return False
    # Check if old prototype tables exist without multi-college columns
    if "users" in tables:
        user_cols = {c["name"] for c in insp.get_columns("users")}
        if "user_id" not in user_cols:
            return True
    if "students" in tables:
        stu_cols = {c["name"] for c in insp.get_columns("students")}
        if "student_code" not in stu_cols:
            return True
    return False


def _derive_safe_dept_code(dept_name: str, used_codes: set[str], dept_id: int) -> str:
    """Derive a clean, normalized, collision-free department code for legacy NULL rows."""
    cleaned = re.sub(r"[^A-Z0-9_-]", "", str(dept_name or "").strip().upper().replace(" ", "-"))
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-_")
    base = (cleaned[:24] if len(cleaned) >= 2 else f"DEPT{dept_id}")
    candidate = base
    suffix = 2
    while candidate in used_codes:
        tail = f"-{suffix}"
        candidate = f"{base[:24 - len(tail)]}{tail}"
        suffix += 1
    return candidate


def _ensure_incremental_columns(engine):
    """Safely add Phase 7+ / Phase C / SISTec-R columns & indexes without altering or dropping live data."""
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    is_pg = engine.dialect.name == "postgresql"
    bool_false = "FALSE" if is_pg else "0"
    bool_true = "TRUE" if is_pg else "1"

    with engine.begin() as conn:
        if "users" in tables:
            u_cols = {c["name"] for c in insp.get_columns("users")}
            if "notification_prefs" not in u_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN notification_prefs TEXT NOT NULL DEFAULT '{}'"))
            if "department_id" not in u_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN department_id INTEGER"))
            if "employee_id" not in u_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN employee_id VARCHAR(64)"))
            if "designation" not in u_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN designation VARCHAR(120)"))
            if "must_change_password" not in u_cols:
                conn.execute(text(f"ALTER TABLE users ADD COLUMN must_change_password BOOLEAN NOT NULL DEFAULT {bool_false}"))
            if "session_version" not in u_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 1"))

            # Normalize employee_id strings & verify no non-null duplicates exist before creating partial unique index
            u_rows = conn.execute(text("SELECT user_id, college_id, employee_id FROM users WHERE employee_id IS NOT NULL")).fetchall()
            seen_emp: dict[tuple[int | None, str], int] = {}
            for uid, cid, eid in u_rows:
                norm_eid = str(eid).strip().upper()
                if not norm_eid:
                    conn.execute(text("UPDATE users SET employee_id = NULL WHERE user_id = :uid"), {"uid": uid})
                    continue
                key = (cid, norm_eid)
                if key in seen_emp:
                    raise RuntimeError(
                        f"Duplicate employee_id '{norm_eid}' in college_id={cid} "
                        f"(user_ids {seen_emp[key]} and {uid}); resolve conflict before migrating."
                    )
                seen_emp[key] = uid
                if norm_eid != eid:
                    conn.execute(text("UPDATE users SET employee_id = :eid WHERE user_id = :uid"), {"eid": norm_eid, "uid": uid})
            conn.execute(
                text("CREATE UNIQUE INDEX IF NOT EXISTS uq_users_college_emp_id ON users (college_id, employee_id) WHERE employee_id IS NOT NULL")
            )

        if "departments" in tables:
            d_cols = {c["name"] for c in insp.get_columns("departments")}
            if "department_code" not in d_cols:
                conn.execute(text("ALTER TABLE departments ADD COLUMN department_code VARCHAR(32) NOT NULL DEFAULT ''"))
            if "status" not in d_cols:
                conn.execute(text("ALTER TABLE departments ADD COLUMN status VARCHAR(32) NOT NULL DEFAULT 'active'"))

            # Validate existing non-empty codes first without silently deleting/overwriting conflicts
            d_rows = conn.execute(
                text("SELECT department_id, college_id, department_name, department_code FROM departments ORDER BY department_id")
            ).fetchall()
            used_by_college: dict[int, set[str]] = {}
            code_owners: dict[tuple[int, str], tuple[int, str]] = {}
            missing_rows: list[tuple[int, int, str]] = []
            for did, cid, dname, dcode in d_rows:
                used = used_by_college.setdefault(int(cid), set())
                raw_code = str(dcode or "").strip().upper()
                if raw_code:
                    key = (int(cid), raw_code)
                    if key in code_owners:
                        prev_id, prev_name = code_owners[key]
                        raise RuntimeError(
                            f"Duplicate department_code '{raw_code}' in college_id={cid}: "
                            f"'{prev_name}' (id={prev_id}) and '{dname}' (id={did}). "
                            "Resolve conflicting codes before adding unique constraint."
                        )
                    code_owners[key] = (did, dname)
                    used.add(raw_code)
                    if raw_code != dcode:
                        conn.execute(
                            text("UPDATE departments SET department_code = :code WHERE department_id = :did"),
                            {"code": raw_code, "did": did},
                        )
                else:
                    missing_rows.append((did, int(cid), str(dname or "")))

            for did, cid, dname in missing_rows:
                used = used_by_college.setdefault(cid, set())
                derived = _derive_safe_dept_code(dname, used, did)
                used.add(derived)
                conn.execute(
                    text("UPDATE departments SET department_code = :code WHERE department_id = :did"),
                    {"code": derived, "did": did},
                )
            conn.execute(
                text("CREATE UNIQUE INDEX IF NOT EXISTS uq_dept_college_code ON departments (college_id, department_code)")
            )

        if "courses" in tables:
            c_cols = {c["name"] for c in insp.get_columns("courses")}
            if "duration_years" not in c_cols:
                conn.execute(text("ALTER TABLE courses ADD COLUMN duration_years INTEGER NOT NULL DEFAULT 4"))
            if "total_semesters" not in c_cols:
                conn.execute(text("ALTER TABLE courses ADD COLUMN total_semesters INTEGER NOT NULL DEFAULT 8"))
            if "status" not in c_cols:
                conn.execute(text("ALTER TABLE courses ADD COLUMN status VARCHAR(32) NOT NULL DEFAULT 'active'"))

        if "academic_sessions" in tables:
            s_cols = {c["name"] for c in insp.get_columns("academic_sessions")}
            if "academic_year" not in s_cols:
                conn.execute(text("ALTER TABLE academic_sessions ADD COLUMN academic_year VARCHAR(32)"))
            if "is_current" not in s_cols:
                conn.execute(text(f"ALTER TABLE academic_sessions ADD COLUMN is_current BOOLEAN NOT NULL DEFAULT {bool_false}"))
            if "status" not in s_cols:
                conn.execute(text("ALTER TABLE academic_sessions ADD COLUMN status VARCHAR(32) NOT NULL DEFAULT 'active'"))

            conn.execute(text("UPDATE academic_sessions SET academic_year = session_name WHERE academic_year IS NULL"))
            cids = [r[0] for r in conn.execute(text("SELECT DISTINCT college_id FROM academic_sessions")).fetchall()]
            for cid in cids:
                cur_rows = conn.execute(
                    text(
                        f"SELECT session_id FROM academic_sessions WHERE college_id = :cid AND is_current = {bool_true} ORDER BY session_id DESC"
                    ),
                    {"cid": cid},
                ).fetchall()
                if len(cur_rows) == 0:
                    pick = conn.execute(
                        text(
                            "SELECT session_id FROM academic_sessions WHERE college_id = :cid "
                            "ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, session_id DESC LIMIT 1"
                        ),
                        {"cid": cid},
                    ).fetchone()
                    if pick:
                        conn.execute(
                            text(f"UPDATE academic_sessions SET is_current = {bool_true} WHERE session_id = :sid"),
                            {"sid": pick[0]},
                        )
                elif len(cur_rows) > 1:
                    keep_id = cur_rows[0][0]
                    conn.execute(
                        text(f"UPDATE academic_sessions SET is_current = {bool_false} WHERE college_id = :cid AND session_id != :sid"),
                        {"cid": cid, "sid": keep_id},
                    )
            conn.execute(
                text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_active_current_session_college "
                    f"ON academic_sessions (college_id) WHERE is_current = {bool_true}"
                )
            )

        for tbl_name in ("classes", "subjects"):
            if tbl_name in tables:
                t_cols = {c["name"] for c in insp.get_columns(tbl_name)}
                if "status" not in t_cols:
                    conn.execute(text(f"ALTER TABLE {tbl_name} ADD COLUMN status VARCHAR(32) NOT NULL DEFAULT 'active'"))

        if "ml_models" in tables:
            m_cols = {c["name"] for c in insp.get_columns("ml_models")}
            ml_alters = [
                ("college_id", "INTEGER"),
                ("training_dataset_id", "INTEGER"),
                ("trained_by_user_id", "INTEGER"),
                ("department_id", "INTEGER"),
                ("session_id", "INTEGER"),
                ("subject_id", "INTEGER"),
                ("scope_type", "VARCHAR(32) NOT NULL DEFAULT 'subject'"),
                ("status", "VARCHAR(32) NOT NULL DEFAULT 'active'"),
                ("hyperparameters_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("validation_strategy", "VARCHAR(64) NOT NULL DEFAULT 'stratified_kfold'"),
                ("training_duration_sec", "FLOAT"),
                ("selection_score", "FLOAT"),
                ("acceptance_passed", f"BOOLEAN NOT NULL DEFAULT {bool_true}"),
                ("acceptance_notes", "TEXT NOT NULL DEFAULT ''"),
                ("training_dataset_version", "INTEGER"),
                ("dataset_source_type", "VARCHAR(64) NOT NULL DEFAULT 'historical_upload'"),
                ("training_mode", "VARCHAR(32) NOT NULL DEFAULT 'quick'"),
                ("target_definition", "TEXT NOT NULL DEFAULT ''"),
                ("split_details_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("baseline_macro_f1", "FLOAT"),
                ("evaluation_artifacts_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("scope_key", "VARCHAR(160) NOT NULL DEFAULT ''"),
                ("deployed_session_id", "INTEGER"),
                ("deployment_scope_key", "VARCHAR(160) NOT NULL DEFAULT ''"),
                ("artifact_sha256", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("artifact_size_bytes", "INTEGER"),
                ("dependency_versions_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("feature_schema_version", "VARCHAR(32) NOT NULL DEFAULT 'g3_8feat_v1'"),
                ("target_policy_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("is_archived", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
                ("activated_at", "VARCHAR(32)"),
                ("activated_by_user_id", "INTEGER"),
                ("deactivated_at", "VARCHAR(32)"),
            ]
            for col_name, col_def in ml_alters:
                if col_name not in m_cols:
                    conn.execute(text(f"ALTER TABLE ml_models ADD COLUMN {col_name} {col_def}"))

            # Backfill canonical scope_key on legacy rows and enforce unique active model per scope_key
            conn.execute(
                text(
                    "UPDATE ml_models SET scope_key = "
                    "'college:' || COALESCE(college_id, 0) || '|dept:' || COALESCE(department_id, 0) "
                    "|| '|subj:' || COALESCE(subject_id, 0) || '|sess:' || COALESCE(session_id, 0) "
                    "WHERE scope_key IS NULL OR scope_key = ''"
                )
            )
            conn.execute(
                text(
                    "UPDATE ml_models SET deployment_scope_key = "
                    "'college:' || COALESCE(college_id, 0) || '|dept:' || COALESCE(department_id, 0) "
                    "|| '|subj:' || COALESCE(subject_id, 0) || '|sess:' || COALESCE(deployed_session_id, session_id, 0) "
                    "WHERE deployment_scope_key IS NULL OR deployment_scope_key = ''"
                )
            )
            conn.execute(
                text(
                    "UPDATE ml_models SET deployed_session_id = session_id "
                    "WHERE deployed_session_id IS NULL AND session_id IS NOT NULL"
                )
            )
            dup_scopes = conn.execute(
                text(
                    f"SELECT scope_key, MAX(model_id) FROM ml_models WHERE is_active = {bool_true} "
                    f"GROUP BY scope_key HAVING COUNT(*) > 1"
                )
            ).fetchall()
            for sc_key, keep_mid in dup_scopes:
                conn.execute(
                    text(
                        f"UPDATE ml_models SET is_active = {bool_false}, status = 'inactive' "
                        f"WHERE scope_key = :sk AND model_id != :mid AND is_active = {bool_true}"
                    ),
                    {"sk": sc_key, "mid": keep_mid},
                )
            conn.execute(
                text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_active_ml_model_scope "
                    f"ON ml_models (scope_key) WHERE is_active = {bool_true}"
                )
            )
            dup_dep_scopes = conn.execute(
                text(
                    f"SELECT deployment_scope_key, MAX(model_id) FROM ml_models WHERE is_active = {bool_true} "
                    f"GROUP BY deployment_scope_key HAVING COUNT(*) > 1"
                )
            ).fetchall()
            for d_key, keep_mid in dup_dep_scopes:
                conn.execute(
                    text(
                        f"UPDATE ml_models SET is_active = {bool_false}, status = 'inactive' "
                        f"WHERE deployment_scope_key = :dk AND model_id != :mid AND is_active = {bool_true}"
                    ),
                    {"dk": d_key, "mid": keep_mid},
                )
            conn.execute(
                text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_active_ml_model_deploy_scope "
                    f"ON ml_models (deployment_scope_key) WHERE is_active = {bool_true}"
                )
            )

        if "model_activation_history" in tables:
            ah_cols = {c["name"] for c in insp.get_columns("model_activation_history")}
            ah_alters = [
                ("new_model_id", "INTEGER"),
                ("actor_role", "VARCHAR(32) NOT NULL DEFAULT 'faculty'"),
                ("scope_key", "VARCHAR(160) NOT NULL DEFAULT ''"),
                ("operation_result", "VARCHAR(32) NOT NULL DEFAULT 'success'"),
                ("failure_reason", "TEXT NOT NULL DEFAULT ''"),
            ]
            for col_name, col_def in ah_alters:
                if col_name not in ah_cols:
                    conn.execute(text(f"ALTER TABLE model_activation_history ADD COLUMN {col_name} {col_def}"))

        if "ml_training_datasets" in tables:
            ds_cols = {c["name"] for c in insp.get_columns("ml_training_datasets")}
            ds_alters = [
                ("provenance_confirmed", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
                ("provenance_confirmed_by", "INTEGER"),
                ("provenance_confirmed_at", "VARCHAR(32)"),
                ("provenance_notes", "TEXT NOT NULL DEFAULT ''"),
            ]
            for col_name, col_def in ds_alters:
                if col_name not in ds_cols:
                    conn.execute(text(f"ALTER TABLE ml_training_datasets ADD COLUMN {col_name} {col_def}"))

        if "training_history" in tables:
            th_cols = {c["name"] for c in insp.get_columns("training_history")}
            th_alters = [
                ("training_dataset_id", "INTEGER"),
                ("department_id", "INTEGER"),
                ("session_id", "INTEGER"),
                ("subject_id", "INTEGER"),
                ("algorithms_run_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("validation_strategy", "VARCHAR(64) NOT NULL DEFAULT 'stratified_kfold'"),
                ("training_duration_sec", "FLOAT"),
                ("notes", "TEXT NOT NULL DEFAULT ''"),
                ("training_dataset_version", "INTEGER"),
                ("dataset_source_type", "VARCHAR(64) NOT NULL DEFAULT 'historical_upload'"),
                ("training_mode", "VARCHAR(32) NOT NULL DEFAULT 'quick'"),
                ("selected_algorithm", "VARCHAR(120) NOT NULL DEFAULT ''"),
                ("split_details_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("completed_count", "INTEGER NOT NULL DEFAULT 0"),
                ("failed_count", "INTEGER NOT NULL DEFAULT 0"),
                ("skipped_count", "INTEGER NOT NULL DEFAULT 0"),
            ]
            for col_name, col_def in th_alters:
                if col_name not in th_cols:
                    conn.execute(text(f"ALTER TABLE training_history ADD COLUMN {col_name} {col_def}"))

        if "ml_algorithm_evaluations" in tables:
            ev_cols = {c["name"] for c in insp.get_columns("ml_algorithm_evaluations")}
            ev_alters = [
                ("training_id", "INTEGER"),
                ("status", "VARCHAR(32) NOT NULL DEFAULT 'Completed'"),
                ("error_message", "TEXT NOT NULL DEFAULT ''"),
                ("split_role", "VARCHAR(32) NOT NULL DEFAULT 'validation'"),
                ("per_class_metrics_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("classification_report_text", "TEXT NOT NULL DEFAULT ''"),
                ("train_macro_f1", "FLOAT"),
                ("cv_fold_scores_json", "TEXT NOT NULL DEFAULT '[]'"),
            ]
            for col_name, col_def in ev_alters:
                if col_name not in ev_cols:
                    conn.execute(text(f"ALTER TABLE ml_algorithm_evaluations ADD COLUMN {col_name} {col_def}"))

        if "predictions" in tables:
            p_cols = {c["name"] for c in insp.get_columns("predictions")}
            p_alters = [
                ("batch_id", "VARCHAR(64)"),
                ("department_id", "INTEGER"),
                ("class_id", "INTEGER"),
                ("subject_id", "INTEGER"),
                ("session_id", "INTEGER"),
                ("target_exam", "VARCHAR(100) NOT NULL DEFAULT 'End-Semester Examination'"),
                ("model_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("training_dataset_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("feature_schema_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("target_policy_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
                ("quiz", "FLOAT"),
                ("quiz_marks", "FLOAT"),
                ("previous_performance", "FLOAT"),
                ("previous_backlogs", "INTEGER NOT NULL DEFAULT 0"),
                ("input_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("expected_final_marks_available", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
                ("confidence_available", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
                ("feature_completeness_pct", "FLOAT NOT NULL DEFAULT 100.0"),
                ("explanation_method", "VARCHAR(64) NOT NULL DEFAULT 'Policy'"),
                ("reliability_warnings_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("data_cutoff_at", "VARCHAR(32) NOT NULL DEFAULT ''"),
                ("prediction_mode", "VARCHAR(32) NOT NULL DEFAULT 'single'"),
                ("review_status", "VARCHAR(32) NOT NULL DEFAULT 'Pending Review'"),
                ("reviewed_by_user_id", "INTEGER"),
                ("reviewed_at", "VARCHAR(32)"),
                ("review_notes", "TEXT NOT NULL DEFAULT ''"),
                ("is_prediction_snapshot", f"BOOLEAN NOT NULL DEFAULT {bool_true}"),
            ]
            for col_name, col_def in p_alters:
                if col_name not in p_cols:
                    conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_def}"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_predictions_batch_id ON predictions (batch_id)"))
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_predictions_scope_stu "
                    "ON predictions (college_id, subject_id, session_id, student_code)"
                )
            )
        if "actual_results" in tables:
            ar_cols = {c["name"] for c in insp.get_columns("actual_results")}
            ar_alters = [
                ("student_code", "VARCHAR(64)"),
                ("department_id", "INTEGER"),
                ("class_id", "INTEGER"),
                ("subject_id", "INTEGER"),
                ("session_id", "INTEGER"),
                ("target_exam", "VARCHAR(100) NOT NULL DEFAULT 'End-Semester Examination'"),
                ("target_exam_date", "VARCHAR(32)"),
                ("recorded_by_user_id", "INTEGER"),
                ("outcome_source", "VARCHAR(64) NOT NULL DEFAULT 'manual_entry'"),
                ("outcome_category_basis", "VARCHAR(64) NOT NULL DEFAULT 'actual_exam_marks'"),
                ("target_policy_version", "VARCHAR(64) NOT NULL DEFAULT ''"),
            ]
            for col_name, col_def in ar_alters:
                if col_name not in ar_cols:
                    conn.execute(text(f"ALTER TABLE actual_results ADD COLUMN {col_name} {col_def}"))
            ar_col_meta = {c["name"]: c for c in insp.get_columns("actual_results")}
            if "record_id" in ar_col_meta and not bool(ar_col_meta["record_id"].get("nullable", True)):
                if engine.dialect.name == "postgresql":
                    conn.execute(text("ALTER TABLE actual_results ALTER COLUMN record_id DROP NOT NULL"))
                else:
                    conn.execute(
                        text(
                            "CREATE TABLE _new_actual_results ("
                            "result_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                            "college_id INTEGER NOT NULL REFERENCES colleges(college_id) ON DELETE CASCADE, "
                            "record_id INTEGER UNIQUE REFERENCES academic_records(record_id) ON DELETE CASCADE, "
                            "student_code VARCHAR(64), "
                            "department_id INTEGER, "
                            "class_id INTEGER, "
                            "subject_id INTEGER, "
                            "session_id INTEGER, "
                            "target_exam VARCHAR(100) NOT NULL DEFAULT 'End-Semester Examination', "
                            "target_exam_date VARCHAR(32), "
                            "final_marks FLOAT NOT NULL, "
                            "performance_label VARCHAR(32) NOT NULL, "
                            "recorded_by_user_id INTEGER, "
                            "outcome_source VARCHAR(64) NOT NULL DEFAULT 'manual_entry', "
                            "outcome_category_basis VARCHAR(64) NOT NULL DEFAULT 'actual_exam_marks', "
                            "target_policy_version VARCHAR(64) NOT NULL DEFAULT '', "
                            "recorded_at VARCHAR(32) NOT NULL"
                            ")"
                        )
                    )
                    conn.execute(
                        text(
                            "INSERT INTO _new_actual_results "
                            "(result_id, college_id, record_id, student_code, department_id, class_id, subject_id, "
                            "session_id, target_exam, target_exam_date, final_marks, performance_label, recorded_by_user_id, "
                            "outcome_source, outcome_category_basis, target_policy_version, recorded_at) "
                            "SELECT result_id, college_id, record_id, student_code, department_id, class_id, subject_id, "
                            "session_id, target_exam, target_exam_date, final_marks, performance_label, recorded_by_user_id, "
                            "outcome_source, outcome_category_basis, target_policy_version, recorded_at FROM actual_results"
                        )
                    )
                    conn.execute(text("DROP TABLE actual_results"))
                    conn.execute(text("ALTER TABLE _new_actual_results RENAME TO actual_results"))
                    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_actual_results_college ON actual_results (college_id)"))
                    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_actual_results_student ON actual_results (student_code)"))
        if "interventions" in tables:
            existing_cols = {c["name"] for c in insp.get_columns("interventions")}
            alters = [
                ("class_id", "INTEGER"),
                ("subject_id", "INTEGER"),
                ("reason_for_intervention", "TEXT NOT NULL DEFAULT ''"),
                ("suggested_support", "TEXT NOT NULL DEFAULT ''"),
                ("action_taken", "TEXT NOT NULL DEFAULT ''"),
                ("follow_up_date", "VARCHAR(32) NOT NULL DEFAULT ''"),
                ("follow_up_outcome", "TEXT NOT NULL DEFAULT ''"),
                ("baseline_attendance", "FLOAT NOT NULL DEFAULT 0.0"),
                ("latest_attendance", "FLOAT NOT NULL DEFAULT 0.0"),
                ("prediction_id", "INTEGER"),
                ("scenario_id", "INTEGER"),
                ("support_goal", "VARCHAR(255) NOT NULL DEFAULT ''"),
                ("review_confirmed", f"BOOLEAN NOT NULL DEFAULT {bool_true}"),
            ]
            for col_name, col_def in alters:
                if col_name not in existing_cols:
                    conn.execute(text(f"ALTER TABLE interventions ADD COLUMN {col_name} {col_def}"))
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_intervention_prediction_event "
                    "ON interventions (prediction_id) WHERE prediction_id IS NOT NULL"
                )
            )


def migrate_to_single_college_sistecr(
    db_url: str | None = None,
    deactivate_legacy_super_admin: bool = True,
) -> dict:
    """
    Non-destructively migrate an existing database for single-college SISTec-R operation:
    - Adds department_id & status columns safely.
    - Renames display name 'SISTec' -> 'SISTec-R' preserving college_id and all FK records.
    - Backfills ml_models.college_id where NULL.
    - Reversibly deactivates legacy super_admin accounts ONLY after verifying an active
      Principal (college_admin) exists and zero operational rows depend on the super_admin.
    """
    run_migrations(db_url)
    now = utcnow_str()
    logs: list[str] = []
    renamed_college = False
    backfilled_models = 0
    deactivated_sa: list[str] = []
    skipped_sa: list[str] = []

    with get_session(db_url) as session:
        active_col = (
            session.query(College)
            .filter(College.status == "active")
            .order_by(College.college_id)
            .first()
        )
        if active_col is None:
            active_col = College(
                college_name="SISTec-R",
                college_code="01",
                status="active",
                created_at=now,
            )
            session.add(active_col)
            session.flush()
            ensure_default_college_settings(session, active_col.college_id)
            logs.append(f"Initialized default active college id={active_col.college_id} ('SISTec-R').")
        elif str(active_col.college_name).strip() == "SISTec":
            active_col.college_name = "SISTec-R"
            renamed_college = True
            session.add(
                AuditLog(
                    user_id=None,
                    college_id=active_col.college_id,
                    action="RENAME_COLLEGE_SISTEC_R",
                    details=f"college_id={active_col.college_id}, old_name=SISTec, new_name=SISTec-R",
                    timestamp=now,
                )
            )
            logs.append(f"Updated college_id={active_col.college_id} display name 'SISTec' -> 'SISTec-R'.")

        ensure_default_college_settings(session, active_col.college_id)

        null_models = session.query(MLModelRegistry).filter(MLModelRegistry.college_id.is_(None)).all()
        for m in null_models:
            m.college_id = active_col.college_id
            backfilled_models += 1
        if backfilled_models:
            logs.append(f"Backfilled college_id={active_col.college_id} on {backfilled_models} ml_models row(s).")

        active_principals = (
            session.query(User)
            .filter(
                User.college_id == active_col.college_id,
                User.role.in_(("college_admin", "admin", "principal")),
                User.status == "active",
            )
            .count()
        )
        if active_principals == 0:
            logs.append("WARNING: No active Principal (college_admin) found; skipped legacy super_admin deactivation.")
        elif deactivate_legacy_super_admin:
            sa_users = (
                session.query(User)
                .filter(User.role == "super_admin", User.status == "active")
                .all()
            )
            for su in sa_users:
                deps = {
                    "assignments": session.query(FacultyAssignment).filter(FacultyAssignment.faculty_id == su.user_id).count(),
                    "uploads": session.query(Upload).filter(Upload.faculty_id == su.user_id).count(),
                    "training_history": session.query(TrainingHistory).filter(TrainingHistory.trained_by_user_id == su.user_id).count(),
                    "predictions": session.query(Prediction).filter(Prediction.created_by_user_id == su.user_id).count(),
                    "interventions": session.query(Intervention).filter(Intervention.faculty_id == su.user_id).count(),
                }
                if any(v > 0 for v in deps.values()):
                    skipped_sa.append(su.username)
                    logs.append(f"Kept super_admin '{su.username}' (id={su.user_id}) active due to FK dependencies: {deps}.")
                else:
                    su.status = "inactive"
                    deactivated_sa.append(su.username)
                    session.add(
                        AuditLog(
                            user_id=None,
                            college_id=active_col.college_id,
                            action="DEACTIVATE_LEGACY_SUPER_ADMIN",
                            details=f"user_id={su.user_id}, username={su.username}, reversible_status=inactive",
                            timestamp=now,
                        )
                    )
                    logs.append(f"Reversibly deactivated legacy super_admin '{su.username}' (id={su.user_id}, 0 operational FK dependencies).")

        return {
            "college_id": int(active_col.college_id),
            "college_name": active_col.college_name,
            "renamed_college": renamed_college,
            "backfilled_models": backfilled_models,
            "active_principals": int(active_principals),
            "deactivated_super_admins": deactivated_sa,
            "skipped_super_admins": skipped_sa,
            "logs": logs,
        }


def run_migrations(db_url: str | None = None):
    """
    Safely initialize or migrate the database to the multi-college relational schema
    without dropping existing users, datasets, settings, predictions, or logs.
    """
    engine = get_engine(db_url)
    is_legacy = _needs_legacy_migration(engine)

    if is_legacy:
        _migrate_legacy_sqlite(engine, db_url)
    else:
        Base.metadata.create_all(engine)

    _ensure_incremental_columns(engine)

    # Ensure existing colleges always have default threshold settings
    with get_session(db_url) as session:
        colleges = session.query(College).all()
        for c in colleges:
            ensure_default_college_settings(session, c.college_id)


def _migrate_legacy_sqlite(engine, db_url: str | None = None):
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    legacy_names = [
        "users",
        "settings",
        "datasets",
        "students",
        "predictions",
        "attendance_logs",
        "marks_logs",
        "interventions",
        "remarks",
    ]

    with engine.begin() as conn:
        for t in legacy_names:
            if t in existing_tables:
                conn.execute(text(f"ALTER TABLE {t} RENAME TO _legacy_{t}"))

    # Create fresh normalized 16+ table schema
    Base.metadata.create_all(engine)

    with get_session(db_url) as session:
        now = utcnow_str()

        # 1. Create Default College #1 for migrated records
        college = College(
            college_name="SISTec Academic Institute (Migrated)",
            college_code="SISTEC-01",
            email=None,
            address="Migrated from single-college prototype",
            status="active",
            created_at=now,
        )
        session.add(college)
        session.flush()
        cid = college.college_id

        # 2. Migrate _legacy_settings -> college_settings
        if "_legacy_settings" in {t for t in inspect(engine).get_table_names()}:
            rows = session.execute(text("SELECT key, value, updated_at FROM _legacy_settings")).fetchall()
            for r in rows:
                session.add(
                    CollegeSetting(
                        college_id=cid,
                        key=r[0],
                        value=float(r[1]),
                        updated_at=str(r[2] or now),
                    )
                )
        session.flush()
        ensure_default_college_settings(session, cid)

        # 3. Migrate _legacy_users -> users
        user_by_username: dict[str, User] = {}
        fallback_faculty_user: User | None = None
        fallback_admin_user: User | None = None

        if "_legacy_users" in {t for t in inspect(engine).get_table_names()}:
            rows = session.execute(
                text("SELECT id, username, password_hash, role, full_name FROM _legacy_users")
            ).fetchall()
            for r in rows:
                old_role = str(r[3] or "").strip().lower()
                if old_role in ("student", "parent"):
                    continue
                mapped_role = normalize_role(old_role)
                if mapped_role not in ("super_admin", "college_admin", "faculty"):
                    continue
                uname = str(r[1]).strip()
                u = User(
                    college_id=None if mapped_role == "super_admin" else cid,
                    username=uname,
                    name=str(r[4] or uname).strip(),
                    email=None,
                    password_hash=str(r[2]),
                    role=mapped_role,
                    status="active",
                    created_at=now,
                )
                session.add(u)
                session.flush()
                user_by_username[uname.lower()] = u
                if mapped_role == "faculty" and fallback_faculty_user is None:
                    fallback_faculty_user = u
                if mapped_role == "college_admin" and fallback_admin_user is None:
                    fallback_admin_user = u

        # 4. Migrate _legacy_datasets + _legacy_students -> normalized hierarchy
        upload_id_map: dict[int, tuple[int, int, int]] = {}  # old_ds_id -> (upload_id, class_id, subject_id)
        dept_cache: dict[str, Department] = {}
        course_cache: dict[tuple[int, str], Course] = {}
        class_cache: dict[tuple[int, str, str], ClassGroup] = {}
        subj_cache: dict[tuple[int, str, str], Subject] = {}

        default_session = AcademicSession(
            college_id=cid,
            session_name="2025-2026",
            start_date="2025-07-01",
            end_date="2026-06-30",
        )
        session.add(default_session)
        session.flush()

        all_tables_now = set(inspect(engine).get_table_names())
        if "_legacy_datasets" in all_tables_now:
            ds_rows = session.execute(
                text(
                    "SELECT id, dataset_name, class_name, subject, semester, uploaded_by, row_count, good_count, avg_count, risk_count, uploaded_at FROM _legacy_datasets"
                )
            ).fetchall()
            for ds in ds_rows:
                old_ds_id = int(ds[0])
                ds_name = str(ds[1] or "legacy_dataset.csv")
                cls_label = str(ds[2] or "Default Class").strip()
                subj_label = str(ds[3] or "General Subject").strip()
                sem_label = str(ds[4] or "1st Sem").strip()
                up_by = str(ds[5] or "admin").strip()
                row_cnt, good_c, avg_c, risk_c = int(ds[6] or 0), int(ds[7] or 0), int(ds[8] or 0), int(ds[9] or 0)
                up_at = str(ds[10] or now)

                dept_key = cls_label.split()[0].upper() if cls_label else "GENERAL"
                if dept_key not in dept_cache:
                    dept = Department(college_id=cid, department_name=dept_key)
                    session.add(dept)
                    session.flush()
                    dept_cache[dept_key] = dept
                dept = dept_cache[dept_key]

                c_key = (dept.department_id, cls_label)
                if c_key not in course_cache:
                    course = Course(college_id=cid, department_id=dept.department_id, course_name=cls_label)
                    session.add(course)
                    session.flush()
                    course_cache[c_key] = course
                course = course_cache[c_key]

                cl_key = (course.course_id, sem_label, "A")
                if cl_key not in class_cache:
                    cg = ClassGroup(
                        college_id=cid,
                        course_id=course.course_id,
                        semester=sem_label,
                        section="A",
                        session_id=default_session.session_id,
                        class_name=cls_label,
                    )
                    session.add(cg)
                    session.flush()
                    class_cache[cl_key] = cg
                cg = class_cache[cl_key]

                s_key = (course.course_id, sem_label, subj_label.upper())
                if s_key not in subj_cache:
                    subj = Subject(
                        college_id=cid,
                        course_id=course.course_id,
                        semester=sem_label,
                        subject_name=subj_label,
                        subject_code=subj_label[:32].upper(),
                    )
                    session.add(subj)
                    session.flush()
                    subj_cache[s_key] = subj
                subj = subj_cache[s_key]

                uploader = (
                    user_by_username.get(up_by.lower())
                    or fallback_faculty_user
                    or fallback_admin_user
                )
                if uploader is None:
                    continue

                if normalize_role(uploader.role) == "faculty":
                    existing_fa = (
                        session.query(FacultyAssignment)
                        .filter_by(
                            college_id=cid,
                            faculty_id=uploader.user_id,
                            class_id=cg.class_id,
                            subject_id=subj.subject_id,
                        )
                        .first()
                    )
                    if existing_fa is None:
                        session.add(
                            FacultyAssignment(
                                college_id=cid,
                                faculty_id=uploader.user_id,
                                class_id=cg.class_id,
                                subject_id=subj.subject_id,
                            )
                        )

                ext = ds_name.rsplit(".", 1)[-1].lower() if "." in ds_name else "csv"
                up = Upload(
                    upload_id=old_ds_id,
                    college_id=cid,
                    faculty_id=uploader.user_id,
                    class_id=cg.class_id,
                    subject_id=subj.subject_id,
                    session_id=default_session.session_id,
                    file_name=ds_name,
                    file_type=ext,
                    upload_status="processed",
                    row_count=row_cnt,
                    good_count=good_c,
                    avg_count=avg_c,
                    risk_count=risk_c,
                    uploaded_at=up_at,
                )
                session.add(up)
                session.flush()
                upload_id_map[old_ds_id] = (up.upload_id, cg.class_id, subj.subject_id)

        migrated_records = 0
        if "_legacy_students" in all_tables_now:
            st_rows = session.execute(
                text(
                    "SELECT dataset_id, student_id, attendance, internal_1, internal_2, assignment, practical, exam_marks, overall_score, category, main_reason, recovery_plan, updated_at FROM _legacy_students"
                )
            ).fetchall()
            student_cache: dict[tuple[int, str], Student] = {}
            for sr in st_rows:
                old_ds_id = int(sr[0])
                if old_ds_id not in upload_id_map:
                    continue
                up_id, cl_id, sb_id = upload_id_map[old_ds_id]
                s_code = anonymize_student_code(str(sr[1]))
                st_key = (cl_id, s_code)
                if st_key not in student_cache:
                    st_obj = (
                        session.query(Student)
                        .filter_by(college_id=cid, class_id=cl_id, student_code=s_code)
                        .first()
                    )
                    if st_obj is None:
                        st_obj = Student(
                            college_id=cid,
                            class_id=cl_id,
                            student_code=s_code,
                            student_name=s_code,
                            status="active",
                        )
                        session.add(st_obj)
                        session.flush()
                    student_cache[st_key] = st_obj
                st_obj = student_cache[st_key]

                i1 = float(sr[3] or 0.0)
                i2 = float(sr[4] or 0.0)
                session.add(
                    AcademicRecord(
                        college_id=cid,
                        upload_id=up_id,
                        student_id=st_obj.student_id,
                        subject_id=sb_id,
                        attendance=float(sr[2] or 0.0),
                        internal_marks=round(i1 + i2, 1),
                        internal_1=i1,
                        internal_2=i2,
                        assignment_marks=float(sr[5] or 0.0),
                        practical_marks=float(sr[6] or 0.0),
                        previous_performance=None,
                        previous_backlogs=0,
                        exam_marks=float(sr[7] or 0.0),
                        overall_score=float(sr[8] or 0.0),
                        category=str(sr[9] or "Average"),
                        main_reason=str(sr[10] or ""),
                        recovery_plan=str(sr[11] or ""),
                        updated_at=str(sr[12] or now),
                    )
                )
                migrated_records += 1

        # 5. Migrate _legacy_predictions
        if "_legacy_predictions" in all_tables_now:
            pr_rows = session.execute(
                text(
                    "SELECT student_id, attendance, internal_1, internal_2, assignment, practical, exam_marks, overall_score, predicted_final_marks, category, ml_category, confidence, main_reason, created_by, created_at FROM _legacy_predictions"
                )
            ).fetchall()
            for pr in pr_rows:
                c_by = str(pr[13] or "admin")
                u_ref = user_by_username.get(c_by.lower())
                session.add(
                    Prediction(
                        college_id=cid,
                        record_id=None,
                        model_id=None,
                        student_code=anonymize_student_code(str(pr[0])),
                        attendance=float(pr[1] or 0.0),
                        internal_1=float(pr[2] or 0.0),
                        internal_2=float(pr[3] or 0.0),
                        assignment=float(pr[4] or 0.0),
                        practical=float(pr[5] or 0.0),
                        exam_marks=float(pr[6] or 0.0),
                        overall_score=float(pr[7] or 0.0),
                        predicted_final_marks=float(pr[8] or 0.0),
                        predicted_category=str(pr[9] or "Average"),
                        ml_category=str(pr[10] or "Average"),
                        confidence=float(pr[11] or 0.0),
                        prediction_probabilities="{}",
                        main_reason=str(pr[12] or ""),
                        created_by=c_by,
                        created_by_user_id=u_ref.user_id if u_ref else None,
                        created_at=str(pr[14] or now),
                    )
                )

        # 6. Migrate _legacy_attendance_logs, _legacy_marks_logs, _legacy_interventions
        if "_legacy_attendance_logs" in all_tables_now:
            for al in session.execute(
                text("SELECT dataset_id, student_id, attendance_date, status, marked_by, created_at FROM _legacy_attendance_logs")
            ).fetchall():
                if int(al[0]) in upload_id_map:
                    session.add(
                        AttendanceLog(
                            college_id=cid,
                            dataset_id=upload_id_map[int(al[0])][0],
                            student_id=anonymize_student_code(str(al[1])),
                            attendance_date=str(al[2]),
                            status=str(al[3]),
                            marked_by=str(al[4]),
                            created_at=str(al[5] or now),
                        )
                    )

        if "_legacy_marks_logs" in all_tables_now:
            for ml in session.execute(
                text("SELECT dataset_id, student_id, assessment_type, score, max_score, updated_by, created_at FROM _legacy_marks_logs")
            ).fetchall():
                if int(ml[0]) in upload_id_map:
                    session.add(
                        MarksLog(
                            college_id=cid,
                            dataset_id=upload_id_map[int(ml[0])][0],
                            student_id=anonymize_student_code(str(ml[1])),
                            assessment_type=str(ml[2]),
                            score=float(ml[3]),
                            max_score=float(ml[4]),
                            updated_by=str(ml[5]),
                            created_at=str(ml[6] or now),
                        )
                    )

        if "_legacy_interventions" in all_tables_now:
            for iv in session.execute(
                text("SELECT dataset_id, student_id, subject, faculty_name, action_plan, status, baseline_overall, latest_overall, created_at, updated_at FROM _legacy_interventions")
            ).fetchall():
                ds_ref = upload_id_map[int(iv[0])][0] if iv[0] and int(iv[0]) in upload_id_map else None
                session.add(
                    Intervention(
                        college_id=cid,
                        dataset_id=ds_ref,
                        student_id=anonymize_student_code(str(iv[1])),
                        subject=str(iv[2]),
                        faculty_name=str(iv[3]),
                        action_plan=str(iv[4]),
                        status=str(iv[5]),
                        baseline_overall=float(iv[6]),
                        latest_overall=float(iv[7]),
                        created_at=str(iv[8] or now),
                        updated_at=str(iv[9] or now),
                    )
                )

        session.add(
            AuditLog(
                user_id=None,
                college_id=cid,
                action="MIGRATE_PHASE2_MULTI_COLLEGE",
                details=f"Migrated {len(user_by_username)} users, {len(upload_id_map)} uploads, {migrated_records} academic records.",
                timestamp=now,
            )
        )

    # Clean up temporary _legacy_* tables now that normalized tables hold all data
    with engine.begin() as conn:
        for t in legacy_names:
            legacy_tbl = f"_legacy_{t}"
            if legacy_tbl in set(inspect(engine).get_table_names()):
                conn.execute(text(f"DROP TABLE {legacy_tbl}"))


def audit_legacy_student_anonymization(db_url: str | None = None) -> dict:
    """
    Non-destructive audit of student identifier formats across all tables.
    Never modifies, overwrites, or deletes existing student codes or historical relationships.
    """
    import re as _re

    new_re = _re.compile(r"^S-[0-9A-F]{32}$")
    legacy_re = _re.compile(r"^S-[0-9A-F]{4}(?:-[A-Z0-9]+)?$")
    engine = get_engine(db_url)
    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())

    checks = [
        ("students", "student_code"),
        ("ml_training_records", "student_identifier_hash"),
        ("predictions", "student_code"),
        ("attendance_logs", "student_id"),
        ("marks_logs", "student_id"),
        ("interventions", "student_id"),
    ]
    per_table = {}
    legacy_total = 0
    modern_total = 0
    with engine.connect() as conn:
        for tbl, col in checks:
            if tbl not in existing_tables:
                continue
            vals = [str(r[0] or "").strip() for r in conn.execute(text(f"SELECT {col} FROM {tbl}")).fetchall()]
            leg = sum(1 for v in vals if legacy_re.match(v))
            mod = sum(1 for v in vals if new_re.match(v))
            legacy_total += leg
            modern_total += mod
            per_table[f"{tbl}.{col}"] = {
                "total": len(vals),
                "modern_hmac_128bit": mod,
                "legacy_16bit": leg,
                "other": len(vals) - leg - mod,
            }

    return {
        "migration_status": "clean" if legacy_total == 0 else "legacy_preserved_read_only",
        "legacy_16bit_rows": legacy_total,
        "modern_128bit_rows": modern_total,
        "tables": per_table,
        "guidance": (
            "Zero legacy 16-bit student codes exist; all new ingests use keyed HMAC-SHA-256 (128-bit)."
            if legacy_total == 0
            else "Legacy S-XXXX codes detected and preserved untouched to avoid breaking historical links; "
                 "new source re-ingests generate collision-resistant HMAC-SHA-256-128 IDs."
        ),
    }
