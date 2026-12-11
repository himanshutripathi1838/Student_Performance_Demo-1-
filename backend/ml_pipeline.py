from datetime import datetime
import io
import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sqlalchemy import func, select
from xgboost import XGBClassifier

from config import MODELS_DIR
from backend.db import get_session
from backend import ml_validation
from backend.models import (
    AcademicRecord,
    AcademicSession,
    ActualResult,
    College,
    Department,
    FacultyAssignment,
    MLAlgorithmEvaluation,
    MLModelRegistry,
    MLTrainingDataset,
    MLTrainingRecord,
    ModelActivationHistory,
    Student,
    Subject,
    TrainingHistory,
    Upload,
    utcnow_str,
)
from backend.repositories import get_college_thresholds
from backend.security import (
    AuthContext,
    anonymize_student_code,
    enforce_college_scope,
    enforce_faculty_assignment,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
)

# Strict Pre-Exam Feature Set (Final exam marks of current period are EXCLUDED)
PRE_EXAM_FEATURE_COLS = [
    "attendance",
    "internal_marks",
    "assignment_marks",
    "practical_marks",
    "previous_performance",
    "previous_backlogs",
]

PRE_EXAM_DISPLAY_NAMES = {
    "attendance": "Attendance (%)",
    "internal_marks": "Internal Marks (out of 70)",
    "assignment_marks": "Assignment Marks (out of 10)",
    "practical_marks": "Practical Marks (out of 50)",
    "previous_performance": "Previous Semester Performance (%)",
    "previous_backlogs": "Previous Backlogs",
}

CLASS_MAP = {"At Risk": 0, "Average": 1, "Good": 2}
INV_CLASS_MAP = {0: "At Risk", 1: "Average", 2: "Good"}
VALID_LABELS = ("Good", "Average", "At Risk")


def get_labelling_policy_statement(thresholds: dict | None = None) -> str:
    th = thresholds or {"risk_att": 60.0, "risk_score": 50.0, "good_att": 75.0, "good_score": 75.0}
    return (
        f"Academic Labelling Policy: At Risk if Attendance < {th['risk_att']:g}% OR Final/Overall Score < {th['risk_score']:g}%; "
        f"Good if Attendance >= {th['good_att']:g}% AND Final/Overall Score >= {th['good_score']:g}%; Average otherwise."
    )


def derive_policy_label(attendance: float, final_marks: float, thresholds: dict) -> str:
    if attendance < thresholds["risk_att"] or final_marks < thresholds["risk_score"]:
        return "At Risk"
    if attendance >= thresholds["good_att"] and final_marks >= thresholds["good_score"]:
        return "Good"
    return "Average"


def generate_historical_template_df() -> pd.DataFrame:
    """Illustrative sample historical labelled dataset (pre-exam inputs + verified final outcomes)."""
    return ml_validation.generate_historical_template_df()


def get_historical_template_bytes(fmt: str = "csv") -> bytes:
    return ml_validation.get_historical_training_template_bytes(fmt=fmt)


def get_faculty_ml_scope_options(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    """
    Return authorized department, academic session, and subject scope options for Faculty ML workflows.
    HOD receives department-scoped options; Principal receives college-wide read-only reference options.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        fa_stmt = select(FacultyAssignment).where(FacultyAssignment.college_id == cid)
        if role == "faculty":
            fa_stmt = fa_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))
        assigns = session.execute(fa_stmt).scalars().all()

        from backend.models import ClassGroup, Course

        dept_map: dict[int, dict] = {}
        sess_map: dict[int, dict] = {}
        subj_map: dict[int, dict] = {}
        assignment_rows: list[dict] = []

        for fa in assigns:
            cg = session.get(ClassGroup, int(fa.class_id))
            subj = session.get(Subject, int(fa.subject_id))
            if cg is None or subj is None:
                continue
            crs = session.get(Course, int(cg.course_id))
            dept = session.get(Department, int(crs.department_id)) if crs else None
            sess = session.get(AcademicSession, int(cg.session_id))
            if role == "hod" and dept and int(dept.department_id) != int(actor.department_id):
                continue
            if dept:
                dept_map[int(dept.department_id)] = {
                    "department_id": int(dept.department_id),
                    "department_name": dept.department_name,
                    "department_code": dept.department_code,
                }
            if sess:
                sess_map[int(sess.session_id)] = {
                    "session_id": int(sess.session_id),
                    "session_name": sess.session_name,
                    "academic_year": getattr(sess, "academic_year", None) or sess.session_name,
                    "is_current": bool(getattr(sess, "is_current", False)),
                }
            subj_map[int(subj.subject_id)] = {
                "subject_id": int(subj.subject_id),
                "subject_name": subj.subject_name,
                "subject_code": subj.subject_code,
                "semester": subj.semester,
                "department_id": int(dept.department_id) if dept else None,
            }
            assignment_rows.append({
                "assignment_id": int(fa.assignment_id),
                "department_id": int(dept.department_id) if dept else None,
                "department_name": dept.department_name if dept else "",
                "session_id": int(sess.session_id) if sess else None,
                "session_name": sess.session_name if sess else "",
                "academic_year": (getattr(sess, "academic_year", None) or sess.session_name) if sess else "",
                "class_id": int(cg.class_id),
                "class_name": cg.class_name,
                "semester": cg.semester,
                "subject_id": int(subj.subject_id),
                "subject_name": subj.subject_name,
                "subject_code": subj.subject_code,
            })

        for extra_s in session.execute(select(AcademicSession).where(AcademicSession.college_id == cid)).scalars().all():
            if int(extra_s.session_id) not in sess_map:
                sess_map[int(extra_s.session_id)] = {
                    "session_id": int(extra_s.session_id),
                    "session_name": extra_s.session_name,
                    "academic_year": getattr(extra_s, "academic_year", None) or extra_s.session_name,
                    "is_current": bool(getattr(extra_s, "is_current", False)),
                }

        return {
            "departments": sorted(dept_map.values(), key=lambda x: x["department_name"]),
            "sessions": sorted(sess_map.values(), key=lambda x: (not x["is_current"], x["session_name"]), reverse=False),
            "subjects": sorted(subj_map.values(), key=lambda x: x["subject_name"]),
            "assignments": assignment_rows,
        }


def ingest_historical_labelled_dataset(
    auth_ctx: AuthContext,
    file_name: str,
    raw_df: pd.DataFrame,
    dataset_label: str = "",
    department_id: int | None = None,
    session_id: int | None = None,
    subject_id: int | None = None,
    semester: str | None = None,
    academic_year: str | None = None,
    scale_config: dict | None = None,
    source_type: str = "historical_upload",
    file_bytes: bytes | None = None,
    col_map: dict | None = None,
    db_url: str | None = None,
) -> dict:
    """
    Validate and store an isolated historical labelled cohort strictly inside
    `ml_training_datasets` and `ml_training_records` (never mixing with operational
    students/classes/uploads and never fabricating placeholder Final_Marks).
    Authorized for Faculty ONLY within their assigned academic scope.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded historical dataset is empty.")

    from backend.models import ClassGroup, Course

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        cid = int(actor.college_id)

        assigns = session.execute(
            select(FacultyAssignment).where(
                FacultyAssignment.college_id == cid,
                FacultyAssignment.faculty_id == int(actor.user_id),
            )
        ).scalars().all()

        assigned_dept_ids: set[int] = set()
        assigned_subj_ids: set[int] = set()
        default_dept_id: int | None = int(actor.department_id) if actor.department_id is not None else None
        default_sess_id: int | None = None
        default_subj_id: int | None = None

        for fa in assigns:
            cg = session.get(ClassGroup, int(fa.class_id))
            subj = session.get(Subject, int(fa.subject_id))
            if cg:
                crs = session.get(Course, int(cg.course_id))
                if crs:
                    assigned_dept_ids.add(int(crs.department_id))
                    if default_dept_id is None:
                        default_dept_id = int(crs.department_id)
                if default_sess_id is None:
                    default_sess_id = int(cg.session_id)
            if subj:
                assigned_subj_ids.add(int(subj.subject_id))
                if default_subj_id is None:
                    default_subj_id = int(subj.subject_id)

        eff_dept_id = int(department_id) if department_id is not None else default_dept_id
        eff_subj_id = int(subject_id) if subject_id is not None else default_subj_id
        eff_sess_id = int(session_id) if session_id is not None else default_sess_id

        if department_id is not None:
            dept_obj = session.get(Department, int(department_id))
            if dept_obj is None or int(dept_obj.college_id) != cid:
                raise PermissionError("Target department does not belong to your institution.")
            if assigned_dept_ids and int(department_id) not in assigned_dept_ids:
                raise PermissionError("Access denied: you are not assigned to this department.")
            if not assigned_dept_ids and actor.department_id is not None and int(actor.department_id) != int(department_id):
                raise PermissionError("Access denied: cross-department ML dataset upload is forbidden.")

        if subject_id is not None:
            subj_obj = session.get(Subject, int(subject_id))
            if subj_obj is None or int(subj_obj.college_id) != cid:
                raise PermissionError("Target subject does not belong to your institution.")
            if assigned_subj_ids and int(subject_id) not in assigned_subj_ids:
                raise PermissionError("Access denied: you are not assigned to teach this subject.")

        if eff_sess_id is not None:
            sess_obj = session.get(AcademicSession, int(eff_sess_id))
            if sess_obj is None or int(sess_obj.college_id) != cid:
                raise PermissionError("Target academic session does not belong to your institution.")
        else:
            sess_obj = session.execute(
                select(AcademicSession)
                .where(AcademicSession.college_id == cid)
                .order_by(AcademicSession.is_current.desc(), AcademicSession.session_id.desc())
            ).scalars().first()
            eff_sess_id = int(sess_obj.session_id) if sess_obj else None

        dept_name = ""
        dept_code = ""
        if eff_dept_id is not None:
            d_obj = session.get(Department, int(eff_dept_id))
            if d_obj:
                dept_name = d_obj.department_name
                dept_code = d_obj.department_code or ""
        subj_name = ""
        subj_code = ""
        sem_name = str(semester or "").strip()
        if eff_subj_id is not None:
            s_obj = session.get(Subject, int(eff_subj_id))
            if s_obj:
                subj_name = s_obj.subject_name
                subj_code = s_obj.subject_code
                if not sem_name:
                    sem_name = str(s_obj.semester or "")
        sess_name = sess_obj.session_name if sess_obj else ""
        acad_yr = str(academic_year or "").strip() or (
            getattr(sess_obj, "academic_year", None) or sess_name if sess_obj else ""
        )

        existing_file_hashes = {
            r for r in session.execute(
                select(MLTrainingDataset.file_hash).where(
                    MLTrainingDataset.college_id == cid,
                    MLTrainingDataset.is_active == True,
                )
            ).scalars().all()
        }
        existing_row_hashes = {
            r for r in session.execute(
                select(MLTrainingRecord.row_hash).where(MLTrainingRecord.college_id == cid)
            ).scalars().all()
        }

    thresholds = get_college_thresholds(college_id=cid, db_url=db_url)
    expected_ctx = {
        "department_name": dept_name if department_id is not None else "",
        "department_code": dept_code if department_id is not None else "",
        "subject_name": subj_name if subject_id is not None else "",
        "subject_code": subj_code if subject_id is not None else "",
        "academic_session": sess_name if session_id is not None else "",
        "semester": str(semester or "").strip(),
        "academic_year": acad_yr,
    }
    f_hash = ml_validation.compute_file_hash(file_bytes=file_bytes, df=raw_df)
    val_res = ml_validation.validate_historical_dataset(
        raw_df=raw_df,
        col_map=col_map,
        thresholds=thresholds,
        scale_config=scale_config,
        expected_context=expected_ctx,
        existing_row_hashes=existing_row_hashes,
        existing_file_hashes=existing_file_hashes,
        file_hash=f_hash,
        file_name=file_name,
    )
    eff_source_type = (
        "synthetic_demo"
        if (str(source_type or "").strip() == "synthetic_demo" or val_res.get("is_synthetic_detected"))
        else (source_type or "historical_upload")
    )

    if not val_res["is_valid"]:
        return {
            "saved": False,
            "dataset_id": None,
            "upload_id": None,
            "dataset_version": None,
            "valid_count": int(len(val_res["valid_df"])),
            "validation_status": "failed",
            "blocking_errors": val_res["blocking_errors"],
            "warnings": val_res["warnings"],
            "leakage_columns": val_res["leakage_columns"],
            "errors_df": val_res["errors_df"],
            "eda": val_res["eda"],
            "scale_config": val_res["scale_config"],
            "file_hash": f_hash,
        }

    now = utcnow_str()
    clean_tag = (dataset_label or "").strip() or str(file_name).strip()
    valid_df = val_res["valid_df"]
    eda = val_res["eda"]
    g_c = int(eda["class_counts"].get("Good", 0))
    a_c = int(eda["class_counts"].get("Average", 0))
    r_c = int(eda["class_counts"].get("At Risk", 0))

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])

        max_ver = session.execute(
            select(func.max(MLTrainingDataset.dataset_version)).where(
                MLTrainingDataset.college_id == cid,
                MLTrainingDataset.dataset_name == clean_tag,
            )
        ).scalar_one_or_none()
        next_ver = int(max_ver or 0) + 1

        ds_obj = MLTrainingDataset(
            college_id=cid,
            department_id=eff_dept_id,
            session_id=eff_sess_id,
            subject_id=eff_subj_id,
            uploaded_by_user_id=actor.user_id,
            dataset_name=clean_tag,
            dataset_version=next_ver,
            file_name=file_name,
            file_hash=f_hash,
            source_type=eff_source_type,
            academic_year=acad_yr,
            academic_session=sess_name,
            department_name=dept_name,
            semester=sem_name,
            subject_name=subj_name,
            row_count=int(eda["total_rows"]),
            valid_row_count=int(len(valid_df)),
            duplicate_row_count=int(eda["duplicate_rows"]),
            missing_summary_json=json.dumps(eda["missing_summary"]),
            class_distribution_json=json.dumps(eda["class_counts"]),
            scale_config_json=json.dumps(val_res["scale_config"]),
            validation_status=val_res["validation_status"],
            validation_warnings_json=json.dumps(val_res["warnings"]),
            eda_summary_json=json.dumps(eda),
            is_active=True,
            uploaded_at=now,
        )
        session.add(ds_obj)
        session.flush()

        for _, vr in valid_df.iterrows():
            fin_val = None if pd.isna(vr["final_marks"]) else float(vr["final_marks"])
            qz_val = None if pd.isna(vr["quiz_marks"]) else float(vr["quiz_marks"])
            pp_val = None if pd.isna(vr["previous_performance"]) else float(vr["previous_performance"])
            session.add(
                MLTrainingRecord(
                    dataset_id=ds_obj.dataset_id,
                    college_id=cid,
                    department_id=eff_dept_id,
                    session_id=eff_sess_id,
                    subject_id=eff_subj_id,
                    student_identifier_hash=str(vr["student_identifier_hash"]),
                    academic_year=str(vr["academic_year"] or acad_yr),
                    academic_session=str(vr["academic_session"] or sess_name),
                    department_name=str(vr["department_name"] or dept_name),
                    semester=str(vr["semester"] or sem_name),
                    subject_name=str(vr["subject_name"] or subj_name),
                    attendance=float(vr["attendance"]),
                    internal_1=float(vr["internal_1"]),
                    internal_2=float(vr["internal_2"]),
                    internal_marks=float(vr["internal_1"]) + float(vr["internal_2"]),
                    assignment_marks=float(vr["assignment_marks"]),
                    quiz_marks=qz_val,
                    practical_marks=float(vr["practical_marks"]),
                    previous_performance=pp_val,
                    previous_backlogs=int(vr["previous_backlogs"]),
                    final_marks=fin_val,
                    performance_label=str(vr["performance_label"]),
                    row_hash=str(vr["row_hash"]),
                    created_at=now,
                )
            )

        log_audit(
            session,
            actor.user_id,
            cid,
            "INGEST_HISTORICAL_TRAINING_DATA",
            f"dataset_id={ds_obj.dataset_id}, v={next_ver}, label={clean_tag}, source={eff_source_type}, rows={len(valid_df)}",
        )
        return {
            "saved": True,
            "dataset_id": int(ds_obj.dataset_id),
            "upload_id": int(ds_obj.dataset_id),
            "dataset_version": next_ver,
            "source_type": eff_source_type,
            "is_synthetic_detected": bool(eff_source_type == "synthetic_demo"),
            "synthetic_reasons": list(val_res.get("synthetic_reasons") or []),
            "valid_count": int(len(valid_df)),
            "good_count": g_c,
            "avg_count": a_c,
            "risk_count": r_c,
            "validation_status": val_res["validation_status"],
            "ready_for_training": val_res["ready_for_training"],
            "blocking_errors": [],
            "warnings": val_res["warnings"],
            "errors_df": pd.DataFrame(),
            "eda": eda,
            "scale_config": val_res["scale_config"],
            "file_hash": f_hash,
        }


def list_ml_training_datasets_df(
    auth_ctx: AuthContext,
    include_inactive: bool = False,
    db_url: str | None = None,
) -> pd.DataFrame:
    """List isolated historical ML training datasets respecting institutional/department/faculty scope."""
    from backend.models import User

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = (
            select(
                MLTrainingDataset.dataset_id,
                MLTrainingDataset.dataset_name,
                MLTrainingDataset.dataset_version,
                MLTrainingDataset.file_name,
                MLTrainingDataset.source_type,
                MLTrainingDataset.department_id,
                MLTrainingDataset.department_name,
                MLTrainingDataset.session_id,
                MLTrainingDataset.academic_session,
                MLTrainingDataset.academic_year,
                MLTrainingDataset.subject_id,
                MLTrainingDataset.subject_name,
                MLTrainingDataset.semester,
                MLTrainingDataset.row_count,
                MLTrainingDataset.valid_row_count,
                MLTrainingDataset.duplicate_row_count,
                MLTrainingDataset.validation_status,
                MLTrainingDataset.class_distribution_json,
                MLTrainingDataset.provenance_confirmed,
                MLTrainingDataset.provenance_confirmed_at,
                MLTrainingDataset.provenance_notes,
                MLTrainingDataset.is_active,
                MLTrainingDataset.uploaded_at,
                MLTrainingDataset.uploaded_by_user_id,
                User.name.label("uploaded_by_name"),
            )
            .outerjoin(User, User.user_id == MLTrainingDataset.uploaded_by_user_id)
            .where(MLTrainingDataset.college_id == cid)
            .order_by(MLTrainingDataset.dataset_id.desc())
        )
        if not include_inactive:
            stmt = stmt.where(MLTrainingDataset.is_active == True)
        if role == "hod":
            stmt = stmt.where(MLTrainingDataset.department_id == int(actor.department_id))
        elif role == "faculty":
            stmt = stmt.where(MLTrainingDataset.uploaded_by_user_id == int(actor.user_id))

        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def get_ml_training_dataset_details(
    auth_ctx: AuthContext,
    dataset_id: int,
    preview_limit: int = 200,
    db_url: str | None = None,
) -> dict:
    """Fetch stored metadata, EDA JSON, warnings, and bounded preview records for a historical dataset."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        ds = session.get(MLTrainingDataset, int(dataset_id))
        if ds is None:
            raise ValueError("Historical dataset not found.")
        enforce_college_scope(actor, ds.college_id)
        role = normalize_role(actor.role)
        if role == "hod" and ds.department_id is not None and int(ds.department_id) != int(actor.department_id):
            raise PermissionError("Access denied: dataset belongs to a different department.")
        if role == "faculty" and ds.uploaded_by_user_id != actor.user_id:
            raise PermissionError("Access denied: dataset belongs to another faculty member.")

        rec_stmt = (
            select(
                MLTrainingRecord.student_identifier_hash.label("student_id"),
                MLTrainingRecord.academic_year,
                MLTrainingRecord.academic_session,
                MLTrainingRecord.department_name,
                MLTrainingRecord.semester,
                MLTrainingRecord.subject_name,
                MLTrainingRecord.attendance,
                MLTrainingRecord.internal_1,
                MLTrainingRecord.internal_2,
                MLTrainingRecord.assignment_marks,
                MLTrainingRecord.quiz_marks,
                MLTrainingRecord.practical_marks,
                MLTrainingRecord.previous_performance,
                MLTrainingRecord.previous_backlogs,
                MLTrainingRecord.final_marks,
                MLTrainingRecord.performance_label,
            )
            .where(MLTrainingRecord.dataset_id == ds.dataset_id)
            .order_by(MLTrainingRecord.training_record_id)
            .limit(int(preview_limit))
        )
        records_df = pd.DataFrame([dict(r) for r in session.execute(rec_stmt).mappings().all()])
        return {
            "dataset_id": int(ds.dataset_id),
            "dataset_name": ds.dataset_name,
            "dataset_version": int(ds.dataset_version),
            "file_name": ds.file_name,
            "file_hash": ds.file_hash,
            "source_type": ds.source_type,
            "department_id": ds.department_id,
            "department_name": ds.department_name,
            "session_id": ds.session_id,
            "academic_session": ds.academic_session,
            "academic_year": ds.academic_year,
            "subject_id": ds.subject_id,
            "subject_name": ds.subject_name,
            "semester": ds.semester,
            "row_count": int(ds.row_count),
            "valid_row_count": int(ds.valid_row_count),
            "duplicate_row_count": int(ds.duplicate_row_count),
            "validation_status": ds.validation_status,
            "provenance_confirmed": bool(getattr(ds, "provenance_confirmed", False)),
            "provenance_confirmed_at": getattr(ds, "provenance_confirmed_at", None),
            "provenance_notes": getattr(ds, "provenance_notes", ""),
            "is_active": bool(ds.is_active),
            "uploaded_at": ds.uploaded_at,
            "eda": json.loads(ds.eda_summary_json or "{}"),
            "scale_config": json.loads(ds.scale_config_json or "{}"),
            "class_distribution": json.loads(ds.class_distribution_json or "{}"),
            "warnings": json.loads(ds.validation_warnings_json or "[]"),
            "preview_df": records_df,
        }


def set_ml_training_dataset_active(
    auth_ctx: AuthContext,
    dataset_id: int,
    is_active: bool,
    db_url: str | None = None,
) -> None:
    """Reversibly activate or archive an isolated historical training dataset (Faculty owner only)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        ds = session.get(MLTrainingDataset, int(dataset_id))
        if ds is None:
            raise ValueError("Historical dataset not found.")
        enforce_college_scope(actor, ds.college_id)
        if ds.uploaded_by_user_id != actor.user_id:
            raise PermissionError("Access denied: you can only archive or restore your own historical datasets.")
        ds.is_active = bool(is_active)
        log_audit(
            session,
            actor.user_id,
            ds.college_id,
            "UPDATE_ML_DATASET_STATUS",
            f"dataset_id={ds.dataset_id}, is_active={bool(is_active)}",
        )


def confirm_dataset_provenance(
    auth_ctx: AuthContext,
    dataset_id: int,
    confirmed: bool = True,
    notes: str = "",
    db_url: str | None = None,
) -> dict:
    """
    Require authorized Faculty confirmation of genuine institutional provenance
    before a historical dataset's models become eligible for production activation.
    Synthetic demonstration datasets are permanently blocked from provenance confirmation.
    """
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        ds = session.get(MLTrainingDataset, int(dataset_id))
        if ds is None:
            raise ValueError("Historical dataset not found.")
        enforce_college_scope(actor, ds.college_id)
        if ds.uploaded_by_user_id != actor.user_id:
            raise PermissionError("Access denied: you can only confirm provenance for your own uploaded datasets.")
        if str(ds.source_type or "").strip() == "synthetic_demo":
            raise PermissionError(
                "Blocked: Synthetic/demonstration datasets can never be confirmed as genuine institutional provenance."
            )
        ds.provenance_confirmed = bool(confirmed)
        ds.provenance_confirmed_by = actor.user_id if confirmed else None
        ds.provenance_confirmed_at = now if confirmed else None
        ds.provenance_notes = str(notes or "").strip()
        log_audit(
            session,
            actor.user_id,
            ds.college_id,
            "CONFIRM_ML_DATASET_PROVENANCE",
            f"dataset_id={ds.dataset_id}, confirmed={bool(confirmed)}",
        )
        return {
            "dataset_id": int(ds.dataset_id),
            "provenance_confirmed": bool(ds.provenance_confirmed),
            "provenance_confirmed_at": ds.provenance_confirmed_at,
        }


def record_actual_result_for_record(
    auth_ctx: AuthContext,
    record_id: int,
    final_marks: float,
    performance_label: str | None = None,
    db_url: str | None = None,
) -> dict:
    """Validate and record actual exam result for an existing assigned class record."""
    if not (0.0 <= float(final_marks) <= 100.0):
        raise ValueError("Final marks must be between 0 and 100.")
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        rec = session.get(AcademicRecord, int(record_id))
        if not rec:
            raise ValueError("Academic record not found.")
        enforce_college_scope(actor, rec.college_id)
        stu = session.get(Student, int(rec.student_id))
        if stu is None:
            raise ValueError("Student linked to record not found.")
        enforce_faculty_assignment(session, actor, stu.class_id, rec.subject_id)

        thresholds = get_college_thresholds(college_id=rec.college_id, db_url=db_url)
        lbl = performance_label if performance_label in VALID_LABELS else derive_policy_label(rec.attendance, float(final_marks), thresholds)

        existing = session.execute(select(ActualResult).where(ActualResult.record_id == rec.record_id)).scalar_one_or_none()
        if existing:
            existing.final_marks = float(final_marks)
            existing.performance_label = lbl
            existing.recorded_at = now
        else:
            session.add(
                ActualResult(
                    college_id=rec.college_id,
                    record_id=rec.record_id,
                    final_marks=float(final_marks),
                    performance_label=lbl,
                    recorded_at=now,
                )
            )
        log_audit(session, actor.user_id, rec.college_id, "RECORD_ACTUAL_RESULT", f"record_id={rec.record_id}, label={lbl}, marks={final_marks}")
        return {"record_id": rec.record_id, "final_marks": float(final_marks), "performance_label": lbl}


def get_historical_training_dataframe(
    college_id: int | None = None,
    dataset_id: int | None = None,
    department_id: int | None = None,
    session_id: int | None = None,
    subject_id: int | None = None,
    db_url: str | None = None,
) -> pd.DataFrame:
    """Fetch isolated historical training records from ml_training_records + verified actual_results."""
    with get_session(db_url) as session:
        ml_stmt = (
            select(
                MLTrainingRecord.training_record_id.label("record_id"),
                MLTrainingRecord.college_id,
                MLTrainingRecord.dataset_id.label("upload_id"),
                MLTrainingRecord.student_identifier_hash,
                MLTrainingRecord.academic_year,
                MLTrainingRecord.academic_session,
                MLTrainingRecord.attendance,
                MLTrainingRecord.internal_1,
                MLTrainingRecord.internal_2,
                MLTrainingRecord.internal_marks,
                MLTrainingRecord.assignment_marks,
                MLTrainingRecord.quiz_marks,
                MLTrainingRecord.practical_marks,
                MLTrainingRecord.previous_performance,
                MLTrainingRecord.previous_backlogs,
                MLTrainingRecord.final_marks,
                MLTrainingRecord.performance_label,
                MLTrainingRecord.department_name,
                MLTrainingRecord.semester,
                MLTrainingRecord.subject_name,
                MLTrainingDataset.file_name,
                MLTrainingDataset.source_type,
                MLTrainingDataset.dataset_version,
            )
            .join(MLTrainingDataset, MLTrainingDataset.dataset_id == MLTrainingRecord.dataset_id)
            .where(MLTrainingDataset.is_active == True)
        )
        if college_id is not None:
            ml_stmt = ml_stmt.where(MLTrainingRecord.college_id == int(college_id))
        if dataset_id is not None:
            ml_stmt = ml_stmt.where(MLTrainingRecord.dataset_id == int(dataset_id))
        if department_id is not None:
            ml_stmt = ml_stmt.where(MLTrainingRecord.department_id == int(department_id))
        if session_id is not None:
            ml_stmt = ml_stmt.where(MLTrainingRecord.session_id == int(session_id))
        if subject_id is not None:
            ml_stmt = ml_stmt.where(MLTrainingRecord.subject_id == int(subject_id))

        ml_rows = [dict(r) for r in session.execute(ml_stmt).mappings().all()]

        act_rows: list[dict] = []
        if dataset_id is None:
            act_stmt = (
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.college_id,
                    AcademicRecord.upload_id,
                    AcademicRecord.attendance,
                    AcademicRecord.internal_1,
                    AcademicRecord.internal_2,
                    AcademicRecord.internal_marks,
                    AcademicRecord.assignment_marks,
                    AcademicRecord.practical_marks,
                    AcademicRecord.previous_performance,
                    AcademicRecord.previous_backlogs,
                    ActualResult.final_marks,
                    ActualResult.performance_label,
                    Upload.file_name,
                )
                .join(ActualResult, ActualResult.record_id == AcademicRecord.record_id)
                .join(Upload, Upload.upload_id == AcademicRecord.upload_id)
            )
            if college_id is not None:
                act_stmt = act_stmt.where(AcademicRecord.college_id == int(college_id))
            for r in session.execute(act_stmt).mappings().all():
                d = dict(r)
                d.setdefault("student_identifier_hash", f"ACT-{d.get('record_id')}")
                d.setdefault("academic_year", "")
                d.setdefault("academic_session", "")
                d.setdefault("quiz_marks", None)
                d.setdefault("department_name", "")
                d.setdefault("semester", "")
                d.setdefault("subject_name", "")
                d.setdefault("source_type", "actual_result")
                d.setdefault("dataset_version", 1)
                act_rows.append(d)

        combined = ml_rows + act_rows
        return pd.DataFrame(combined) if combined else pd.DataFrame()


def _select_shap_background(pipe, X_train: pd.DataFrame, y_train: pd.Series, max_rows: int = 20) -> np.ndarray:
    """Select a deterministic stratified background matrix for SHAP computation."""
    if len(X_train) <= max_rows:
        return np.asarray(X_train, dtype=float)
    rng = np.random.RandomState(42)
    chosen = []
    y_arr = np.asarray(y_train, dtype=int)
    for cls in sorted(np.unique(y_arr)):
        cls_idx = np.where(y_arr == cls)[0]
        take = max(1, int(round(max_rows * len(cls_idx) / len(y_arr))))
        pick = rng.choice(cls_idx, size=min(len(cls_idx), take), replace=False)
        chosen.extend(pick.tolist())
    chosen = chosen[:max_rows] or list(range(min(max_rows, len(X_train))))
    return np.asarray(X_train.iloc[chosen] if hasattr(X_train, "iloc") else X_train[chosen], dtype=float)


def _attach_aligned_shap(bundle: dict) -> dict:
    """Attach an in-memory SHAP explainer strictly aligned to bundle['selected_model_name']."""
    if bundle.get("pipeline_version") == "g3":
        from backend import ml_preprocessing

        sel_name = str(bundle.get("selected_model_name", "Random Forest"))
        base_est = bundle.get("winner_base_pipeline")
        clf = bundle.get("selected_classifier")
        scales = bundle.get("scale_config")
        feat_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)

        def _g3_predict_num(arr: np.ndarray) -> np.ndarray:
            df_in = pd.DataFrame(arr, columns=ml_preprocessing.CORE_NUMERIC_FEATURES)
            for col in feat_cols:
                if col not in df_in.columns:
                    df_in[col] = "Unknown"
            return np.asarray(clf.predict_proba(df_in[feat_cols]), dtype=float)

        bg = np.asarray(bundle.get("shap_background") if bundle.get("shap_background") is not None else [[70.0, 60.0, 60.0, 70.0, 70.0, 70.0, 65.0, 0.0]], dtype=float)
        if not getattr(base_est, "_native_mode_", False) and hasattr(base_est, "estimator_") and isinstance(base_est.estimator_, Pipeline):
            inner_pipe = base_est.estimator_
            inner_clf = inner_pipe.named_steps["clf"]
            prep = inner_pipe.named_steps["preprocess"]
            if sel_name in ("Decision Tree", "Random Forest", "XGBoost", "LightGBM", "CatBoost") and not bundle.get("categorical_cols"):
                bundle["shap_explainer"] = shap.TreeExplainer(inner_clf)
                bundle["shap_explainer_name"] = f"TreeExplainer ({sel_name})"
                bundle["_g3_prep"] = prep
                return bundle
            if sel_name == "Logistic Regression" and not bundle.get("categorical_cols"):
                bg_df = pd.DataFrame(bg, columns=ml_preprocessing.CORE_NUMERIC_FEATURES)
                bg_tr = np.asarray(prep.transform(bg_df), dtype=float)
                bundle["shap_explainer"] = shap.LinearExplainer(inner_clf, bg_tr)
                bundle["shap_explainer_name"] = "LinearExplainer (Logistic Regression)"
                bundle["_g3_prep"] = prep
                return bundle

        bundle["shap_explainer"] = shap.KernelExplainer(_g3_predict_num, bg[:12])
        bundle["shap_explainer_name"] = f"KernelExplainer ({sel_name})"
        return bundle

    # Legacy 6-feature SHAP path (for archived legacy bundles on disk)
    sel_name = str(bundle.get("selected_model_name", "Random Forest"))
    winner_pipe = bundle.get("winner_base_pipeline") or bundle.get("base_rf_pipeline")
    clf_step = winner_pipe.named_steps["clf"]
    bg = bundle.get("shap_background")

    if sel_name in ("Decision Tree", "Random Forest"):
        bundle["shap_explainer"] = shap.TreeExplainer(clf_step)
        bundle["shap_explainer_name"] = f"TreeExplainer ({sel_name})"
    elif sel_name == "XGBoost":
        inner_xgb = getattr(clf_step, "xgb_", clf_step)
        bundle["shap_explainer"] = shap.TreeExplainer(inner_xgb)
        bundle["shap_explainer_name"] = "TreeExplainer (XGBoost)"
    elif sel_name == "Logistic Regression" and "scaler" in winner_pipe.named_steps and bg is not None:
        bg_scaled = winner_pipe.named_steps["scaler"].transform(np.asarray(bg, dtype=float))
        bundle["shap_explainer"] = shap.LinearExplainer(clf_step, bg_scaled)
        bundle["shap_explainer_name"] = "LinearExplainer (Logistic Regression)"
    else:
        bg_slice = np.asarray(bg[:15], dtype=float) if (bg is not None and len(bg) > 0) else np.zeros((1, len(PRE_EXAM_FEATURE_COLS)))
        deployed_clf = bundle["selected_classifier"]

        def _predict_proba_df(arr: np.ndarray) -> np.ndarray:
            df_in = pd.DataFrame(arr, columns=PRE_EXAM_FEATURE_COLS)
            if hasattr(deployed_clf, "predict_proba"):
                return deployed_clf.predict_proba(df_in)
            return winner_pipe.predict_proba(df_in)

        bundle["shap_explainer"] = shap.KernelExplainer(_predict_proba_df, bg_slice)
        bundle["shap_explainer_name"] = f"KernelExplainer ({sel_name})"
    return bundle


def compute_aligned_shap_contributions(
    bundle: dict,
    single_df: pd.DataFrame,
    target_cls_idx: int,
) -> tuple[list[float], str, list[float]]:
    """Compute pre-exam SHAP feature contributions strictly aligned to the active/candidate model."""
    if "shap_explainer" not in bundle or "shap_explainer_name" not in bundle:
        _attach_aligned_shap(bundle)

    if bundle.get("pipeline_version") == "g3":
        from backend import ml_preprocessing

        exp_name = str(bundle["shap_explainer_name"])
        explainer = bundle["shap_explainer"]
        scales = bundle.get("scale_config")
        X_num = ml_preprocessing.prepare_model_input_frame(single_df, scale_config=scales, include_context=False)
        X_num = X_num[ml_preprocessing.CORE_NUMERIC_FEATURES].copy()
        num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        bg = bundle.get("shap_background")
        if bg is not None and len(bg) > 0:
            num_imputer.fit(np.asarray(bg, dtype=float))
        else:
            num_imputer.fit(X_num.fillna(0.0).to_numpy(dtype=float))
        X_imp = np.asarray(num_imputer.transform(X_num.to_numpy(dtype=float)), dtype=float)

        prep = bundle.get("_g3_prep")
        if prep is not None and not exp_name.startswith("KernelExplainer"):
            X_tr = np.asarray(prep.transform(X_num), dtype=float)
            shap_vals = explainer.shap_values(X_tr)
            classes_list = [int(c) for c in getattr(bundle["winner_base_pipeline"], "classes_", [0, 1, 2])]
        else:
            shap_vals = explainer.shap_values(X_imp, nsamples=48, silent=True)
            classes_list = [int(c) for c in getattr(bundle["selected_classifier"], "classes_", [0, 1, 2])]

        cls_axis = classes_list.index(int(target_cls_idx)) if int(target_cls_idx) in classes_list else min(int(target_cls_idx), max(0, len(classes_list) - 1))
        if isinstance(shap_vals, list):
            vec = np.asarray(shap_vals[min(cls_axis, len(shap_vals) - 1)])[0]
        else:
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                vec = arr[0, :, min(cls_axis, arr.shape[2] - 1)]
            elif arr.ndim == 2:
                pos_vec = arr[0]
                vec = -pos_vec if (len(classes_list) == 2 and cls_axis == 0) else pos_vec
            else:
                vec = arr
        n_feat = len(ml_preprocessing.CORE_NUMERIC_FEATURES)
        vec_list = [float(x) for x in list(vec)[:n_feat]]
        while len(vec_list) < n_feat:
            vec_list.append(0.0)
        return vec_list, exp_name, [float(v) for v in X_imp[0][:n_feat]]

    sel_name = str(bundle.get("selected_model_name", "Random Forest"))
    winner_pipe = bundle.get("winner_base_pipeline") or bundle.get("base_rf_pipeline")
    exp_name = str(bundle["shap_explainer_name"])
    explainer = bundle["shap_explainer"]

    X_feat = extract_pre_exam_feature_frame(single_df)
    X_imp = np.asarray(winner_pipe.named_steps["imputer"].transform(X_feat), dtype=float)

    if exp_name.startswith("LinearExplainer"):
        X_in = np.asarray(winner_pipe.named_steps["scaler"].transform(X_imp), dtype=float)
        shap_vals = explainer.shap_values(X_in)
        classes_list = [int(c) for c in getattr(winner_pipe.named_steps["clf"], "classes_", [0, 1, 2])]
    elif exp_name.startswith("KernelExplainer"):
        shap_vals = explainer.shap_values(X_imp, nsamples=64, silent=True)
        classes_list = [int(c) for c in getattr(bundle["selected_classifier"], "classes_", [0, 1, 2])]
    else:
        shap_vals = explainer.shap_values(X_imp)
        clf_step = winner_pipe.named_steps["clf"]
        if sel_name == "XGBoost" and hasattr(clf_step, "classes_"):
            classes_list = [int(c) for c in clf_step.classes_]
        else:
            classes_list = [int(c) for c in getattr(clf_step, "classes_", [0, 1, 2])]

    cls_axis = classes_list.index(int(target_cls_idx)) if int(target_cls_idx) in classes_list else min(int(target_cls_idx), max(0, len(classes_list) - 1))

    if isinstance(shap_vals, list):
        axis = min(cls_axis, len(shap_vals) - 1)
        vec = np.asarray(shap_vals[axis])[0]
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            axis = min(cls_axis, arr.shape[2] - 1)
            vec = arr[0, :, axis]
        elif arr.ndim == 2:
            pos_vec = arr[0]
            vec = -pos_vec if (len(classes_list) == 2 and cls_axis == 0) else pos_vec
        else:
            vec = arr

    return [float(x) for x in vec], exp_name, [float(v) for v in X_imp[0]]


def train_historical_models(
    auth_ctx: AuthContext,
    college_scope_only: bool = True,
    models_dir: str | None = None,
    db_url: str | None = None,
    dataset_id: int | None = None,
    selected_algorithms: list[str] | None = None,
    training_mode: str = "quick",
    validation_strategy: str = "auto",
    imbalance_strategy: str = "class_weight",
    use_categorical_context: bool | None = None,
    progress_callback=None,
) -> tuple[dict | None, str]:
    """
    Unified Phase G3 ML training entry point delegating exclusively to `backend.ml_trainer.run_training_pipeline`.
    Never auto-activates trained candidate models or overwrites active production bundles.
    """
    from backend import ml_trainer

    return ml_trainer.run_training_pipeline(
        auth_ctx=auth_ctx,
        dataset_id=dataset_id,
        selected_algorithms=selected_algorithms,
        training_mode=training_mode,
        validation_strategy=validation_strategy,
        imbalance_strategy=imbalance_strategy,
        use_categorical_context=use_categorical_context,
        models_dir=models_dir,
        db_url=db_url,
        progress_callback=progress_callback,
    )


def load_active_historical_bundle(
    models_dir: str | None = None,
    college_id: int | None = None,
    department_id: int | None = None,
    subject_id: int | None = None,
    session_id: int | None = None,
    db_url: str | None = None,
):
    """
    Resolve active ML bundle strictly from the database registry (single source of truth),
    preserving strict academic scope boundaries without unrestricted global disk fallback.
    """
    m_dir = models_dir or MODELS_DIR
    try:
        rec = get_active_model_record(
            college_id=college_id,
            department_id=department_id,
            subject_id=subject_id,
            session_id=session_id,
            db_url=db_url,
        )
        if rec and rec.get("model_file_reference"):
            p = rec["model_file_reference"]
            if os.path.exists(p):
                from backend import ml_registry

                with get_session(db_url) as sess:
                    reg = sess.get(MLModelRegistry, int(rec["model_id"]))
                    if reg is not None:
                        art_chk = ml_registry.verify_artifact_integrity(
                            reg, allowed_models_dir=m_dir, load_bundle=True, session=sess
                        )
                        if art_chk.get("valid") and art_chk.get("bundle") is not None:
                            return _attach_aligned_shap(art_chk["bundle"])
                        return None
                bundle = joblib.load(p)
                return _attach_aligned_shap(bundle)
    except Exception:
        pass
    return None


def extract_pre_exam_feature_frame(records_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame column aliases into exact PRE_EXAM_FEATURE_COLS."""
    X = pd.DataFrame()
    X["attendance"] = pd.to_numeric(records_df["attendance"], errors="coerce")
    if "internal_marks" in records_df.columns:
        X["internal_marks"] = pd.to_numeric(records_df["internal_marks"], errors="coerce")
    else:
        X["internal_marks"] = (
            pd.to_numeric(records_df["internal_1"], errors="coerce").fillna(0.0)
            + pd.to_numeric(records_df["internal_2"], errors="coerce").fillna(0.0)
        )
    asn_col = "assignment" if "assignment" in records_df.columns else "assignment_marks"
    prac_col = "practical" if "practical" in records_df.columns else "practical_marks"
    X["assignment_marks"] = pd.to_numeric(records_df[asn_col], errors="coerce")
    X["practical_marks"] = pd.to_numeric(records_df[prac_col], errors="coerce")
    if "previous_performance" in records_df.columns:
        X["previous_performance"] = pd.to_numeric(records_df["previous_performance"], errors="coerce")
    else:
        X["previous_performance"] = np.nan
    X["previous_backlogs"] = (
        pd.to_numeric(records_df["previous_backlogs"], errors="coerce").fillna(0)
        if "previous_backlogs" in records_df.columns
        else 0
    )
    return X[PRE_EXAM_FEATURE_COLS]


def predict_pre_exam_dataframe(records_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Run current unlabelled pre-exam inference using a trained versioned model bundle."""
    if bundle.get("pipeline_version") == "g3":
        from backend import ml_trainer

        return ml_trainer.predict_with_candidate_bundle(bundle, records_df)

    X = extract_pre_exam_feature_frame(records_df)

    clf = bundle["selected_classifier"]
    reg_pipe = bundle["regressor_pipeline"]
    raw_preds = clf.predict(X)
    xgb_inv = bundle.get("xgb_inv_map", {})
    use_xgb_map = bundle.get("selected_model_name") == "XGBoost" and not bundle.get("probabilities_calibrated") and bool(xgb_inv)

    pred_cats = [
        INV_CLASS_MAP.get(xgb_inv.get(int(p), int(p)) if use_xgb_map else int(p), "Average")
        for p in raw_preds
    ]
    if reg_pipe is not None:
        pred_marks = [round(max(0.0, min(100.0, float(m))), 1) for m in reg_pipe.predict(X)]
    else:
        pred_marks = [np.nan for _ in range(len(X))]

    probs_list = []
    if hasattr(clf, "predict_proba") and bool(bundle.get("probabilities_calibrated")):
        raw_probs = clf.predict_proba(X)
        cls_order = list(getattr(clf, "classes_", [0, 1, 2]))
        for row_p in raw_probs:
            p_dict = {}
            for col_i, p_val in zip(cls_order, row_p):
                mapped_idx = xgb_inv.get(int(col_i), int(col_i)) if use_xgb_map else int(col_i)
                p_dict[INV_CLASS_MAP.get(mapped_idx, str(mapped_idx))] = round(float(p_val) * 100.0, 1)
            probs_list.append(p_dict)
    else:
        probs_list = [{} for _ in range(len(X))]

    out = records_df.copy()
    out["ml_predicted_category"] = pred_cats
    out["ml_estimated_final_marks"] = pred_marks
    out["ml_probabilities"] = probs_list
    return out


def apply_active_model_or_policy(
    valid_df: pd.DataFrame,
    college_id: int | None = None,
    department_id: int | None = None,
    subject_id: int | None = None,
    session_id: int | None = None,
    models_dir: str | None = None,
    db_url: str | None = None,
    bundle_override: dict | None = None,
) -> tuple[pd.DataFrame, int | None, dict | None]:
    """
    Score validated current student records using an explicitly scoped active historical ML model
    when available (never an unrestricted global fallback), otherwise fall back cleanly to the
    explicit Institutional Policy Baseline without labeling it as ML or faking confidence.
    """
    if bundle_override is not None:
        bundle = bundle_override
    elif college_id is not None and subject_id is not None:
        bundle = load_active_historical_bundle(
            models_dir=models_dir,
            college_id=college_id,
            department_id=department_id,
            subject_id=subject_id,
            session_id=session_id,
            db_url=db_url,
        )
    else:
        bundle = None

    if bundle is None or valid_df.empty:
        from backend.academic_assessment import assess_student

        out = valid_df.copy()

        for idx, row in out.iterrows():

            category, score, reason, recovery = assess_student(
                attendance=float(row["attendance"]),
                internal_1=float(row["internal_1"]),
                internal_2=float(row["internal_2"]),
                assignment=float(row["assignment"]),
                previous_marks=float(row["previous_performance"]),
                practical=float(row["practical"]),
                previous_backlogs=int(row["previous_backlogs"])
            )

            out.at[idx, "category"] = category
            out.at[idx, "overall_score"] = score
            out.at[idx, "main_reason"] = reason
            out.at[idx, "recovery_plan"] = recovery

        out["ml_predicted_category"] = "Policy Baseline"
        out["prediction_source"] = "policy_baseline"
        out["ml_estimated_final_marks"] = None
        out["ml_probabilities"] = [{} for _ in range(len(out))]
        out["confidence"] = None
        out["confidence_available"] = False
        out["explanation_method"] = "Weighted Academic Assessment (Non-ML)"
        out["model_id"] = None

        return out, None, None

    pred_df = predict_pre_exam_dataframe(valid_df, bundle)
    active_rec = get_active_model_record(
        college_id=college_id,
        department_id=department_id,
        subject_id=subject_id,
        session_id=session_id,
        db_url=db_url,
    )
    model_id = bundle.get("model_id") or (active_rec["model_id"] if active_rec else None)
    is_cal = bool(bundle.get("probabilities_calibrated"))
    thresholds = get_college_thresholds(college_id=college_id, db_url=db_url)

    from ml_engine import generate_counterfactual_plan

    confs = []
    conf_avail = []
    reasons = []
    plans = []
    for _, r in pred_df.iterrows():
        probs = r["ml_probabilities"] if isinstance(r["ml_probabilities"], dict) else {}
        has_c = bool(is_cal and probs)
        confs.append(round(float(max(probs.values())), 1) if has_c else None)
        conf_avail.append(has_c)
        est_raw = r.get("ml_estimated_final_marks")
        est_ovr = float(est_raw) if est_raw is not None and not pd.isna(est_raw) else float(r.get("overall_score", 0.0) or 0.0)
        base_reason = str(r.get("main_reason", ""))
        reasons.append(f"{bundle['selected_model_name']} ({bundle['model_version']}) | {base_reason}" if base_reason else f"{bundle['selected_model_name']} ({bundle['model_version']})")
        asn_v = float(r["assignment"] if "assignment" in r else r.get("assignment_marks", 0.0))
        prac_v = float(r["practical"] if "practical" in r else r.get("practical_marks", 0.0))
        plans.append(
            generate_counterfactual_plan(
                float(r["attendance"]),
                float(r["internal_1"]),
                float(r["internal_2"]),
                asn_v,
                prac_v,
                est_ovr,
                est_ovr,
                thresholds,
            )
        )

    pred_df["category"] = pred_df["ml_predicted_category"]
    # Preserve actual continuous pre-exam overall_score if already computed; otherwise fall back to ML estimate if present
    if "overall_score" not in pred_df.columns or pred_df["overall_score"].isna().any():
        if pred_df["ml_estimated_final_marks"].notna().any():
            pred_df["overall_score"] = pred_df["ml_estimated_final_marks"]
        else:
            pred_df["overall_score"] = 0.0
    pred_df["confidence"] = confs
    pred_df["confidence_available"] = conf_avail
    pred_df["prediction_source"] = "ml_model"
    pred_df["explanation_method"] = f"{bundle.get('selected_model_name', 'ML')} ({bundle.get('model_version', '')})"
    pred_df["main_reason"] = reasons
    pred_df["recovery_plan"] = plans
    pred_df["model_id"] = model_id
    return pred_df, model_id, bundle


def list_registered_models_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        stmt = select(MLModelRegistry).where(MLModelRegistry.college_id == int(actor.college_id)).order_by(MLModelRegistry.model_id.desc())
        rows = session.execute(stmt).scalars().all()
        return pd.DataFrame([
            {
                "model_id": r.model_id,
                "model_name": r.model_name,
                "model_version": r.model_version,
                "dataset_reference": r.training_dataset_reference,
                "is_active": r.is_active,
                "status": getattr(r, "status", "active"),
                "created_at": r.created_at,
            }
            for r in rows
        ])


def get_active_model_record(
    college_id: int | None = None,
    department_id: int | None = None,
    subject_id: int | None = None,
    session_id: int | None = None,
    db_url: str | None = None,
) -> dict | None:
    with get_session(db_url) as session:
        stmt = select(MLModelRegistry).where(MLModelRegistry.is_active == True)
        if college_id is not None:
            stmt = stmt.where(MLModelRegistry.college_id == int(college_id))
        if department_id is not None:
            stmt = stmt.where(MLModelRegistry.department_id == int(department_id))
        if subject_id is not None:
            stmt = stmt.where(MLModelRegistry.subject_id == int(subject_id))
        if session_id is not None:
            stmt = stmt.where(MLModelRegistry.session_id == int(session_id))
        row = session.execute(stmt.order_by(MLModelRegistry.model_id.desc())).scalars().first()
        if not row:
            return None
        return {
            "model_id": row.model_id,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "college_id": row.college_id,
            "department_id": row.department_id,
            "subject_id": row.subject_id,
            "session_id": row.session_id,
            "scope_key": getattr(row, "scope_key", ""),
            "training_dataset_reference": row.training_dataset_reference,
            "model_file_reference": row.model_file_reference,
        }


def list_training_history_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        stmt = (
            select(
                TrainingHistory.training_id,
                TrainingHistory.model_id,
                MLModelRegistry.model_name,
                MLModelRegistry.model_version,
                TrainingHistory.training_status,
                TrainingHistory.dataset_reference,
                TrainingHistory.trained_at,
            )
            .join(MLModelRegistry, MLModelRegistry.model_id == TrainingHistory.model_id)
            .where(MLModelRegistry.college_id == int(actor.college_id))
            .order_by(TrainingHistory.training_id.desc())
        )
        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])
