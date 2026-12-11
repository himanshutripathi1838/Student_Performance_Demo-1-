"""
Phase G6 Centralized Production Prediction, Validation, Review, Early-Warning,
Post-Exam Actual-vs-Predicted Evaluation & Sanitized Reporting Service.

Strictly enforces:
- Authorized Faculty execution scoped via `ml_registry.resolve_active_model_for_scope()`
- Historical training session vs authorized deployment session separation
- Pre-exam feature schema compliance & target-leakage exclusion
- Explicit `No eligible active ML model` gate (zero silent rule-baseline fallback)
- Immutable prediction snapshots + idempotent pinned-model batch execution
- Deduplicated early-warning review before consequential interventions
- Pre-cutoff deterministic matching for Actual vs Predicted post-exam evaluation
- Strictly read-only scoped analytics for HOD (department) and Principal (institution)
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
import math
import uuid
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend import ml_pipeline, ml_preprocessing, ml_registry, ml_validation
from backend.db import get_session
from backend.models import (
    AcademicRecord,
    AcademicSession,
    ActualResult,
    ClassGroup,
    College,
    CollegeSetting,
    Course,
    Department,
    FacultyAssignment,
    Intervention,
    MLModelRegistry,
    MLTrainingDataset,
    Prediction,
    PredictionBatch,
    Student,
    Subject,
    Upload,
    User,
    utcnow_str,
)
from backend.repositories import get_college_thresholds
from backend.security import (
    AuthContext,
    anonymize_student_code,
    detect_anonymization_collisions,
    enforce_college_scope,
    enforce_department_scope,
    enforce_faculty_assignment,
    is_legacy_16bit_student_code,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
)
from ui.shared import dataframe_to_excel_bytes, dataframe_to_pdf_bytes, sanitize_df_for_spreadsheet


REVIEW_STATUSES = [
    "Pending Review",
    "Reviewed",
    "Support Recommended",
    "Intervention Assigned",
    "Resolved",
]

FORBIDDEN_LEAKAGE_INPUTS = {
    "student_id",
    "student_code",
    "student_name",
    "final_marks",
    "final_exam_marks",
    "exam_marks",
    "performance_label",
    "actual_category",
    "predicted_category",
    "ml_category",
}

NO_ACTIVE_MODEL_MSG = "No eligible active ML model is available for the selected academic scope."


def _safe_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().replace("%", "")
        if not s or s.lower() in ("nan", "none", "null", "na", "n/a", "-"):
            return default
        try:
            f = float(s)
            return None if (math.isnan(f) or math.isinf(f)) else f
        except ValueError:
            return default
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    f = _safe_float(v)
    if f is None:
        return default
    return int(round(f))


def _resolve_scope_details_in_session(
    session,
    actor: User,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
) -> dict[str, Any]:
    cg = session.get(ClassGroup, int(class_id))
    subj = session.get(Subject, int(subject_id))
    if not cg or not subj:
        raise ValueError("Selected class or subject does not exist.")
    enforce_college_scope(actor, cg.college_id)
    enforce_college_scope(actor, subj.college_id)

    role = normalize_role(actor.role)
    if role == "faculty":
        enforce_faculty_assignment(session, actor, int(class_id), int(subject_id))
    elif role == "hod":
        crs_h = session.get(Course, int(cg.course_id))
        enforce_department_scope(session, actor, int(crs_h.department_id if crs_h else -1))

    crs = session.get(Course, int(cg.course_id))
    dept = session.get(Department, int(crs.department_id)) if crs else None
    eff_sess_id = int(session_id) if session_id is not None else int(cg.session_id)
    sess_obj = session.get(AcademicSession, eff_sess_id)
    if sess_obj is None or int(sess_obj.college_id) != int(cg.college_id):
        raise ValueError("Selected academic session does not belong to this institution.")

    return {
        "college_id": int(cg.college_id),
        "department_id": int(dept.department_id) if dept else None,
        "department_name": dept.department_name if dept else "N/A",
        "course_id": int(crs.course_id) if crs else None,
        "course_name": crs.course_name if crs else "N/A",
        "class_id": int(cg.class_id),
        "class_name": cg.class_name,
        "semester": cg.semester,
        "section": cg.section,
        "subject_id": int(subj.subject_id),
        "subject_name": subj.subject_name,
        "subject_code": subj.subject_code,
        "session_id": int(sess_obj.session_id),
        "session_name": sess_obj.session_name,
    }


def resolve_prediction_model(
    auth_ctx: AuthContext,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Resolve an eligible active ML model for an exact Faculty class/subject/session scope.
    Enforces Faculty role + active assignment, preserves training vs deployment session distinction,
    and NEVER silently substitutes rule-based Policy Baseline or cross-scope models.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        scope_meta = _resolve_scope_details_in_session(session, actor, class_id, subject_id, session_id=session_id)

    res = ml_registry.resolve_active_model_for_scope(
        auth_ctx,
        department_id=scope_meta["department_id"],
        subject_id=scope_meta["subject_id"],
        session_id=scope_meta["session_id"],
        allowed_models_dir=allowed_models_dir,
        db_url=db_url,
    )
    if not res.get("available"):
        return {
            "available": False,
            "message": NO_ACTIVE_MODEL_MSG,
            "reason": res.get("reason") or NO_ACTIVE_MODEL_MSG,
            "scope": scope_meta,
            "scope_key": res.get("scope_key", ""),
            "bundle": None,
            "model_record": None,
            "warnings": res.get("warnings") or [],
        }

    return {
        "available": True,
        "message": res.get("reason", "Active ML model resolved cleanly."),
        "reason": res.get("reason", ""),
        "scope": scope_meta,
        "scope_key": res["scope_key"],
        "bundle": res["bundle"],
        "model_record": res["model_record"],
        "warnings": res.get("warnings") or [],
    }


def list_authorized_class_students_df(
    auth_ctx: AuthContext,
    class_id: int,
    subject_id: int,
    db_url: Optional[str] = None,
) -> pd.DataFrame:
    """List enrolled active students in an authorized class alongside latest saved pre-exam features if available."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        scope_meta = _resolve_scope_details_in_session(session, actor, class_id, subject_id)
        cid = scope_meta["college_id"]

        students = session.execute(
            select(Student)
            .where(Student.college_id == cid, Student.class_id == int(class_id), Student.status == "active")
            .order_by(Student.student_code.asc())
        ).scalars().all()

        rec_rows = session.execute(
            select(AcademicRecord, Upload.uploaded_at)
            .join(Upload, Upload.upload_id == AcademicRecord.upload_id)
            .where(
                AcademicRecord.college_id == cid,
                AcademicRecord.subject_id == int(subject_id),
                Upload.class_id == int(class_id),
                Upload.upload_status == "processed",
            )
            .order_by(AcademicRecord.record_id.desc())
        ).all()
        latest_rec_by_sid: dict[int, AcademicRecord] = {}
        for rec, _ in rec_rows:
            if rec.student_id not in latest_rec_by_sid:
                latest_rec_by_sid[rec.student_id] = rec

        out_rows = []
        for s in students:
            rec = latest_rec_by_sid.get(s.student_id)
            out_rows.append({
                "student_db_id": int(s.student_id),
                "student_code": s.student_code,
                "student_label": f"{s.student_code}",
                "record_id": int(rec.record_id) if rec else None,
                "has_record": rec is not None,
                "attendance": float(rec.attendance) if rec else None,
                "internal_1": float(rec.internal_1) if rec else None,
                "internal_2": float(rec.internal_2) if rec else None,
                "assignment": float(rec.assignment_marks) if rec else None,
                "practical": float(rec.practical_marks) if rec else None,
                "previous_performance": float(rec.previous_performance) if (rec and rec.previous_performance is not None) else None,
                "previous_backlogs": int(rec.previous_backlogs or 0) if rec else 0,
                "overall_score": float(rec.overall_score) if rec else None,
            })
        return pd.DataFrame(out_rows)


def _check_input_bounds_and_ood(
    raw_row: dict[str, Any],
    feature_cols: list[str],
    scale_cfg: dict[str, float],
    eda_summary: dict[str, Any],
) -> tuple[list[str], list[str], float]:
    """Validate pre-exam feature ranges, compute completeness, and detect potential distribution shift."""
    errors: list[str] = []
    warnings: list[str] = []

    ranges = {
        "attendance": (0.0, 100.0, "Attendance (%)"),
        "internal_1": (0.0, float(scale_cfg.get("internal_1_max", 28.0)), "Internal Test 1"),
        "internal_2": (0.0, float(scale_cfg.get("internal_2_max", 42.0)), "Internal Test 2"),
        "assignment_marks": (0.0, float(scale_cfg.get("assignment_max", 10.0)), "Assignment"),
        "quiz_marks": (0.0, float(scale_cfg.get("quiz_max", 10.0)), "Quiz Marks"),
        "practical_marks": (0.0, float(scale_cfg.get("practical_max", 50.0)), "Practical"),
        "previous_performance": (0.0, 100.0, "Previous Performance (%)"),
        "previous_backlogs": (0.0, 25.0, "Previous Backlogs"),
    }

    model_to_raw_map = {
        "attendance": "attendance",
        "internal_1_pct": "internal_1",
        "internal_2_pct": "internal_2",
        "assignment_pct": "assignment_marks",
        "quiz_pct": "quiz_marks",
        "practical_pct": "practical_marks",
        "previous_performance": "previous_performance",
        "previous_backlogs": "previous_backlogs",
    }
    raw_model_cols = [
        model_to_raw_map[c] for c in feature_cols if c in model_to_raw_map
    ]
    if not raw_model_cols:
        raw_model_cols = list(ml_preprocessing.RAW_PRE_EXAM_INPUT_FEATURES)

    present_cnt = 0
    raw_stats = (eda_summary or {}).get("numeric_summary")
    if isinstance(raw_stats, list):
        num_stats = {str(d.get("feature")): d for d in raw_stats if isinstance(d, dict) and d.get("feature")}
    elif isinstance(raw_stats, dict):
        num_stats = raw_stats
    else:
        num_stats = {}
    for col in raw_model_cols:
        val = _safe_float(raw_row.get(col))
        if val is not None:
            present_cnt += 1
            lo, hi, lbl = ranges.get(col, (0.0, 100.0, col))
            if val < lo or val > hi:
                errors.append(f"{lbl} ({val:g}) outside valid range [{lo:g}, {hi:g}].")
            st = num_stats.get(col)
            if isinstance(st, dict):
                tr_mean = _safe_float(st.get("mean"))
                tr_std = _safe_float(st.get("std"))
                tr_min = _safe_float(st.get("min"))
                tr_max = _safe_float(st.get("max"))
                if tr_min is not None and tr_max is not None and (val < tr_min or val > tr_max):
                    warnings.append(f"Out-of-training-range value for '{col}': {val:g} (training [{tr_min:g}, {tr_max:g}]).")
                elif tr_mean is not None and tr_std is not None and tr_std > 1e-6 and abs((val - tr_mean) / tr_std) > 3.5:
                    warnings.append(f"Potential distribution shift on '{col}' (z={abs((val - tr_mean)/tr_std):.1f} > 3.5).")

    comp_pct = round((present_cnt / max(1, len(raw_model_cols))) * 100.0, 1)
    core_missing = [c for c in ("attendance", "internal_1", "internal_2") if _safe_float(raw_row.get(c)) is None]
    if len(core_missing) == 3 or comp_pct < 50.0:
        errors.append(
            f"Insufficient pre-exam feature completeness ({comp_pct:.1f}%; missing core indicators: {', '.join(core_missing) or 'multiple'}). "
            "Collect minimum attendance and internal assessment records before running prediction."
        )
    elif comp_pct < 85.0:
        warnings.append(f"Partial feature completeness ({comp_pct:.1f}%): missing optional fields handled via pipeline imputation.")

    return errors, warnings, comp_pct


def _score_feature_frame_with_bundle(
    df_feat: pd.DataFrame,
    bundle: dict[str, Any],
    model_rec: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run exact active model pipeline inference without touching forbidden columns or fabricating confidence."""
    feature_cols = list(bundle.get("feature_cols") or model_rec.get("feature_schema") or [])
    if any(str(c).lower() in FORBIDDEN_LEAKAGE_INPUTS for c in feature_cols):
        raise ValueError("Blocked inference: active model feature schema references forbidden target/ID leakage column.")

    scales = bundle.get("scale_config") or ml_validation.DEFAULT_MARK_SCALES
    prepared = ml_preprocessing.prepare_model_input_frame(df_feat, scale_config=scales, include_context=True)
    for col in feature_cols:
        if col not in prepared.columns:
            prepared[col] = np.nan if col in ml_preprocessing.CORE_NUMERIC_FEATURES else "Unknown"
    aligned = prepared[feature_cols]

    clf = bundle["selected_classifier"]
    raw_preds = clf.predict(aligned)
    xgb_inv = bundle.get("xgb_inv_map") or {}
    is_cal = bool(bundle.get("probabilities_calibrated"))
    use_xgb_map = (bundle.get("selected_model_name") == "XGBoost") and (not is_cal) and bool(xgb_inv)

    probs_list: list[dict[str, float]] = [{} for _ in range(len(aligned))]
    if is_cal and hasattr(clf, "predict_proba"):
        raw_probs = clf.predict_proba(aligned)
        cls_order = list(getattr(clf, "classes_", [0, 1, 2]))
        for idx, row_p in enumerate(raw_probs):
            p_dict: dict[str, float] = {}
            for col_i, p_val in zip(cls_order, row_p):
                mapped_idx = xgb_inv.get(int(col_i), int(col_i)) if use_xgb_map else int(col_i)
                cls_lbl = ml_pipeline.INV_CLASS_MAP.get(mapped_idx, str(mapped_idx))
                p_dict[cls_lbl] = round(float(p_val) * 100.0, 1)
            probs_list[idx] = p_dict

    eval_meta = model_rec.get("eval_meta") or {}
    reg_info = eval_meta.get("regressor") or {}
    reg_pipe = bundle.get("regressor_pipeline") if str(reg_info.get("status", "")).lower() == "evaluated" else None
    est_marks_list: list[Optional[float]] = [None] * len(aligned)
    if reg_pipe is not None:
        try:
            reg_raw = reg_pipe.predict(aligned)
            est_marks_list = [round(max(0.0, min(100.0, float(v))), 1) for v in reg_raw]
        except Exception:
            est_marks_list = [None] * len(aligned)

    results: list[dict[str, Any]] = []
    for i, raw_p in enumerate(raw_preds):
        mapped_i = xgb_inv.get(int(raw_p), int(raw_p)) if use_xgb_map else int(raw_p)
        pred_cat = ml_pipeline.INV_CLASS_MAP.get(mapped_i, "Average")
        probs = probs_list[i]
        conf_avail = bool(is_cal and probs)
        conf_val = round(float(max(probs.values())), 1) if conf_avail else 0.0
        results.append({
            "predicted_category": pred_cat,
            "probabilities": probs,
            "confidence_available": conf_avail,
            "confidence": conf_val,
            "expected_final_marks": est_marks_list[i],
        })
    return results


def _build_supportive_reason(pred_cat: str, row_inputs: dict[str, Any], comp_pct: float, warnings: list[str]) -> str:
    att = _safe_float(row_inputs.get("attendance"), 0.0) or 0.0
    i1 = _safe_float(row_inputs.get("internal_1"), 0.0) or 0.0
    i2 = _safe_float(row_inputs.get("internal_2"), 0.0) or 0.0
    if pred_cat == "At Risk":
        base = (
            f"Pre-exam indicators suggest early academic support may help (Attendance={att:.1f}%, "
            f"Internal 1={i1:.1f}, Internal 2={i2:.1f}; completeness {comp_pct:.0f}%)."
        )
    elif pred_cat == "Average":
        base = (
            f"Moderate pre-exam progress observed (Attendance={att:.1f}%, Internal 1={i1:.1f}, Internal 2={i2:.1f}); "
            "targeted practice and mentoring can strengthen final examination readiness."
        )
    else:
        base = (
            f"Strong pre-exam indicators observed (Attendance={att:.1f}%, Internal 1={i1:.1f}, Internal 2={i2:.1f}); "
            "continue regular engagement before final examinations."
        )
    if warnings:
        base += " Notes: " + "; ".join(warnings[:2])
    return base


def _prepare_model_input_row(
    raw_inputs: dict[str, Any],
    scope_meta: dict[str, Any],
) -> dict[str, Any]:
    """Normalize accepted aliases into exact canonical pre-exam feature names."""
    att = _safe_float(raw_inputs.get("attendance"))
    i1 = _safe_float(raw_inputs.get("internal_1"))
    i2 = _safe_float(raw_inputs.get("internal_2"))
    asn = _safe_float(raw_inputs.get("assignment_marks") if raw_inputs.get("assignment_marks") is not None else raw_inputs.get("assignment"))
    qz = _safe_float(raw_inputs.get("quiz_marks") if raw_inputs.get("quiz_marks") is not None else raw_inputs.get("quiz"))
    prac = _safe_float(raw_inputs.get("practical_marks") if raw_inputs.get("practical_marks") is not None else raw_inputs.get("practical"))
    prev_p = _safe_float(raw_inputs.get("previous_performance"))
    prev_bk = _safe_int(raw_inputs.get("previous_backlogs"), 0)

    return {
        "attendance": att,
        "internal_1": i1,
        "internal_2": i2,
        "assignment_marks": asn,
        "quiz_marks": qz,
        "practical_marks": prac,
        "previous_performance": prev_p,
        "previous_backlogs": prev_bk,
        "academic_session": str(scope_meta.get("session_name") or ""),
        "department_name": str(scope_meta.get("department_name") or ""),
        "semester": str(scope_meta.get("semester") or ""),
        "subject_name": str(scope_meta.get("subject_name") or ""),
    }


def _persist_prediction_snapshot_row(
    session,
    *,
    actor: User,
    scope_meta: dict[str, Any],
    model_rec: dict[str, Any],
    student_code: str,
    record_id: Optional[int],
    batch_id: Optional[str],
    prediction_mode: str,
    target_exam: str,
    norm_inputs: dict[str, Any],
    scored: dict[str, Any],
    comp_pct: float,
    warnings: list[str],
    pre_exam_score: float,
    cutoff_ts: str,
    now_ts: str,
) -> Prediction:
    pred_obj = Prediction(
        batch_id=batch_id,
        college_id=scope_meta["college_id"],
        record_id=record_id,
        model_id=int(model_rec["model_id"]),
        department_id=scope_meta["department_id"],
        class_id=scope_meta["class_id"],
        subject_id=scope_meta["subject_id"],
        session_id=scope_meta["session_id"],
        target_exam=target_exam or "End-Semester Examination",
        model_version=str(model_rec["model_version"]),
        training_dataset_version=str(model_rec.get("dataset_version") or 1),
        feature_schema_version=str(model_rec.get("feature_schema_version") or "g3_8feat_v1"),
        target_policy_version=str(model_rec.get("target_policy_version") or ""),
        student_code=student_code,
        attendance=float(norm_inputs["attendance"] or 0.0),
        internal_1=float(norm_inputs["internal_1"] or 0.0),
        internal_2=float(norm_inputs["internal_2"] or 0.0),
        assignment=float(norm_inputs["assignment_marks"] or 0.0),
        quiz=norm_inputs.get("quiz_marks"),
        quiz_marks=norm_inputs.get("quiz_marks"),
        practical=float(norm_inputs["practical_marks"] or 0.0),
        previous_performance=norm_inputs.get("previous_performance"),
        previous_backlogs=int(norm_inputs.get("previous_backlogs") or 0),
        exam_marks=0.0,
        overall_score=float(pre_exam_score),
        predicted_final_marks=float(scored["expected_final_marks"]) if scored.get("expected_final_marks") is not None else 0.0,
        expected_final_marks_available=scored.get("expected_final_marks") is not None,
        predicted_category=str(scored["predicted_category"]),
        ml_category=str(scored["predicted_category"]),
        confidence=float(scored["confidence"]),
        confidence_available=bool(scored["confidence_available"]),
        feature_completeness_pct=float(comp_pct),
        explanation_method=f"{model_rec['model_name']} ({model_rec['model_version']})",
        prediction_probabilities=json.dumps(scored.get("probabilities") or {}),
        input_snapshot_json=json.dumps(
            {k: norm_inputs[k] for k in ml_preprocessing.RAW_PRE_EXAM_INPUT_FEATURES if k in norm_inputs}
        ),
        reliability_warnings_json=json.dumps(warnings),
        main_reason=_build_supportive_reason(scored["predicted_category"], norm_inputs, comp_pct, warnings),
        data_cutoff_at=cutoff_ts or now_ts,
        prediction_mode=prediction_mode,
        review_status="Pending Review",
        is_prediction_snapshot=True,
        created_by=actor.username,
        created_by_user_id=int(actor.user_id),
        created_at=now_ts,
    )
    session.add(pred_obj)
    session.flush()
    return pred_obj


def run_single_student_prediction(
    auth_ctx: AuthContext,
    *,
    class_id: int,
    subject_id: int,
    student_id_or_code: str,
    features: dict[str, Any],
    session_id: Optional[int] = None,
    target_exam: str = "End-Semester Examination",
    data_cutoff_at: Optional[str] = None,
    record_id: Optional[int] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Generate an immutable single-student pre-exam prediction using the verified active scope ML model.
    Enforces Faculty authorization, student enrollment in selected class, range/completeness/OOD safeguards,
    and refuses silent Policy Baseline fallback when no eligible model is active.
    """
    raw_sid = str(student_id_or_code or "").strip()
    if not raw_sid:
        raise ValueError("Student identifier is required.")
    if is_legacy_16bit_student_code(raw_sid):
        # Allow existing active legacy DB enrollment ONLY if explicitly matched in selected class; otherwise block
        pass

    resolved = resolve_prediction_model(
        auth_ctx, class_id=class_id, subject_id=subject_id, session_id=session_id,
        allowed_models_dir=allowed_models_dir, db_url=db_url,
    )
    if not resolved["available"]:
        return {
            "success": False,
            "model_available": False,
            "message": resolved["message"],
            "reason": resolved["reason"],
            "scope": resolved["scope"],
        }

    bundle = resolved["bundle"]
    model_rec = resolved["model_record"]
    scope_meta = resolved["scope"]
    anon_code = anonymize_student_code(raw_sid, db_url=db_url)

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        stu = session.execute(
            select(Student).where(
                Student.college_id == scope_meta["college_id"],
                Student.class_id == int(class_id),
                Student.student_code == anon_code,
            )
        ).scalar_one_or_none()
        if stu is None:
            raise ValueError(
                f"Student '{anon_code}' is not enrolled in {scope_meta['class_name']}. "
                "Predictions are restricted to actively enrolled students in the selected class."
            )
        if stu.status != "active":
            raise ValueError(f"Student '{anon_code}' is inactive in {scope_meta['class_name']}.")

    thresholds = get_college_thresholds(college_id=scope_meta["college_id"], db_url=db_url)
    norm_inputs = _prepare_model_input_row(features, scope_meta)
    scale_cfg = dict(ml_validation.DEFAULT_MARK_SCALES)
    errs, warnings, comp_pct = _check_input_bounds_and_ood(
        norm_inputs,
        list(bundle.get("feature_cols") or []),
        scale_cfg,
        model_rec.get("dataset_eda_summary") or {},
    )
    if errs:
        return {
            "success": False,
            "model_available": True,
            "prediction_unavailable": True,
            "review_required": True,
            "message": "Input validation / sufficiency gate prevented prediction: " + " | ".join(errs),
            "validation_errors": errs,
            "warnings": warnings,
            "feature_completeness_pct": comp_pct,
        }

    from ml_engine import compute_overall_score

    df_one = pd.DataFrame([norm_inputs])
    scored = _score_feature_frame_with_bundle(df_one, bundle, model_rec)[0]
    pre_exam_score = compute_overall_score(
        float(norm_inputs["internal_1"] or 0.0),
        float(norm_inputs["internal_2"] or 0.0),
        float(norm_inputs["assignment_marks"] or 0.0),
        float(norm_inputs["practical_marks"] or 0.0),
        exam_marks=None,
    )

    now_ts = utcnow_str()
    all_warnings = list(resolved.get("warnings") or []) + warnings
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        if record_id is not None:
            rec_obj = session.get(AcademicRecord, int(record_id))
            if rec_obj is None or int(rec_obj.college_id) != scope_meta["college_id"]:
                raise ValueError("Linked academic record not found in authorized scope.")

        pred_row = _persist_prediction_snapshot_row(
            session,
            actor=actor,
            scope_meta=scope_meta,
            model_rec=model_rec,
            student_code=anon_code,
            record_id=record_id,
            batch_id=None,
            prediction_mode="single",
            target_exam=target_exam,
            norm_inputs=norm_inputs,
            scored=scored,
            comp_pct=comp_pct,
            warnings=all_warnings,
            pre_exam_score=pre_exam_score,
            cutoff_ts=data_cutoff_at or now_ts,
            now_ts=now_ts,
        )
        log_audit(
            session,
            actor.user_id,
            scope_meta["college_id"],
            "SINGLE_ML_PREDICTION",
            f"prediction_id={pred_row.prediction_id}, student={anon_code}, model={model_rec['model_version']}, cat={scored['predicted_category']}",
        )
        return {
            "success": True,
            "model_available": True,
            "prediction_id": int(pred_row.prediction_id),
            "student_code": anon_code,
            "scope": scope_meta,
            "predicted_category": scored["predicted_category"],
            "probabilities": scored["probabilities"] if scored["confidence_available"] else None,
            "confidence_available": scored["confidence_available"],
            "confidence": scored["confidence"] if scored["confidence_available"] else None,
            "expected_final_marks": scored["expected_final_marks"],
            "model_id": int(model_rec["model_id"]),
            "model_name": model_rec["model_name"],
            "model_version": model_rec["model_version"],
            "training_session_id": model_rec.get("training_session_id"),
            "deployed_session_id": model_rec.get("deployed_session_id"),
            "dataset_version": model_rec.get("dataset_version"),
            "feature_completeness_pct": comp_pct,
            "review_status": pred_row.review_status,
            "warnings": all_warnings,
            "prediction_timestamp": now_ts,
            "data_cutoff_at": pred_row.data_cutoff_at,
            "main_reason": pred_row.main_reason,
        }


def get_current_prediction_template_df(scope_meta: Optional[dict[str, Any]] = None) -> pd.DataFrame:
    """Clean current student prediction template without Final_Marks or Performance_Label."""
    base = ml_validation.generate_current_prediction_template_df().copy()
    if scope_meta:
        base.insert(1, "Academic_Session", scope_meta.get("session_name", ""))
        base.insert(2, "Department", scope_meta.get("department_name", ""))
        base.insert(3, "Class", scope_meta.get("class_name", ""))
        base.insert(4, "Subject", scope_meta.get("subject_name", ""))
    return base


def _detect_batch_columns(columns: list[str]) -> dict[str, Optional[str]]:
    clean = {str(c).strip().lower(): str(c) for c in columns}
    aliases = {
        "student_id": ["student_id", "student id", "roll", "enrollment", "code"],
        "attendance": ["attendance", "attendance_pct", "attendance %", "att"],
        "internal_1": ["internal_1", "internal 1", "mst_1", "mst1", "midsem_1"],
        "internal_2": ["internal_2", "internal 2", "mst_2", "mst2", "midsem_2"],
        "assignment_marks": ["assignment_marks", "assignment", "assignment score"],
        "quiz_marks": ["quiz_marks", "quiz", "quiz marks"],
        "practical_marks": ["practical_marks", "practical", "practical marks", "lab"],
        "previous_performance": ["previous_performance", "previous performance", "prev_perf", "prior_pct"],
        "previous_backlogs": ["previous_backlogs", "previous backlogs", "backlogs"],
        "final_marks": ["final_marks", "final_exam_marks", "exam_marks", "end_sem_marks"],
        "performance_label": ["performance_label", "actual_category", "predicted_category", "label"],
    }
    out: dict[str, Optional[str]] = {k: None for k in aliases}
    for key, cand_list in aliases.items():
        for c_l, orig in clean.items():
            if any(c_l == al or al in c_l for al in cand_list):
                out[key] = orig
                break
    return out


def validate_prediction_batch_df(
    auth_ctx: AuthContext,
    raw_df: pd.DataFrame,
    *,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
    active_model_res: Optional[dict[str, Any]] = None,
    require_enrolled: bool = True,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Validate a batch current-student dataset without silently discarding invalid rows.
    Enforces student enrollment & active status, 128-bit anonymization collision detection,
    legacy 16-bit ID rejection, pre-exam ranges, leakage exclusion, and completeness checks.
    """
    if raw_df is None or raw_df.empty:
        return {
            "is_valid": False,
            "blocking_errors": ["Uploaded prediction sheet has zero rows."],
            "warnings": [],
            "valid_df": pd.DataFrame(),
            "errors_df": pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"]),
            "stats": {"total_rows": 0, "valid_rows": 0, "invalid_rows": 0, "duplicate_rows": 0, "collision_rows": 0},
        }

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        scope_meta = _resolve_scope_details_in_session(session, actor, class_id, subject_id, session_id=session_id)
        stu_rows = session.execute(
            select(Student.student_code, Student.status).where(
                Student.college_id == scope_meta["college_id"],
                Student.class_id == int(class_id),
            )
        ).all()
        enrolled_status = {str(code): str(st) for code, st in stu_rows}

    cmap = _detect_batch_columns(list(raw_df.columns))
    blocking_errors: list[str] = []
    warnings: list[str] = []
    if not cmap.get("student_id"):
        blocking_errors.append("Missing required 'Student_ID' column.")
    for req_k, lbl in (("attendance", "Attendance"), ("internal_1", "Internal_1"), ("internal_2", "Internal_2")):
        if not cmap.get(req_k):
            blocking_errors.append(f"Missing mandatory pre-exam column '{lbl}'.")
    if cmap.get("final_marks") or cmap.get("performance_label"):
        warnings.append(
            "Detected Final_Marks / Performance_Label column(s) in current prediction file; "
            "strictly excluded from prediction inputs to enforce pre-examination cutoff."
        )

    feature_cols = list((active_model_res or {}).get("bundle", {}).get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
    eda_summary = ((active_model_res or {}).get("model_record") or {}).get("dataset_eda_summary") or {}
    scale_cfg = dict(ml_validation.DEFAULT_MARK_SCALES)

    valid_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    seen_raw: dict[str, int] = {}
    seen_anon_to_raw: dict[str, str] = {}
    dup_cnt = 0
    col_cnt = 0

    for idx, (_, r) in enumerate(raw_df.iterrows(), start=2):
        row_errs: list[tuple[str, str]] = []
        raw_sid = "" if cmap.get("student_id") is None else str(r.get(cmap["student_id"]) or "").strip()
        if raw_sid.lower() in ("nan", "none"):
            raw_sid = ""

        anon_sid = ""
        if not raw_sid:
            row_errs.append(("Missing Student ID", "Blank Student_ID"))
        elif is_legacy_16bit_student_code(raw_sid):
            row_errs.append((
                "Legacy 16-Bit ID Rejected",
                f"Legacy collision-prone code '{raw_sid}' blocked; provide enrollment ID.",
            ))
        else:
            anon_sid = anonymize_student_code(raw_sid, db_url=db_url)
            if raw_sid in seen_raw:
                dup_cnt += 1
                row_errs.append(("Duplicate Record", f"Duplicate Student_ID '{raw_sid}' (first row {seen_raw[raw_sid]})"))
            elif anon_sid in seen_anon_to_raw and seen_anon_to_raw[anon_sid] != raw_sid:
                col_cnt += 1
                row_errs.append((
                    "Anonymization Collision",
                    f"Code '{anon_sid}' collided between '{seen_anon_to_raw[anon_sid]}' and '{raw_sid}'. Refusing student merge.",
                ))
            else:
                seen_raw[raw_sid] = idx
                seen_anon_to_raw[anon_sid] = raw_sid

            if require_enrolled:
                st_stat = enrolled_status.get(anon_sid)
                if st_stat is None:
                    row_errs.append((
                        "Unauthorized / Unenrolled Student",
                        f"Student '{anon_sid}' is not enrolled in {scope_meta['class_name']}.",
                    ))
                elif st_stat != "active":
                    row_errs.append((
                        "Inactive Student",
                        f"Student '{anon_sid}' is marked inactive in {scope_meta['class_name']}.",
                    ))

        raw_inputs = {
            "attendance": r.get(cmap["attendance"]) if cmap.get("attendance") else None,
            "internal_1": r.get(cmap["internal_1"]) if cmap.get("internal_1") else None,
            "internal_2": r.get(cmap["internal_2"]) if cmap.get("internal_2") else None,
            "assignment_marks": r.get(cmap["assignment_marks"]) if cmap.get("assignment_marks") else None,
            "quiz_marks": r.get(cmap["quiz_marks"]) if cmap.get("quiz_marks") else None,
            "practical_marks": r.get(cmap["practical_marks"]) if cmap.get("practical_marks") else None,
            "previous_performance": r.get(cmap["previous_performance"]) if cmap.get("previous_performance") else None,
            "previous_backlogs": r.get(cmap["previous_backlogs"]) if cmap.get("previous_backlogs") else 0,
        }
        norm_row = _prepare_model_input_row(raw_inputs, scope_meta)
        b_errs, row_warns, comp_pct = _check_input_bounds_and_ood(norm_row, feature_cols, scale_cfg, eda_summary)
        for be in b_errs:
            row_errs.append(("Input Validation / Completeness", be))

        if row_errs:
            for cat_e, det_e in row_errs:
                error_rows.append({
                    "row_number": idx,
                    "student_id": raw_sid or "BLANK",
                    "issue_category": cat_e,
                    "error_details": det_e,
                })
        else:
            norm_row["student_code"] = anon_sid
            norm_row["feature_completeness_pct"] = comp_pct
            norm_row["row_warnings"] = row_warns
            norm_row["record_id"] = _safe_int(r.get("record_id"), 0) or None
            valid_rows.append(norm_row)

    errors_df = (
        pd.DataFrame(error_rows)
        if error_rows
        else pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"])
    )
    valid_df = pd.DataFrame(valid_rows)
    invalid_row_cnt = int(errors_df["row_number"].nunique()) if not errors_df.empty else 0

    return {
        "is_valid": len(blocking_errors) == 0 and not valid_df.empty,
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "valid_df": valid_df,
        "errors_df": errors_df,
        "scope": scope_meta,
        "stats": {
            "total_rows": int(len(raw_df)),
            "valid_rows": int(len(valid_df)),
            "invalid_rows": invalid_row_cnt,
            "duplicate_rows": dup_cnt,
            "collision_rows": col_cnt,
        },
    }


def load_existing_records_for_batch(
    auth_ctx: AuthContext,
    *,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
    db_url: Optional[str] = None,
) -> pd.DataFrame:
    """Load latest processed pre-exam academic records for an authorized class & subject."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        scope_meta = _resolve_scope_details_in_session(session, actor, class_id, subject_id, session_id=session_id)
        rows = session.execute(
            select(AcademicRecord, Student.student_code)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .join(Upload, Upload.upload_id == AcademicRecord.upload_id)
            .where(
                AcademicRecord.college_id == scope_meta["college_id"],
                AcademicRecord.subject_id == int(subject_id),
                Upload.class_id == int(class_id),
                Upload.upload_status == "processed",
                Student.status == "active",
            )
            .order_by(AcademicRecord.record_id.desc())
        ).all()
        seen_sids: set[str] = set()
        out = []
        for rec, s_code in rows:
            if s_code in seen_sids:
                continue
            seen_sids.add(s_code)
            out.append({
                "record_id": int(rec.record_id),
                "Student_ID": str(s_code),
                "Attendance": float(rec.attendance),
                "Internal_1": float(rec.internal_1),
                "Internal_2": float(rec.internal_2),
                "Assignment": float(rec.assignment_marks),
                "Practical": float(rec.practical_marks),
                "Previous_Performance": rec.previous_performance,
                "Previous_Backlogs": int(rec.previous_backlogs or 0),
            })
        return pd.DataFrame(out)


def run_batch_student_prediction(
    auth_ctx: AuthContext,
    raw_df: pd.DataFrame,
    *,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
    target_exam: str = "End-Semester Examination",
    source_type: str = "csv",
    file_name: str = "batch_upload.csv",
    idempotency_key: Optional[str] = None,
    data_cutoff_at: Optional[str] = None,
    require_enrolled: bool = True,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute pinned-model idempotent batch predictions over valid rows while reporting
    and preserving validation errors cleanly for downloadable error reporting.
    """
    resolved = resolve_prediction_model(
        auth_ctx, class_id=class_id, subject_id=subject_id, session_id=session_id,
        allowed_models_dir=allowed_models_dir, db_url=db_url,
    )
    if not resolved["available"]:
        return {
            "success": False,
            "model_available": False,
            "message": resolved["message"],
            "reason": resolved["reason"],
            "scope": resolved["scope"],
        }

    model_rec = resolved["model_record"]
    bundle = resolved["bundle"]
    scope_meta = resolved["scope"]

    val_res = validate_prediction_batch_df(
        auth_ctx,
        raw_df,
        class_id=class_id,
        subject_id=subject_id,
        session_id=session_id,
        active_model_res=resolved,
        require_enrolled=require_enrolled,
        db_url=db_url,
    )
    valid_df = val_res["valid_df"]
    errors_df = val_res["errors_df"]
    if val_res["blocking_errors"] or valid_df.empty:
        return {
            "success": False,
            "model_available": True,
            "validation_failed": True,
            "message": "; ".join(val_res["blocking_errors"]) or "Zero valid student rows available for batch prediction.",
            "validation": val_res,
            "errors_df": errors_df,
        }

    # Check idempotency against persisted PredictionBatch
    if idempotency_key:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["faculty"])
            existing_b = session.execute(
                select(PredictionBatch).where(
                    PredictionBatch.college_id == scope_meta["college_id"],
                    PredictionBatch.idempotency_key == str(idempotency_key),
                )
            ).scalar_one_or_none()
            if existing_b is not None:
                return {
                    "success": True,
                    "idempotent_replay": True,
                    "model_available": True,
                    "batch_id": existing_b.batch_id,
                    "model_id": existing_b.model_id,
                    "model_name": existing_b.model_name,
                    "model_version": existing_b.model_version,
                    "total_rows": existing_b.total_rows,
                    "valid_rows": existing_b.valid_rows,
                    "invalid_rows": existing_b.invalid_rows,
                    "good_count": existing_b.good_count,
                    "average_count": existing_b.average_count,
                    "at_risk_count": existing_b.at_risk_count,
                    "validation": val_res,
                    "errors_df": errors_df,
                    "message": f"Batch {existing_b.batch_id} already executed cleanly (duplicate rerun skipped).",
                }

    # Pin the exact model version across every row in this batch
    scored_rows = _score_feature_frame_with_bundle(valid_df, bundle, model_rec)
    now_ts = utcnow_str()
    batch_uuid = f"B{now_ts[:10].replace('-', '')}_{uuid.uuid4().hex[:8].upper()}"
    cutoff_val = data_cutoff_at or now_ts

    good_n = sum(1 for r in scored_rows if r["predicted_category"] == "Good")
    avg_n = sum(1 for r in scored_rows if r["predicted_category"] == "Average")
    risk_n = sum(1 for r in scored_rows if r["predicted_category"] == "At Risk")

    created_preds: list[dict[str, Any]] = []
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])

        batch_obj = PredictionBatch(
            batch_id=batch_uuid,
            idempotency_key=str(idempotency_key) if idempotency_key else None,
            college_id=scope_meta["college_id"],
            faculty_id=int(actor.user_id),
            department_id=scope_meta["department_id"],
            class_id=scope_meta["class_id"],
            subject_id=scope_meta["subject_id"],
            session_id=scope_meta["session_id"],
            target_exam=target_exam or "End-Semester Examination",
            source_type=source_type,
            file_name=file_name,
            model_id=int(model_rec["model_id"]),
            model_name=model_rec["model_name"],
            model_version=model_rec["model_version"],
            total_rows=val_res["stats"]["total_rows"],
            valid_rows=len(valid_df),
            invalid_rows=val_res["stats"]["invalid_rows"],
            good_count=good_n,
            average_count=avg_n,
            at_risk_count=risk_n,
            status="completed",
            created_at=now_ts,
        )
        session.add(batch_obj)
        session.flush()

        from ml_engine import compute_overall_score

        for (_, vrow), scored in zip(valid_df.iterrows(), scored_rows):
            norm_inputs = vrow.to_dict()
            pre_score = compute_overall_score(
                float(norm_inputs["internal_1"] or 0.0),
                float(norm_inputs["internal_2"] or 0.0),
                float(norm_inputs["assignment_marks"] or 0.0),
                float(norm_inputs["practical_marks"] or 0.0),
                exam_marks=None,
            )
            r_warns = list(resolved.get("warnings") or []) + list(norm_inputs.get("row_warnings") or [])
            pred_obj = _persist_prediction_snapshot_row(
                session,
                actor=actor,
                scope_meta=scope_meta,
                model_rec=model_rec,
                student_code=str(norm_inputs["student_code"]),
                record_id=norm_inputs.get("record_id"),
                batch_id=batch_uuid,
                prediction_mode="batch",
                target_exam=target_exam,
                norm_inputs=norm_inputs,
                scored=scored,
                comp_pct=float(norm_inputs["feature_completeness_pct"]),
                warnings=r_warns,
                pre_exam_score=pre_score,
                cutoff_ts=cutoff_val,
                now_ts=now_ts,
            )
            created_preds.append({
                "prediction_id": int(pred_obj.prediction_id),
                "student_code": pred_obj.student_code,
                "predicted_category": pred_obj.predicted_category,
                "confidence": pred_obj.confidence if pred_obj.confidence_available else None,
                "confidence_available": pred_obj.confidence_available,
                "feature_completeness_pct": pred_obj.feature_completeness_pct,
                "model_version": pred_obj.model_version,
            })

        log_audit(
            session,
            actor.user_id,
            scope_meta["college_id"],
            "BATCH_ML_PREDICTION",
            f"batch_id={batch_uuid}, class={scope_meta['class_name']}, subj={scope_meta['subject_name']}, model={model_rec['model_version']}, valid={len(valid_df)}, invalid={val_res['stats']['invalid_rows']}",
        )

    return {
        "success": True,
        "idempotent_replay": False,
        "model_available": True,
        "batch_id": batch_uuid,
        "model_id": int(model_rec["model_id"]),
        "model_name": model_rec["model_name"],
        "model_version": model_rec["model_version"],
        "scope": scope_meta,
        "total_rows": val_res["stats"]["total_rows"],
        "valid_rows": len(valid_df),
        "invalid_rows": val_res["stats"]["invalid_rows"],
        "good_count": good_n,
        "average_count": avg_n,
        "at_risk_count": risk_n,
        "predictions": created_preds,
        "validation": val_res,
        "errors_df": errors_df,
        "message": f"Batch {batch_uuid} completed: {len(valid_df)} prediction(s) pinned to {model_rec['model_name']} ({model_rec['model_version']}).",
    }


def list_scoped_predictions_df(
    auth_ctx: AuthContext,
    *,
    department_id: Optional[int] = None,
    class_id: Optional[int] = None,
    subject_id: Optional[int] = None,
    session_id: Optional[int] = None,
    category: str = "All",
    model_version: str = "All",
    review_status: str = "All",
    search_student: str = "",
    db_url: Optional[str] = None,
) -> pd.DataFrame:
    """List scoped immutable prediction snapshots across Faculty (assigned), HOD (department), or Principal (college)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = select(Prediction).where(Prediction.college_id == cid).order_by(Prediction.prediction_id.desc())
        if role == "hod":
            d_id = int(actor.department_id or -1)
            stmt = stmt.where(Prediction.department_id == d_id)
        elif role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid,
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            if not assigns:
                return pd.DataFrame()
            cls_ids = {int(fa.class_id) for fa in assigns}
            sub_ids = {int(fa.subject_id) for fa in assigns if fa.subject_id is not None}
            stmt = stmt.where(Prediction.subject_id.in_(sub_ids), Prediction.class_id.in_(cls_ids))

        if department_id is not None:
            stmt = stmt.where(Prediction.department_id == int(department_id))
        if class_id is not None:
            stmt = stmt.where(Prediction.class_id == int(class_id))
        if subject_id is not None:
            stmt = stmt.where(Prediction.subject_id == int(subject_id))
        if session_id is not None:
            stmt = stmt.where(Prediction.session_id == int(session_id))
        if category and category != "All":
            stmt = stmt.where(Prediction.predicted_category == category)
        if model_version and model_version != "All":
            stmt = stmt.where(Prediction.model_version == model_version)
        if review_status and review_status != "All":
            stmt = stmt.where(Prediction.review_status == review_status)

        preds = session.execute(stmt).scalars().all()
        if not preds:
            return pd.DataFrame()

        depts = {d.department_id: d.department_name for d in session.execute(select(Department).where(Department.college_id == cid)).scalars().all()}
        cls_map = {c.class_id: c for c in session.execute(select(ClassGroup).where(ClassGroup.college_id == cid)).scalars().all()}
        subjs = {s.subject_id: f"{s.subject_name} ({s.subject_code})" for s in session.execute(select(Subject).where(Subject.college_id == cid)).scalars().all()}
        sess_map = {s.session_id: s.session_name for s in session.execute(select(AcademicSession).where(AcademicSession.college_id == cid)).scalars().all()}
        mod_map = {m.model_id: m for m in session.execute(select(MLModelRegistry).where(MLModelRegistry.college_id == cid)).scalars().all()}
        int_by_pid = {
            int(iv.prediction_id): iv
            for iv in session.execute(select(Intervention).where(Intervention.college_id == cid, Intervention.prediction_id.is_not(None))).scalars().all()
        }

        q_low = search_student.strip().lower()
        rows = []
        for p in preds:
            if q_low and q_low not in str(p.student_code).lower():
                continue
            cg = cls_map.get(p.class_id)
            m = mod_map.get(p.model_id)
            iv = int_by_pid.get(int(p.prediction_id))
            conf_str = f"{float(p.confidence):.1f}%" if bool(getattr(p, "confidence_available", False)) else "N/A (Uncalibrated)"
            try:
                warns = json.loads(getattr(p, "reliability_warnings_json", "[]") or "[]")
            except Exception:
                warns = []
            rows.append({
                "prediction_id": int(p.prediction_id),
                "batch_id": p.batch_id or "Single",
                "student_code": p.student_code,
                "department_id": p.department_id,
                "department": depts.get(p.department_id, "N/A"),
                "class_id": p.class_id,
                "class_name": cg.class_name if cg else "N/A",
                "semester": cg.semester if cg else "N/A",
                "section": cg.section if cg else "N/A",
                "subject_id": p.subject_id,
                "subject": subjs.get(p.subject_id, "N/A"),
                "session_id": p.session_id,
                "academic_session": sess_map.get(p.session_id, "N/A"),
                "target_exam": getattr(p, "target_exam", "End-Semester Examination"),
                "attendance": float(p.attendance),
                "internal_1": float(p.internal_1),
                "internal_2": float(p.internal_2),
                "assignment": float(p.assignment),
                "quiz_marks": getattr(p, "quiz_marks", None),
                "practical": float(p.practical),
                "previous_performance": getattr(p, "previous_performance", None),
                "previous_backlogs": int(getattr(p, "previous_backlogs", 0) or 0),
                "overall_score": float(p.overall_score),
                "expected_final_marks": float(p.predicted_final_marks) if getattr(p, "expected_final_marks_available", False) and p.predicted_final_marks is not None else None,
                "predicted_category": p.predicted_category,
                "confidence_display": conf_str,
                "confidence_available": bool(getattr(p, "confidence_available", False)),
                "confidence_val": float(p.confidence) if bool(getattr(p, "confidence_available", False)) else None,
                "probabilities_json": p.prediction_probabilities or "{}",
                "feature_completeness_pct": float(getattr(p, "feature_completeness_pct", 100.0)),
                "model_id": p.model_id,
                "model_name": m.model_name if m else (p.explanation_method or "Unknown"),
                "model_version": getattr(p, "model_version", "") or (m.model_version if m else "Legacy"),
                "model_status": m.status if m else ("Removed" if p.model_id else "Policy Baseline"),
                "prediction_source": (
                    "Institutional Policy Baseline (Non-ML)"
                    if (p.model_id is None or str(getattr(p, "ml_category", "")) == "Policy Baseline")
                    else "ML Model"
                ),
                "explanation_method": getattr(p, "explanation_method", "") or "ML",
                "input_snapshot_json": getattr(p, "input_snapshot_json", "{}") or "{}",
                "dataset_version": getattr(p, "training_dataset_version", ""),
                "feature_schema_version": getattr(p, "feature_schema_version", ""),
                "target_policy_version": getattr(p, "target_policy_version", ""),
                "prediction_mode": getattr(p, "prediction_mode", "single"),
                "review_status": getattr(p, "review_status", "Pending Review"),
                "review_notes": getattr(p, "review_notes", ""),
                "intervention_id": int(iv.id) if iv else None,
                "intervention_status": iv.status if iv else "None",
                "reliability_notes": "; ".join(warns) if warns else "Normal range",
                "main_reason": p.main_reason,
                "data_cutoff_at": getattr(p, "data_cutoff_at", "") or p.created_at,
                "prediction_date": str(p.created_at)[:10],
                "created_at": p.created_at,
                "created_by": p.created_by,
            })
        return pd.DataFrame(rows)


def review_prediction_and_alert(
    auth_ctx: AuthContext,
    prediction_id: int,
    *,
    review_status: str,
    review_notes: str = "",
    create_intervention: bool = False,
    action_plan: str = "",
    follow_up_date: str = "",
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Faculty-only early-warning review & deduplicated mentoring intervention workflow.
    Prevents duplicate intervention alerts for the same prediction event (`prediction_id`).
    """
    if review_status not in REVIEW_STATUSES:
        raise ValueError(f"Unsupported review status '{review_status}'.")
    now_ts = utcnow_str()

    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["faculty"])
            pred = session.get(Prediction, int(prediction_id))
            if pred is None:
                raise ValueError("Prediction snapshot not found.")
            enforce_college_scope(actor, pred.college_id)
            if pred.class_id is None or pred.subject_id is None:
                raise PermissionError("Prediction is missing bound class/subject scope.")
            enforce_faculty_assignment(session, actor, int(pred.class_id), int(pred.subject_id))

            subj = session.get(Subject, int(pred.subject_id))
            subj_name = subj.subject_name if subj else "Subject"

            pred.review_status = review_status
            pred.reviewed_by_user_id = int(actor.user_id)
            pred.reviewed_at = now_ts
            if review_notes.strip():
                pred.review_notes = review_notes.strip()

            iv_id = None
            if create_intervention:
                clean_plan = str(action_plan or "").strip()
                if not clean_plan:
                    raise ValueError("A supportive intervention action plan is required before assigning mentoring.")
                existing_iv = session.execute(
                    select(Intervention).where(Intervention.prediction_id == int(pred.prediction_id))
                ).scalar_one_or_none()
                if existing_iv is not None:
                    raise ValueError(
                        f"Duplicate early-warning alert blocked: Intervention #{existing_iv.id} already exists for Prediction #{pred.prediction_id}."
                    )
                iv = Intervention(
                    college_id=int(pred.college_id),
                    dataset_id=None,
                    class_id=int(pred.class_id),
                    subject_id=int(pred.subject_id),
                    prediction_id=int(pred.prediction_id),
                    student_id=pred.student_code,
                    subject=subj_name,
                    faculty_name=actor.name or actor.username,
                    faculty_id=int(actor.user_id),
                    reason_for_intervention=review_notes.strip() or f"Faculty review of {pred.predicted_category} prediction ({pred.model_version})",
                    suggested_support=pred.main_reason,
                    action_plan=clean_plan,
                    follow_up_date=str(follow_up_date or "").strip(),
                    status="Open",
                    baseline_overall=float(pred.overall_score or 0.0),
                    latest_overall=float(pred.overall_score or 0.0),
                    baseline_attendance=float(pred.attendance or 0.0),
                    latest_attendance=float(pred.attendance or 0.0),
                    created_at=now_ts,
                    updated_at=now_ts,
                )
                session.add(iv)
                session.flush()
                iv_id = int(iv.id)
                pred.review_status = "Intervention Assigned"

            log_audit(
                session,
                actor.user_id,
                int(pred.college_id),
                "REVIEW_PREDICTION_ALERT",
                f"prediction_id={pred.prediction_id}, status={pred.review_status}, intervention_id={iv_id}",
            )
            return {
                "updated": True,
                "prediction_id": int(pred.prediction_id),
                "review_status": pred.review_status,
                "intervention_id": iv_id,
            }
    except IntegrityError:
        raise ValueError(f"Duplicate early-warning alert blocked for Prediction #{prediction_id}.")


def get_prediction_eval_policy(auth_ctx: AuthContext, session_id: Optional[int] = None, db_url: Optional[str] = None) -> dict[str, Any]:
    """Return institution-declared pre-exam prediction selection policy (prevents post-hoc cherry-picking)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        cs = session.execute(
            select(CollegeSetting).where(CollegeSetting.college_id == cid, CollegeSetting.key == "prediction_eval_policy_code")
        ).scalar_one_or_none()
        ar_stmt = select(ActualResult.result_id).where(ActualResult.college_id == cid)
        if session_id is not None:
            ar_stmt = ar_stmt.where(ActualResult.session_id == int(session_id))
        actual_cnt = len(session.execute(ar_stmt).all())
        rule = "earliest_pre_exam" if (cs is not None and float(cs.value) >= 0.5) else "latest_pre_exam"
        return {
            "selection_rule": rule,
            "locked": True,
            "can_modify": actual_cnt == 0,
            "actual_outcomes_count": int(actual_cnt),
            "updated_at": cs.updated_at if cs else None,
            "description": (
                "Earliest strictly pre-examination prediction per student-subject-exam"
                if rule == "earliest_pre_exam"
                else "Latest strictly pre-examination prediction per student-subject-exam"
            ),
        }


def set_prediction_eval_policy(
    auth_ctx: AuthContext,
    selection_rule: str,
    session_id: Optional[int] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Principal-only governance action to pre-declare Actual-vs-Predicted selection policy before outcomes exist."""
    if selection_rule not in ("latest_pre_exam", "earliest_pre_exam"):
        raise ValueError("selection_rule must be 'latest_pre_exam' or 'earliest_pre_exam'.")
    now_ts = utcnow_str()
    code_val = 1.0 if selection_rule == "earliest_pre_exam" else 0.0
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        cid = int(actor.college_id)
        ar_stmt = select(ActualResult.result_id).where(ActualResult.college_id == cid)
        if session_id is not None:
            ar_stmt = ar_stmt.where(ActualResult.session_id == int(session_id))
        existing_outcomes = session.execute(ar_stmt).all()
        if existing_outcomes:
            raise ValueError(
                "Pre-declared evaluation selection policy is locked and cannot be modified retrospectively "
                f"because {len(existing_outcomes)} ActualResult outcome(s) already exist for this cohort."
            )
        cs = session.execute(
            select(CollegeSetting).where(CollegeSetting.college_id == cid, CollegeSetting.key == "prediction_eval_policy_code")
        ).scalar_one_or_none()
        if cs is None:
            cs = CollegeSetting(college_id=cid, key="prediction_eval_policy_code", value=code_val, updated_at=now_ts)
            session.add(cs)
        else:
            cs.value = code_val
            cs.updated_at = now_ts
        log_audit(session, actor.user_id, cid, "SET_PREDICTION_EVAL_POLICY", f"selection_rule={selection_rule}")
        return {"selection_rule": selection_rule, "can_modify": True, "updated_at": now_ts}


def record_actual_outcome(
    auth_ctx: AuthContext,
    *,
    class_id: int,
    subject_id: int,
    student_id_or_code: str,
    final_marks: float,
    actual_category: Optional[str] = None,
    session_id: Optional[int] = None,
    target_exam: str = "End-Semester Examination",
    target_exam_date: Optional[str] = None,
    outcome_source: str = "manual_entry",
    recorded_at: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Record genuine post-examination outcome for Actual vs Predicted evaluation.
    Does NOT automatically retrain or activate any ML model.
    """
    f_marks = _safe_float(final_marks)
    if f_marks is None or f_marks < 0.0 or f_marks > 100.0:
        raise ValueError("Genuine final examination marks must be between 0 and 100.")
    now_utc = utcnow_str()
    if target_exam_date is not None and str(target_exam_date).strip():
        t_ed = str(target_exam_date).strip()
        try:
            datetime.strptime(t_ed[:10], "%Y-%m-%d")
        except ValueError:
            raise ValueError("Target examination date must follow YYYY-MM-DD format.")
        # Normalize bare YYYY-MM-DD cleanly for lexical timestamp comparisons
        if len(t_ed) == 10:
            t_ed = f"{t_ed} 00:00:00"
        if t_ed[:10] > now_utc[:10] or (t_ed[11:] != "00:00:00" and t_ed > now_utc):
            raise ValueError(
                f"Premature examination outcome rejected: target_exam_date '{t_ed[:10]}' is in the future "
                f"(current UTC date '{now_utc[:10]}')."
            )
    else:
        t_ed = None

    if recorded_at is not None and str(recorded_at).strip():
        rec_ts = str(recorded_at).strip()
        try:
            datetime.strptime(rec_ts[:10], "%Y-%m-%d")
        except ValueError:
            raise ValueError("recorded_at timestamp must start with YYYY-MM-DD.")
        if rec_ts[:10] > now_utc[:10] or (len(rec_ts) > 10 and rec_ts > now_utc):
            raise ValueError(
                f"Premature examination outcome rejected: recorded_at '{rec_ts}' cannot be in the future "
                f"(current timestamp '{now_utc}')."
            )

    anon_sid = anonymize_student_code(str(student_id_or_code or "").strip(), db_url=db_url)
    if anon_sid == "S-0000":
        raise ValueError("Valid student identifier is required.")

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        scope_meta = _resolve_scope_details_in_session(session, actor, class_id, subject_id, session_id=session_id)
        cid = scope_meta["college_id"]

        stu = session.execute(
            select(Student).where(
                Student.college_id == cid,
                Student.class_id == int(class_id),
                Student.student_code == anon_sid,
            )
        ).scalar_one_or_none()
        if stu is None:
            raise ValueError(f"Student '{anon_sid}' is not enrolled in {scope_meta['class_name']}.")

        thresholds = get_college_thresholds(college_id=cid, db_url=db_url)
        pol_stmt = ml_pipeline.get_labelling_policy_statement(thresholds)
        pol_ver = hashlib.sha256(pol_stmt.encode("utf-8")).hexdigest()[:16]

        resolved_cat = str(actual_category or "").strip()
        if resolved_cat in ("Good", "Average", "At Risk"):
            cat_basis = "verified_exam_grade"
        else:
            # Derive from institutional thresholds cleanly using final marks + latest student attendance if available
            att_val = 75.0
            rec_obj = session.execute(
                select(AcademicRecord)
                .where(
                    AcademicRecord.college_id == cid,
                    AcademicRecord.student_id == stu.student_id,
                    AcademicRecord.subject_id == int(subject_id),
                )
                .order_by(AcademicRecord.record_id.desc())
            ).scalars().first()
            if rec_obj is not None:
                att_val = float(rec_obj.attendance)
            resolved_cat = ml_pipeline.derive_policy_label(att_val, float(f_marks), thresholds)
            cat_basis = "policy_derived_from_exam_and_attendance"

        # Look for matching AcademicRecord if table has FK NOT NULL on legacy DBs; create/reuse cleanly
        rec_obj = session.execute(
            select(AcademicRecord)
            .where(
                AcademicRecord.college_id == cid,
                AcademicRecord.student_id == stu.student_id,
                AcademicRecord.subject_id == int(subject_id),
            )
            .order_by(AcademicRecord.record_id.desc())
        ).scalars().first()

        now_ts = recorded_at or utcnow_str()
        existing = None
        if rec_obj is not None:
            existing = session.execute(
                select(ActualResult).where(ActualResult.record_id == int(rec_obj.record_id))
            ).scalar_one_or_none()
        if existing is None:
            existing = session.execute(
                select(ActualResult).where(
                    ActualResult.college_id == cid,
                    ActualResult.student_code == anon_sid,
                    ActualResult.subject_id == int(subject_id),
                    ActualResult.session_id == scope_meta["session_id"],
                    ActualResult.target_exam == target_exam,
                )
            ).scalar_one_or_none()

        if existing is not None:
            existing.final_marks = float(f_marks)
            existing.performance_label = resolved_cat
            existing.recorded_by_user_id = int(actor.user_id)
            existing.outcome_source = outcome_source
            existing.outcome_category_basis = cat_basis
            existing.target_exam_date = t_ed
            existing.target_policy_version = pol_ver
            existing.recorded_at = now_ts
            session.flush()
            res_id = int(existing.result_id)
        else:
            ar_obj = ActualResult(
                college_id=cid,
                record_id=int(rec_obj.record_id) if rec_obj is not None else None,
                student_code=anon_sid,
                department_id=scope_meta["department_id"],
                class_id=int(class_id),
                subject_id=int(subject_id),
                session_id=scope_meta["session_id"],
                target_exam=target_exam or "End-Semester Examination",
                target_exam_date=t_ed,
                final_marks=float(f_marks),
                performance_label=resolved_cat,
                recorded_by_user_id=int(actor.user_id),
                outcome_source=outcome_source,
                outcome_category_basis=cat_basis,
                target_policy_version=pol_ver,
                recorded_at=now_ts,
            )
            session.add(ar_obj)
            session.flush()
            res_id = int(ar_obj.result_id)

        log_audit(
            session,
            actor.user_id,
            cid,
            "RECORD_ACTUAL_OUTCOME",
            f"result_id={res_id}, student={anon_sid}, subject={scope_meta['subject_name']}, marks={f_marks}, label={resolved_cat}, exam_date={t_ed or 'N/A'}",
        )
        return {
            "result_id": res_id,
            "student_code": anon_sid,
            "final_marks": float(f_marks),
            "actual_category": resolved_cat,
            "outcome_category_basis": cat_basis,
            "target_exam_date": t_ed,
            "recorded_at": now_ts,
            "target_policy_version": pol_ver,
        }


def import_actual_outcomes_df(
    auth_ctx: AuthContext,
    raw_df: pd.DataFrame,
    *,
    class_id: int,
    subject_id: int,
    session_id: Optional[int] = None,
    target_exam: str = "End-Semester Examination",
    target_exam_date: Optional[str] = None,
    recorded_at: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Import batch post-examination final marks & genuine outcomes safely."""
    if raw_df is None or raw_df.empty:
        return {"saved": 0, "errors": ["Uploaded actual outcomes sheet has no rows."]}

    cols_l = {str(c).strip().lower(): str(c) for c in raw_df.columns}
    id_col = next((orig for low, orig in cols_l.items() if any(k in low for k in ("student_id", "student id", "roll", "code"))), None)
    marks_col = next((orig for low, orig in cols_l.items() if any(k in low for k in ("final_marks", "final marks", "exam_marks", "marks"))), None)
    cat_col = next((orig for low, orig in cols_l.items() if any(k in low for k in ("performance_label", "actual_category", "category", "label"))), None)
    if not id_col or not marks_col:
        return {"saved": 0, "errors": ["Actual outcomes file must include 'Student_ID' and 'Final_Marks' columns."]}

    saved = 0
    errors: list[str] = []
    for idx, (_, row) in enumerate(raw_df.iterrows(), start=2):
        raw_sid = str(row.get(id_col) or "").strip()
        f_val = _safe_float(row.get(marks_col))
        cat_val = str(row.get(cat_col) or "").strip() if cat_col else None
        try:
            if not raw_sid or is_legacy_16bit_student_code(raw_sid):
                raise ValueError(f"Invalid or legacy 16-bit Student_ID '{raw_sid}'.")
            if f_val is None:
                raise ValueError("Blank or non-numeric Final_Marks.")
            record_actual_outcome(
                auth_ctx,
                class_id=class_id,
                subject_id=subject_id,
                student_id_or_code=raw_sid,
                final_marks=f_val,
                actual_category=cat_val,
                session_id=session_id,
                target_exam=target_exam,
                target_exam_date=target_exam_date,
                outcome_source="csv_import",
                recorded_at=recorded_at,
                db_url=db_url,
            )
            saved += 1
        except Exception as exc:
            errors.append(f"Row {idx} ({raw_sid}): {exc}")
    return {"saved": saved, "errors": errors}


def evaluate_actual_vs_predicted(
    auth_ctx: AuthContext,
    *,
    department_id: Optional[int] = None,
    class_id: Optional[int] = None,
    subject_id: Optional[int] = None,
    session_id: Optional[int] = None,
    target_exam: Optional[str] = None,
    selection_rule: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Strictly evaluate post-examination outcomes against pre-examination predictions
    using the institution's pre-declared deterministic temporal cutoff rule (`latest_pre_exam`
    or `earliest_pre_exam`) verified against BOTH target exam date (when set) and outcome recording date.
    Never cherry-picks best accuracy after seeing actual outcomes.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        cs_pol = session.execute(
            select(CollegeSetting).where(CollegeSetting.college_id == cid, CollegeSetting.key == "prediction_eval_policy_code")
        ).scalar_one_or_none()
        inst_rule = "earliest_pre_exam" if (cs_pol is not None and float(cs_pol.value) >= 0.5) else "latest_pre_exam"
        eff_rule = selection_rule if selection_rule is not None else inst_rule
        if eff_rule not in ("latest_pre_exam", "earliest_pre_exam"):
            raise ValueError("selection_rule must be 'latest_pre_exam' or 'earliest_pre_exam'.")

        stmt = select(ActualResult).where(ActualResult.college_id == cid)
        if role == "hod":
            d_id = int(actor.department_id or -1)
            stmt = stmt.where(ActualResult.department_id == d_id)
        elif role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid,
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            if not assigns:
                return {"matched_df": pd.DataFrame(), "metrics": None, "warnings": ["No active subject assignments."]}
            sub_ids = {int(fa.subject_id) for fa in assigns if fa.subject_id is not None}
            stmt = stmt.where(ActualResult.subject_id.in_(sub_ids))

        if department_id is not None:
            stmt = stmt.where(ActualResult.department_id == int(department_id))
        if class_id is not None:
            stmt = stmt.where(ActualResult.class_id == int(class_id))
        if subject_id is not None:
            stmt = stmt.where(ActualResult.subject_id == int(subject_id))
        if session_id is not None:
            stmt = stmt.where(ActualResult.session_id == int(session_id))
        if target_exam:
            stmt = stmt.where(ActualResult.target_exam == target_exam)

        actuals = session.execute(stmt.order_by(ActualResult.result_id.desc())).scalars().all()
        if not actuals:
            return {"matched_df": pd.DataFrame(), "metrics": None, "warnings": []}

        # Preload candidate predictions scoped cleanly
        preds = session.execute(
            select(Prediction)
            .where(Prediction.college_id == cid, Prediction.subject_id.is_not(None))
            .order_by(Prediction.created_at.asc(), Prediction.prediction_id.asc())
        ).scalars().all()

        subjs = {s.subject_id: f"{s.subject_name} ({s.subject_code})" for s in session.execute(select(Subject).where(Subject.college_id == cid)).scalars().all()}
        sess_map = {s.session_id: s.session_name for s in session.execute(select(AcademicSession).where(AcademicSession.college_id == cid)).scalars().all()}

        # Index predictions by (student_code, subject_id, session_id)
        pred_idx: dict[tuple[str, int, int], list[Prediction]] = {}
        for p in preds:
            key = (str(p.student_code), int(p.subject_id or 0), int(p.session_id or 0))
            pred_idx.setdefault(key, []).append(p)

        matched_rows: list[dict[str, Any]] = []
        skipped_no_pre_exam = 0

        for ar in actuals:
            s_code = ar.student_code
            subj_k = int(ar.subject_id or 0)
            sess_k = int(ar.session_id or 0)
            if (not s_code or not subj_k) and ar.record_id:
                rec_obj = session.get(AcademicRecord, int(ar.record_id))
                if rec_obj:
                    stu_obj = session.get(Student, int(rec_obj.student_id))
                    s_code = stu_obj.student_code if stu_obj else s_code
                    subj_k = int(rec_obj.subject_id)
            if not s_code or not subj_k:
                continue

            cands = pred_idx.get((str(s_code), subj_k, sess_k), [])
            # Enforce strict temporal cutoff against BOTH target_exam_date (if set) AND recorded_at
            eff_exam_cutoff = (
                min(str(ar.target_exam_date), str(ar.recorded_at))
                if getattr(ar, "target_exam_date", None)
                else str(ar.recorded_at)
            )
            pre_exam_cands = [
                p for p in cands
                if (getattr(p, "data_cutoff_at", "") or p.created_at) <= eff_exam_cutoff
                and p.created_at <= eff_exam_cutoff
                and (not ar.target_exam or not getattr(p, "target_exam", "") or p.target_exam == ar.target_exam)
            ]
            if not pre_exam_cands:
                skipped_no_pre_exam += 1
                continue

            chosen_pred = pre_exam_cands[-1] if eff_rule == "latest_pre_exam" else pre_exam_cands[0]
            matched = str(chosen_pred.predicted_category) == str(ar.performance_label)
            matched_rows.append({
                "student_code": str(s_code),
                "subject": subjs.get(subj_k, "N/A"),
                "academic_session": sess_map.get(sess_k, "N/A"),
                "target_exam": ar.target_exam,
                "target_exam_date": getattr(ar, "target_exam_date", None) or "Not specified",
                "prediction_id": int(chosen_pred.prediction_id),
                "model_version": getattr(chosen_pred, "model_version", "") or "Legacy",
                "prediction_source": (
                    "Institutional Policy Baseline (Non-ML)"
                    if (chosen_pred.model_id is None or str(getattr(chosen_pred, "ml_category", "")) == "Policy Baseline")
                    else "ML Model"
                ),
                "predicted_category": str(chosen_pred.predicted_category),
                "actual_category": str(ar.performance_label),
                "outcome_category_basis": getattr(ar, "outcome_category_basis", "actual_exam_marks") or "actual_exam_marks",
                "actual_final_marks": float(ar.final_marks),
                "match_status": "Match" if matched else "Mismatch",
                "is_match": matched,
                "prediction_cutoff_at": getattr(chosen_pred, "data_cutoff_at", "") or chosen_pred.created_at,
                "outcome_recorded_at": ar.recorded_at,
                "target_policy_version": ar.target_policy_version or "N/A",
            })

    matched_df = pd.DataFrame(matched_rows)
    if matched_df.empty:
        warns = [f"{skipped_no_pre_exam} actual outcome(s) had no strictly pre-examination prediction before outcome date."] if skipped_no_pre_exam else []
        return {"matched_df": matched_df, "metrics": None, "warnings": warns}

    y_true = matched_df["actual_category"].tolist()
    y_pred = matched_df["predicted_category"].tolist()
    labels = ["Good", "Average", "At Risk"]
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4)
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec_arr[i]), 4),
            "recall": round(float(rec_arr[i]), 4),
            "f1": round(float(f1_arr[i]), 4),
            "support": int(sup_arr[i]),
        }
        for i, lbl in enumerate(labels)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    correct_n = int(matched_df["is_match"].sum())
    total_n = int(len(matched_df))

    warns = []
    if total_n < 15:
        warns.append(f"Small post-examination evaluation sample (n={total_n} < 15); interpret precision/recall cautiously.")
    if skipped_no_pre_exam > 0:
        warns.append(f"Excluded {skipped_no_pre_exam} record(s) without strictly pre-examination prediction timestamps.")

    return {
        "matched_df": matched_df,
        "metrics": {
            "sample_count": total_n,
            "correct_count": correct_n,
            "incorrect_count": total_n - correct_n,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "at_risk_recall": per_class["At Risk"]["recall"],
            "per_class": per_class,
            "confusion_matrix": cm,
            "labels": labels,
            "selection_rule": eff_rule,
            "institutional_policy_rule": inst_rule,
        },
        "warnings": warns,
    }


def generate_prediction_report_downloads(
    auth_ctx: AuthContext,
    report_title: str,
    df: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, bytes]:
    """Generate formula-sanitized CSV, Excel, and formatted PDF bytes with scope/model/limitation metadata."""
    with get_session(meta.get("db_url")) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])

    safe_df = sanitize_df_for_spreadsheet(df)
    csv_bytes = safe_df.to_csv(index=False).encode("utf-8")
    xlsx_bytes = dataframe_to_excel_bytes(safe_df, report_title[:30])
    pdf_meta = {
        "college_name": meta.get("college_name", "SISTec-R"),
        "faculty_name": meta.get("actor_name", "Authorized User"),
        "session": meta.get("session", "All Sessions"),
        "class_name": meta.get("class_name", "All Classes"),
        "subject": meta.get("subject", "All Subjects"),
        "model_version": f"{meta.get('model_version', 'N/A')} | Source: {meta.get('dataset_source', 'Scoped DB')}",
        "generated_at": f"{utcnow_str()} (Estimates only — Predictions vs Actual Outcomes separated)",
    }
    pdf_bytes = dataframe_to_pdf_bytes(report_title, pdf_meta, safe_df)
    return {"csv": csv_bytes, "xlsx": xlsx_bytes, "pdf": pdf_bytes}
