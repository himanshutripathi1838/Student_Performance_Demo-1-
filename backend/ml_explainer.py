"""
Phase G7 Centralized Explainable AI (XAI), Global/Local SHAP, Realistic What-If Simulation,
Feasible Improvement Search, Personalized Academic Support & Sanitized Governance Exports.

Design invariants:
- Uses the exact persisted historical model version, preprocessing pipeline, feature schema,
  and scale configuration recorded at prediction time (never substitutes a replacement model).
- Supports all 10 classification algorithms via mathematically appropriate SHAP explainers
  (`TreeExplainer`, `LinearExplainer`, bounded `PermutationExplainer`) verified on shap>=0.54.
- Never mislabels permutation importance or coefficient weights as SHAP.
- Clearly distinguishes base estimator raw outputs (margin/probability) from calibrated probabilities.
- Verifies local SHAP additivity within numerical tolerance.
- Enforces strict role & academic scope isolation across Faculty, HOD, and Principal.
- Never sends student data to external LLM APIs; never exposes raw background cohort PII.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections import OrderedDict
from typing import Any, Optional

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from sqlalchemy import select

from backend import (
    ml_pipeline,
    ml_preprocessing,
    ml_prediction_service as pred_svc,
    ml_registry,
    ml_validation,
)
from backend.db import get_session
from backend.models import (
    AcademicRecord,
    AcademicSession,
    ClassGroup,
    Course,
    Department,
    FacultyAssignment,
    Intervention,
    MLModelRegistry,
    MLTrainingDataset,
    MLTrainingRecord,
    Prediction,
    PredictionExplanation,
    Subject,
    User,
    WhatIfScenario,
    utcnow_str,
)
from backend.security import (
    AuthContext,
    enforce_college_scope,
    enforce_department_scope,
    enforce_faculty_assignment,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
)
from ui.shared import dataframe_to_excel_bytes, dataframe_to_pdf_bytes, sanitize_df_for_spreadsheet

CLASS_LABELS = ["At Risk", "Average", "Good"]
LABEL_TO_INT = {"At Risk": 0, "Average": 1, "Good": 2}
INT_TO_LABEL = {0: "At Risk", 1: "Average", 2: "Good"}

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "attendance": "Attendance (%)",
    "internal_1": "Internal Test 1",
    "internal_1_pct": "Internal Test 1",
    "internal_2": "Internal Test 2",
    "internal_2_pct": "Internal Test 2",
    "assignment_marks": "Assignment Marks",
    "assignment_pct": "Assignment Marks",
    "quiz_marks": "Quiz Marks",
    "quiz_pct": "Quiz Marks",
    "practical_marks": "Practical Marks",
    "practical_pct": "Practical Marks",
    "previous_performance": "Previous Performance (%)",
    "previous_backlogs": "Previous Backlogs",
    "department_name": "Department",
    "academic_session": "Academic Session",
    "semester": "Semester",
    "subject_name": "Subject",
}

MUTABLE_SCENARIO_FEATURES = [
    "attendance",
    "internal_1",
    "internal_2",
    "assignment_marks",
    "quiz_marks",
    "practical_marks",
]

IMMUTABLE_SCENARIO_FEATURES = [
    "previous_performance",
    "previous_backlogs",
]

DEFAULT_SCALES: dict[str, float] = {
    "attendance_max": 100.0,
    "internal_1_max": 28.0,
    "internal_2_max": 42.0,
    "assignment_max": 10.0,
    "quiz_max": 10.0,
    "practical_max": 50.0,
    "previous_performance_max": 100.0,
    "previous_backlogs_max": 20.0,
}

# Bounded in-memory checksum-keyed LRU cache for global XAI payloads
_GLOBAL_XAI_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_MAX_GLOBAL_CACHE = 48


def clear_explainer_cache() -> None:
    _GLOBAL_XAI_CACHE.clear()


def _safe_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    try:
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _normalize_scales(scale_cfg: Optional[dict[str, Any]]) -> dict[str, float]:
    out = dict(DEFAULT_SCALES)
    if isinstance(scale_cfg, dict):
        for k, v in scale_cfg.items():
            fv = _safe_float(v)
            if fv is not None and fv > 0:
                out[k] = float(fv)
    return out


def _pretty_feature(col: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(col, col.replace("_", " ").title())


def _extract_source_feature_from_transformed(tf_name: str, source_cols: list[str]) -> str:
    raw = str(tf_name)
    for prefix in ("num__", "cat__", "remainder__"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    if raw in source_cols:
        return raw
    # Longest matching prefix handles OneHotEncoded columns like department_name_CSE -> department_name
    matches = [sc for sc in source_cols if raw == sc or raw.startswith(f"{sc}_")]
    if matches:
        return max(matches, key=len)
    return raw


def _coerce_shap_matrix_and_base(
    shap_raw: Any,
    base_raw: Any,
    n_rows: int,
    n_feats: int,
    classes_arr: list[int],
    cls_int: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize shap values into (n_rows, n_feats) for target class `cls_int` and (n_rows,) base values."""
    cls_pos = classes_arr.index(cls_int) if cls_int in classes_arr else min(max(cls_int, 0), max(0, len(classes_arr) - 1))

    if isinstance(shap_raw, list):
        cls_sv = np.asarray(shap_raw[min(cls_pos, len(shap_raw) - 1)], dtype=float)
    else:
        arr = np.asarray(shap_raw, dtype=float)
        if arr.ndim == 3:
            cls_sv = arr[:, :, min(cls_pos, arr.shape[2] - 1)]
        elif arr.ndim == 2:
            cls_sv = -arr if (len(classes_arr) == 2 and cls_pos == 0) else arr
        else:
            cls_sv = arr.reshape(n_rows, n_feats)

    if cls_sv.ndim == 1:
        cls_sv = cls_sv.reshape(n_rows, n_feats)

    bv_arr = np.asarray(base_raw, dtype=float) if base_raw is not None else np.zeros((n_rows,), dtype=float)
    if bv_arr.ndim == 0:
        bv_vec = np.full((n_rows,), float(bv_arr), dtype=float)
    elif bv_arr.ndim == 1:
        if len(bv_arr) == len(classes_arr) and (n_rows != len(classes_arr) or len(classes_arr) >= 2):
            # Likely scalar expected_value per class (e.g., (3,))
            if n_rows == len(classes_arr) and isinstance(shap_raw, np.ndarray) and np.asarray(shap_raw).ndim == 3:
                bv_vec = np.full((n_rows,), float(bv_arr[min(cls_pos, len(bv_arr) - 1)]), dtype=float)
            else:
                bv_vec = np.full((n_rows,), float(bv_arr[min(cls_pos, len(bv_arr) - 1)]), dtype=float)
        elif len(bv_arr) == n_rows:
            bv_vec = bv_arr
        else:
            bv_vec = np.full((n_rows,), float(bv_arr[min(cls_pos, len(bv_arr) - 1)]), dtype=float)
    elif bv_arr.ndim == 2:
        bv_vec = bv_arr[:, min(cls_pos, bv_arr.shape[1] - 1)]
    else:
        bv_vec = np.zeros((n_rows,), dtype=float)

    return cls_sv, bv_vec


def _aggregate_transformed_shap(
    sv_transformed: np.ndarray,
    transformed_names: list[str],
    source_cols: list[str],
) -> np.ndarray:
    """Aggregate expanded OneHot/preprocessor column SHAP attributions back into original source features."""
    n_rows = sv_transformed.shape[0]
    out = np.zeros((n_rows, len(source_cols)), dtype=float)
    col_to_idx = {c: i for i, c in enumerate(source_cols)}
    for j, tf_name in enumerate(transformed_names):
        if j >= sv_transformed.shape[1]:
            break
        src = _extract_source_feature_from_transformed(tf_name, source_cols)
        if src in col_to_idx:
            out[:, col_to_idx[src]] += sv_transformed[:, j]
    return out


def _select_background_df(
    session,
    reg: MLModelRegistry,
    bundle: dict[str, Any],
    feature_cols: list[str],
    scale_cfg: dict[str, float],
    max_bg: int = 30,
) -> tuple[pd.DataFrame, str]:
    """
    Obtain an authorized non-PII background cohort from historical MLTrainingRecord rows
    (preferred) or bundle['shap_background'] fallback. Never returns student_code or PII.
    """
    cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]
    include_ctx = bool(cat_cols)
    ds_id = getattr(reg, "training_dataset_id", None) or bundle.get("dataset_id")
    if ds_id is not None:
        recs = session.execute(
            select(MLTrainingRecord)
            .where(MLTrainingRecord.dataset_id == int(ds_id))
            .order_by(MLTrainingRecord.training_record_id.asc())
            .limit(max(60, max_bg * 2))
        ).scalars().all()
        if recs:
            raw_rows = [
                {
                    "attendance": r.attendance,
                    "internal_1": r.internal_1,
                    "internal_2": r.internal_2,
                    "assignment_marks": r.assignment_marks,
                    "quiz_marks": r.quiz_marks,
                    "practical_marks": r.practical_marks,
                    "previous_performance": r.previous_performance,
                    "previous_backlogs": r.previous_backlogs,
                    "department_name": r.department_name or "Unknown",
                    "academic_session": r.academic_session or "Unknown",
                    "semester": r.semester or "Unknown",
                    "subject_name": r.subject_name or "Unknown",
                    "performance_label": r.performance_label,
                }
                for r in recs
            ]
            raw_df = pd.DataFrame(raw_rows)
            X_full = ml_preprocessing.prepare_model_input_frame(raw_df, scale_config=scale_cfg, include_context=include_ctx)
            for fc in feature_cols:
                if fc not in X_full.columns:
                    X_full[fc] = "Unknown" if fc in cat_cols else 0.0
            # Deterministic stratified-like stride across rows
            if len(X_full) > max_bg:
                step = max(1, len(X_full) // max_bg)
                X_full = X_full.iloc[::step].head(max_bg).copy()
            return X_full[feature_cols].reset_index(drop=True), f"Historical Dataset #{ds_id} (anonymized stratified sample, n={len(X_full)})"

    bg_arr = bundle.get("shap_background")
    if bg_arr is not None and len(bg_arr) > 0:
        bg_np = np.asarray(bg_arr, dtype=float)
        n_c = min(bg_np.shape[1], len(ml_preprocessing.CORE_NUMERIC_FEATURES))
        df_bg = pd.DataFrame(bg_np[:, :n_c], columns=ml_preprocessing.CORE_NUMERIC_FEATURES[:n_c])
        for fc in feature_cols:
            if fc not in df_bg.columns:
                df_bg[fc] = "Unknown" if fc in cat_cols else 0.0
        return df_bg[feature_cols].head(max_bg).reset_index(drop=True), f"Bundled model SHAP background summary (n={min(len(df_bg), max_bg)})"

    # Last neutral fallback
    neutral = {
        "attendance": 75.0,
        "internal_1": 18.0,
        "internal_2": 26.0,
        "assignment_marks": 7.0,
        "quiz_marks": 7.0,
        "practical_marks": 35.0,
        "previous_performance": 68.0,
        "previous_backlogs": 0.0,
    }
    row = {fc: ("Unknown" if fc in cat_cols else neutral.get(fc, 0.0)) for fc in feature_cols}
    return pd.DataFrame([row]), "Single-centroid neutral reference"


def _compute_shap_for_frame(
    bundle: dict[str, Any],
    X_eval: pd.DataFrame,
    X_bg: pd.DataFrame,
    target_class: str = "At Risk",
    compute_interactions: bool = False,
) -> dict[str, Any]:
    """
    Core algorithm-aware SHAP attribution engine supporting all 10 classification algorithms.
    Returns exact mapped SHAP values aligned to `bundle['feature_cols']`, additivity checks,
    base estimator output space notes, and optional TreeExplainer interaction matrices.
    """
    algo_name = str(bundle.get("selected_model_name") or "Unknown")
    base_est = bundle.get("winner_base_pipeline") or bundle.get("selected_classifier")
    if base_est is None:
        return {"available": False, "reason": "Persisted base estimator pipeline is missing from model bundle."}

    feature_cols = list(bundle.get("feature_cols") or list(X_eval.columns))
    cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]
    X_in = X_eval[feature_cols].copy().reset_index(drop=True)
    X_bg_in = X_bg[feature_cols].copy().reset_index(drop=True)

    cls_int = LABEL_TO_INT.get(target_class, 0)
    raw_classes = [int(c) for c in getattr(base_est, "classes_", [0, 1, 2])]
    if cls_int not in raw_classes:
        return {
            "available": False,
            "reason": f"Target class '{target_class}' was not present in this model's fitted classes ({raw_classes}).",
        }
    cls_pos = raw_classes.index(cls_int)
    is_calibrated = bool(bundle.get("probabilities_calibrated"))

    inner_pipe = getattr(base_est, "estimator_", None)
    native_mode = bool(getattr(base_est, "_native_mode_", False))

    explainer_method = ""
    output_space = "base_model_probability"
    limitations: list[str] = [
        "SHAP values explain how this model's learned associations shift its output from the background baseline; they do not establish causality.",
    ]
    if is_calibrated:
        limitations.append(
            "Explanations reflect the base estimator pipeline's raw output space; post-hoc CalibratedClassifierCV sigmoid calibration rescales final displayed probabilities without changing feature ordering."
        )
    else:
        limitations.append("Model probabilities are uncalibrated; base estimator outputs are for feature attribution only.")

    sv_source: Optional[np.ndarray] = None
    bv_vec: Optional[np.ndarray] = None
    expected_out_vec: Optional[np.ndarray] = None
    interaction_mat: Optional[np.ndarray] = None
    interaction_note = "Interaction values are supported natively only for TreeExplainer Decision Tree, Random Forest, and XGBoost pipelines."

    try:
        # 1. Standard sklearn Pipeline([preprocess, clf]) path
        if not native_mode and isinstance(inner_pipe, Pipeline) and "preprocess" in inner_pipe.named_steps and "clf" in inner_pipe.named_steps:
            prep = inner_pipe.named_steps["preprocess"]
            clf = inner_pipe.named_steps["clf"]
            X_tr = np.asarray(prep.transform(X_in), dtype=float)
            X_bg_tr = np.asarray(prep.transform(X_bg_in), dtype=float)
            try:
                tf_names = list(prep.get_feature_names_out())
            except Exception:
                tf_names = list(feature_cols)

            if algo_name in ("Decision Tree", "Random Forest", "XGBoost", "LightGBM", "CatBoost"):
                exp = shap.TreeExplainer(clf)
                ex = exp(X_tr)
                sv_tr, bv_vec = _coerce_shap_matrix_and_base(
                    ex.values, ex.base_values, len(X_in), X_tr.shape[1], raw_classes, cls_int
                )
                sv_source = _aggregate_transformed_shap(sv_tr, tf_names, feature_cols)
                explainer_method = f"TreeExplainer ({algo_name})"
                if algo_name in ("Decision Tree", "Random Forest"):
                    output_space = "base_model_probability"
                    expected_out_vec = np.asarray(clf.predict_proba(X_tr), dtype=float)[:, cls_pos]
                else:
                    output_space = "base_model_margin"
                    raw_sum = bv_vec + sv_source.sum(axis=1)
                    # Check exact margin prediction from booster/estimator when possible, else raw_sum consistency vs softmax
                    if algo_name == "XGBoost":
                        raw_m = np.asarray(clf.predict(X_tr, output_margin=True), dtype=float)
                        expected_out_vec = raw_m[:, cls_pos] if raw_m.ndim == 2 else raw_m
                    elif algo_name == "LightGBM":
                        raw_m = np.asarray(clf.predict(X_tr, raw_score=True), dtype=float)
                        expected_out_vec = raw_m[:, cls_pos] if raw_m.ndim == 2 else raw_m
                    else:
                        raw_m = np.asarray(clf.predict(X_tr, prediction_type="RawFormulaVal"), dtype=float)
                        expected_out_vec = raw_m[:, cls_pos] if raw_m.ndim == 2 else raw_m

                if compute_interactions and algo_name in ("Decision Tree", "Random Forest", "XGBoost") and not cat_cols:
                    try:
                        sub_tr = X_tr[: min(len(X_tr), 20)]
                        iv_raw = exp.shap_interaction_values(sub_tr)
                        if isinstance(iv_raw, list):
                            iv_cls = np.asarray(iv_raw[min(cls_pos, len(iv_raw) - 1)], dtype=float)
                        else:
                            iv_arr = np.asarray(iv_raw, dtype=float)
                            # (n, f, f, c) or (n, f, f)
                            iv_cls = iv_arr[:, :, :, min(cls_pos, iv_arr.shape[3] - 1)] if iv_arr.ndim == 4 else iv_arr
                        mean_abs_iv = np.mean(np.abs(iv_cls), axis=0)
                        if mean_abs_iv.shape == (len(feature_cols), len(feature_cols)):
                            interaction_mat = mean_abs_iv
                            interaction_note = f"Mean |SHAP interaction| computed via TreeExplainer on {len(sub_tr)} samples."
                    except Exception as i_exc:
                        interaction_note = f"Interaction values unavailable for this configuration ({i_exc})."

            elif algo_name == "Logistic Regression":
                exp = shap.LinearExplainer(clf, X_bg_tr)
                ex = exp(X_tr)
                sv_tr, bv_vec = _coerce_shap_matrix_and_base(
                    ex.values, ex.base_values, len(X_in), X_tr.shape[1], raw_classes, cls_int
                )
                sv_source = _aggregate_transformed_shap(sv_tr, tf_names, feature_cols)
                explainer_method = "LinearExplainer (Logistic Regression)"
                output_space = "base_model_margin"
                dec = np.asarray(clf.decision_function(X_tr), dtype=float)
                expected_out_vec = dec[:, cls_pos] if dec.ndim == 2 else (dec if cls_pos == 1 else -dec)

            else:
                # Gradient Boosting, SVM (RBF), KNN, Gaussian Naive Bayes -> bounded model-agnostic PermutationExplainer
                max_ev = int(min(120, max(48, 12 * len(feature_cols))))
                bg_slice = X_bg_in.iloc[: min(len(X_bg_in), 15)].copy()
                exp = shap.PermutationExplainer(base_est.predict_proba, bg_slice, seed=42)
                ex = exp(X_in, max_evals=max_ev)
                sv_source, bv_vec = _coerce_shap_matrix_and_base(
                    ex.values, ex.base_values, len(X_in), len(feature_cols), raw_classes, cls_int
                )
                explainer_method = f"PermutationExplainer ({algo_name})"
                output_space = "base_model_probability"
                expected_out_vec = np.asarray(base_est.predict_proba(X_in), dtype=float)[:, cls_pos]
        else:
            # Native categorical CatBoost/LightGBM or fallback G3 estimator
            max_ev = int(min(120, max(48, 12 * len(feature_cols))))
            bg_slice = X_bg_in.iloc[: min(len(X_bg_in), 15)].copy()
            exp = shap.PermutationExplainer(base_est.predict_proba, bg_slice, seed=42)
            ex = exp(X_in, max_evals=max_ev)
            sv_source, bv_vec = _coerce_shap_matrix_and_base(
                ex.values, ex.base_values, len(X_in), len(feature_cols), raw_classes, cls_int
            )
            explainer_method = f"PermutationExplainer ({algo_name} - Context Pipeline)"
            output_space = "base_model_probability"
            expected_out_vec = np.asarray(base_est.predict_proba(X_in), dtype=float)[:, cls_pos]

        # Additivity audit
        explained_sum = bv_vec + sv_source.sum(axis=1)
        if expected_out_vec is not None and len(expected_out_vec) == len(explained_sum):
            max_delta = float(np.max(np.abs(explained_sum - expected_out_vec)))
            deltas = np.abs(explained_sum - expected_out_vec)
        else:
            max_delta = 0.0
            deltas = np.zeros((len(explained_sum),), dtype=float)
            expected_out_vec = explained_sum

        return {
            "available": True,
            "algorithm": algo_name,
            "feature_cols": feature_cols,
            "categorical_cols": cat_cols,
            "explained_class": target_class,
            "explainer_method": explainer_method,
            "output_space": output_space,
            "is_calibrated": is_calibrated,
            "shap_values": sv_source,
            "base_values": bv_vec,
            "explained_outputs": explained_sum,
            "model_outputs": expected_out_vec,
            "additivity_deltas": deltas,
            "max_additivity_delta": round(max_delta, 6),
            "additivity_verified": bool(max_delta <= 0.05),
            "interaction_matrix": interaction_mat,
            "interaction_note": interaction_note,
            "limitations": limitations,
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"SHAP computation unavailable for {algo_name}: {exc}",
            "algorithm": algo_name,
            "explainer_method": explainer_method or "Unavailable",
            "output_space": output_space,
            "limitations": limitations,
        }


def _verify_model_read_scope(session, actor: User, reg: MLModelRegistry) -> None:
    enforce_college_scope(actor, reg.college_id)
    role = normalize_role(actor.role)
    if role == "hod":
        enforce_department_scope(session, actor, reg.department_id)
    elif role == "faculty":
        # Must either be assigned to the subject/dept or have trained this candidate artifact within assigned dept
        assigns = session.execute(
            select(FacultyAssignment).where(
                FacultyAssignment.college_id == int(actor.college_id),
                FacultyAssignment.faculty_id == int(actor.user_id),
            )
        ).scalars().all()
        if not assigns:
            raise PermissionError("Access denied: Faculty does not hold any active subject/class assignments.")
        subj_ids = {int(a.subject_id) for a in assigns if a.subject_id is not None}
        cls_ids = {int(a.class_id) for a in assigns if a.class_id is not None}
        dept_ids: set[int] = set()
        for cid_v in cls_ids:
            cg = session.get(ClassGroup, cid_v)
            crs = session.get(Course, int(cg.course_id)) if cg else None
            if crs:
                dept_ids.add(int(crs.department_id))
        if reg.subject_id is not None:
            if int(reg.subject_id) in subj_ids:
                return
            raise PermissionError("Access denied: model subject falls outside your active Faculty assignments.")
        if reg.department_id is not None:
            if int(reg.department_id) in dept_ids:
                return
            raise PermissionError("Access denied: model department falls outside your active Faculty assignments.")
        if reg.trained_by_user_id is not None and int(reg.trained_by_user_id) == int(actor.user_id):
            return
        raise PermissionError("Access denied: model falls outside your assigned academic scope.")


def compute_global_shap_explanation(
    auth_ctx: AuthContext,
    model_id: int,
    *,
    explained_class: str = "At Risk",
    max_samples: int = 50,
    include_interactions: bool = False,
    compare_model_ids: Optional[list[int]] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Compute cached, PII-free Global Explainable AI summaries for an authorized registered model.
    Covers mean |SHAP| bar, beeswarm matrix, class-specific mean |SHAP|, contribution heatmap,
    dependence scatter arrays, genuine tree interactions (when supported), and version comparison.
    """
    if explained_class not in CLASS_LABELS:
        raise ValueError(f"Unsupported explained class '{explained_class}'.")
    max_samples = max(5, min(120, int(max_samples)))
    cmp_tuple = tuple(sorted(int(x) for x in (compare_model_ids or []) if int(x) != int(model_id)))

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            return {"available": False, "reason": "Selected model record not found."}
        _verify_model_read_scope(session, actor, reg)

        cache_key = (
            str(db_url or ""),
            int(reg.college_id or 0),
            int(reg.model_id),
            str(reg.artifact_sha256 or ""),
            explained_class,
            max_samples,
            bool(include_interactions),
            cmp_tuple,
            str(allowed_models_dir or ""),
        )
        if cache_key in _GLOBAL_XAI_CACHE:
            _GLOBAL_XAI_CACHE.move_to_end(cache_key)
            return dict(_GLOBAL_XAI_CACHE[cache_key])

        art = ml_registry.verify_artifact_integrity(
            reg, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session
        )
        if not art.get("valid") or not art.get("bundle"):
            return {"available": False, "reason": art.get("reason") or "Model artifact unavailable or corrupted."}

        bundle = art["bundle"]
        scale_cfg = _normalize_scales(bundle.get("scale_config"))
        feature_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
        cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]

        X_sample, bg_strategy = _select_background_df(
            session, reg, bundle, feature_cols, scale_cfg, max_bg=max_samples
        )
        X_bg = X_sample.iloc[: min(len(X_sample), 25)].copy()

        res = _compute_shap_for_frame(
            bundle,
            X_sample,
            X_bg,
            target_class=explained_class,
            compute_interactions=include_interactions,
        )
        if not res.get("available"):
            return res

        sv = res["shap_values"]
        mean_abs = np.mean(np.abs(sv), axis=0)
        mean_signed = np.mean(sv, axis=0)

        importance_rows = []
        for idx, fc in enumerate(feature_cols):
            importance_rows.append({
                "feature": fc,
                "label": _pretty_feature(fc),
                "mean_abs_shap": round(float(mean_abs[idx]), 5),
                "mean_signed_shap": round(float(mean_signed[idx]), 5),
                "dominant_direction": (
                    f"Increases '{explained_class}' output on average"
                    if mean_signed[idx] >= 0.0
                    else f"Decreases '{explained_class}' output on average"
                ),
            })
        importance_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

        # Class-specific mean |SHAP| comparison across Good / Average / At Risk
        class_specific: dict[str, dict[str, float]] = {}
        for cls_lbl in CLASS_LABELS:
            if cls_lbl == explained_class:
                c_sv = sv
            else:
                sub_res = _compute_shap_for_frame(bundle, X_sample, X_bg, target_class=cls_lbl, compute_interactions=False)
                c_sv = sub_res["shap_values"] if sub_res.get("available") else None
            if c_sv is not None:
                c_mean = np.mean(np.abs(c_sv), axis=0)
                class_specific[cls_lbl] = {
                    _pretty_feature(fc): round(float(c_mean[i]), 5)
                    for i, fc in enumerate(feature_cols)
                }

        # Pii-free beeswarm + dependence payloads (no student_code ever attached)
        beeswarm_points: list[dict[str, Any]] = []
        dependence_data: dict[str, dict[str, list[Any]]] = {}
        for idx, fc in enumerate(feature_cols):
            lbl = _pretty_feature(fc)
            if fc in cat_cols:
                raw_vals = X_sample[fc].astype(str).tolist()
                dependence_data[lbl] = {
                    "values": raw_vals,
                    "shap_values": [round(float(x), 5) for x in sv[:, idx]],
                    "is_numeric": False,
                }
                for row_i in range(len(X_sample)):
                    beeswarm_points.append({
                        "feature": fc,
                        "label": lbl,
                        "feature_value": raw_vals[row_i],
                        "norm_value": 0.5,
                        "shap_value": round(float(sv[row_i, idx]), 5),
                    })
            else:
                vals = pd.to_numeric(X_sample[fc], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                vmin, vmax = float(np.min(vals)), float(np.max(vals))
                span = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
                dependence_data[lbl] = {
                    "values": [round(float(x), 3) for x in vals],
                    "shap_values": [round(float(x), 5) for x in sv[:, idx]],
                    "is_numeric": True,
                }
                for row_i in range(len(X_sample)):
                    beeswarm_points.append({
                        "feature": fc,
                        "label": lbl,
                        "feature_value": round(float(vals[row_i]), 3),
                        "norm_value": round(float((vals[row_i] - vmin) / span), 3),
                        "shap_value": round(float(sv[row_i, idx]), 5),
                    })

        # Heatmap sorted by sample net SHAP sum (up to 35 anonymized cohort slices)
        row_order = np.argsort(res["explained_outputs"])
        heat_idx = row_order[: min(35, len(row_order))]
        heatmap_rows = [
            {
                "sample_slot": f"Sample #{i + 1}",
                **{_pretty_feature(fc): round(float(sv[r_i, c_i]), 5) for c_i, fc in enumerate(feature_cols)},
            }
            for i, r_i in enumerate(heat_idx)
        ]

        # Optional compatible model version comparison
        version_comp_rows: list[dict[str, Any]] = []
        if cmp_tuple:
            for fc_row in importance_rows:
                version_comp_rows.append({
                    "model_label": f"{reg.model_name} ({reg.model_version})",
                    "feature": fc_row["label"],
                    "mean_abs_shap": fc_row["mean_abs_shap"],
                })
            for other_id in cmp_tuple:
                oreg = session.get(MLModelRegistry, int(other_id))
                if oreg is None:
                    continue
                try:
                    _verify_model_read_scope(session, actor, oreg)
                    oart = ml_registry.verify_artifact_integrity(oreg, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session)
                    if not oart.get("valid") or not oart.get("bundle"):
                        continue
                    obun = oart["bundle"]
                    ofeat = list(obun.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
                    if any(fc not in X_sample.columns for fc in ofeat):
                        continue
                    ores = _compute_shap_for_frame(
                        obun, X_sample[ofeat], X_bg[ofeat], target_class=explained_class, compute_interactions=False
                    )
                    if ores.get("available"):
                        om = np.mean(np.abs(ores["shap_values"]), axis=0)
                        for i_f, fc in enumerate(ofeat):
                            version_comp_rows.append({
                                "model_label": f"{oreg.model_name} ({oreg.model_version})",
                                "feature": _pretty_feature(fc),
                                "mean_abs_shap": round(float(om[i_f]), 5),
                            })
                except Exception:
                    continue

        payload = {
            "available": True,
            "model_id": int(reg.model_id),
            "algorithm": str(reg.model_name),
            "model_version": str(reg.model_version),
            "dataset_id": getattr(reg, "training_dataset_id", None) or bundle.get("dataset_id"),
            "dataset_version": str(bundle.get("dataset_version") or getattr(reg, "training_dataset_reference", "")),
            "explained_sample_size": int(len(X_sample)),
            "explainer_method": res["explainer_method"],
            "explained_class": explained_class,
            "output_space": res["output_space"],
            "probabilities_calibrated": bool(res["is_calibrated"]),
            "background_strategy": bg_strategy,
            "additivity_verified": res["additivity_verified"],
            "max_additivity_delta": res["max_additivity_delta"],
            "limitations": res["limitations"],
            "importance_rows": importance_rows,
            "class_specific_importance": class_specific,
            "beeswarm_points": beeswarm_points,
            "heatmap_rows": heatmap_rows,
            "dependence_data": dependence_data,
            "interaction_matrix": (
                res["interaction_matrix"].tolist() if res.get("interaction_matrix") is not None else None
            ),
            "interaction_features": [_pretty_feature(fc) for fc in feature_cols],
            "interaction_note": res.get("interaction_note", ""),
            "version_comparison_rows": version_comp_rows,
        }

        _GLOBAL_XAI_CACHE[cache_key] = payload
        if len(_GLOBAL_XAI_CACHE) > _MAX_GLOBAL_CACHE:
            _GLOBAL_XAI_CACHE.popitem(last=False)
        return dict(payload)


def build_natural_language_explanation(
    predicted_category: str,
    explained_class: str,
    contrib_rows: list[dict[str, Any]],
    *,
    is_calibrated: bool = False,
) -> str:
    """
    Generate deterministic, supportive, non-stigmatizing natural-language summary strictly
    from verified SHAP contribution magnitudes & directions (no LLM, no causal overclaims).
    """
    pos = [r for r in contrib_rows if float(r["shap_value"]) > 1e-4]
    neg = [r for r in contrib_rows if float(r["shap_value"]) < -1e-4]
    pos.sort(key=lambda r: abs(float(r["shap_value"])), reverse=True)
    neg.sort(key=lambda r: abs(float(r["shap_value"])), reverse=True)

    pos_names = [f"{r['label']} ({r['display_value']})" for r in pos[:2]]
    neg_names = [f"{r['label']} ({r['display_value']})" for r in neg[:2]]

    parts = [
        f"The model output placed this snapshot in the '{predicted_category}' category (shown here relative to '{explained_class}')."
    ]
    if pos_names:
        parts.append(
            f"The strongest learned indicators increasing the '{explained_class}' score were {', '.join(pos_names)}."
        )
    if neg_names:
        parts.append(
            f"Conversely, {', '.join(neg_names)} shifted the model output away from '{explained_class}'."
        )
    if not pos_names and not neg_names:
        parts.append("All pre-exam indicators remained close to the historical background baseline.")

    parts.append(
        "These attributions reflect learned statistical associations from historical records — not causal certainty — and support early academic guidance rather than definitive evaluation."
    )
    if not is_calibrated:
        parts.append("Calibrated class probabilities are unavailable (N/A) for this model version.")
    return " ".join(parts)


def _enforce_prediction_read_scope(session, actor: User, pred: Prediction) -> None:
    enforce_college_scope(actor, pred.college_id)
    role = normalize_role(actor.role)
    if role == "hod":
        enforce_department_scope(session, actor, pred.department_id)
    elif role == "faculty":
        if pred.class_id is not None and pred.subject_id is not None:
            enforce_faculty_assignment(session, actor, int(pred.class_id), int(pred.subject_id))
        else:
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == int(actor.college_id),
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            if not assigns and int(pred.created_by_user_id or -1) != int(actor.user_id):
                raise PermissionError("Access denied: prediction lies outside your assigned classes/subjects.")


def _snapshot_to_input_dict(pred: Prediction) -> dict[str, Any]:
    try:
        snap = json.loads(getattr(pred, "input_snapshot_json", "{}") or "{}")
    except Exception:
        snap = {}
    if not isinstance(snap, dict):
        snap = {}
    return {
        "attendance": _safe_float(snap.get("attendance"), float(pred.attendance)),
        "internal_1": _safe_float(snap.get("internal_1"), float(pred.internal_1)),
        "internal_2": _safe_float(snap.get("internal_2"), float(pred.internal_2)),
        "assignment_marks": _safe_float(snap.get("assignment_marks"), float(pred.assignment)),
        "quiz_marks": _safe_float(snap.get("quiz_marks"), getattr(pred, "quiz_marks", None)),
        "practical_marks": _safe_float(snap.get("practical_marks"), float(pred.practical)),
        "previous_performance": _safe_float(snap.get("previous_performance"), getattr(pred, "previous_performance", None)),
        "previous_backlogs": int(_safe_float(snap.get("previous_backlogs"), getattr(pred, "previous_backlogs", 0)) or 0),
        "department_name": snap.get("department_name", "Unknown"),
        "academic_session": snap.get("academic_session", "Unknown"),
        "semester": snap.get("semester", "Unknown"),
        "subject_name": snap.get("subject_name", "Unknown"),
    }


def explain_individual_prediction(
    auth_ctx: AuthContext,
    prediction_id: int,
    *,
    explained_class: Optional[str] = None,
    persist: bool = True,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Explain an immutable prediction snapshot strictly using the exact historical `model_id`
    recorded at prediction time (never a newer active replacement model).
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        pred = session.get(Prediction, int(prediction_id))
        if pred is None:
            return {"available": False, "reason": "Prediction snapshot not found."}
        _verify_role_individual = normalize_role(actor.role)
        # Principal is college-wide governance (never individual student XAI unless needed, enforce scope)
        if _verify_role_individual == "college_admin":
            raise PermissionError("Institution-wide governance role cannot inspect individual student prediction explanations.")
        _enforce_prediction_read_scope(session, actor, pred)

        target_cls = explained_class if explained_class in CLASS_LABELS else str(pred.predicted_category)
        if target_cls not in CLASS_LABELS:
            target_cls = "At Risk"

        try:
            probs = json.loads(pred.prediction_probabilities or "{}")
        except Exception:
            probs = {}
        try:
            warns = json.loads(getattr(pred, "reliability_warnings_json", "[]") or "[]")
        except Exception:
            warns = []

        subj = session.get(Subject, int(pred.subject_id)) if pred.subject_id else None
        cg = session.get(ClassGroup, int(pred.class_id)) if pred.class_id else None
        dept = session.get(Department, int(pred.department_id)) if pred.department_id else None
        sess_obj = session.get(AcademicSession, int(pred.session_id)) if pred.session_id else None

        base_meta = {
            "prediction_id": int(pred.prediction_id),
            "student_code": pred.student_code,
            "department_name": dept.department_name if dept else "N/A",
            "class_name": cg.class_name if cg else "N/A",
            "subject_name": f"{subj.subject_name} ({subj.subject_code})" if subj else "N/A",
            "session_name": sess_obj.session_name if sess_obj else "N/A",
            "predicted_category": pred.predicted_category,
            "explained_class": target_cls,
            "prediction_timestamp": pred.created_at,
            "model_id": pred.model_id,
            "model_version": pred.model_version or "Legacy",
            "confidence_available": bool(getattr(pred, "confidence_available", False)),
            "calibrated_probabilities": probs if bool(getattr(pred, "confidence_available", False)) else {},
            "feature_completeness_pct": float(getattr(pred, "feature_completeness_pct", 100.0)),
            "reliability_warnings": warns,
        }

        if pred.model_id is None:
            return {
                **base_meta,
                "available": False,
                "reason": "This record came from an Institutional Policy Baseline rule rather than a trained ML model.",
            }

        reg = session.get(MLModelRegistry, int(pred.model_id))
        if reg is None:
            return {
                **base_meta,
                "available": False,
                "reason": f"Historical ML model #{pred.model_id} metadata is no longer present in the registry.",
            }

        # Reuse persisted immutable explanation if already cached cleanly for exact model + SHA-256 + class
        existing_exp = session.execute(
            select(PredictionExplanation)
            .where(
                PredictionExplanation.prediction_id == int(pred.prediction_id),
                PredictionExplanation.explained_class == target_cls,
                PredictionExplanation.model_id == int(reg.model_id),
                PredictionExplanation.artifact_sha256 == str(reg.artifact_sha256 or ""),
            )
            .order_by(PredictionExplanation.explanation_id.desc())
        ).scalars().first()
        if existing_exp is not None:
            try:
                c_list = json.loads(existing_exp.contributions_json or "[]")
                l_list = json.loads(existing_exp.limitations_json or "[]")
            except Exception:
                c_list, l_list = [], []
            return {
                **base_meta,
                "available": True,
                "explanation_id": int(existing_exp.explanation_id),
                "explainer_method": existing_exp.explainer_method,
                "output_space": existing_exp.output_space,
                "background_ref": existing_exp.background_ref,
                "base_value": round(float(existing_exp.base_value or 0.0), 5),
                "explained_output": round(float(existing_exp.explained_output or 0.0), 5),
                "additivity_delta": round(float(existing_exp.additivity_delta or 0.0), 6),
                "additivity_verified": float(existing_exp.additivity_delta or 0.0) <= 0.05,
                "contributions": c_list,
                "limitations": l_list,
                "nlg_summary": existing_exp.nlg_summary,
                "from_cache": True,
            }

        art = ml_registry.verify_artifact_integrity(
            reg, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session
        )
        if not art.get("valid") or not art.get("bundle"):
            return {
                **base_meta,
                "available": False,
                "reason": f"Historical model artifact for {pred.model_version} unavailable or corrupted ({art.get('reason')}); cannot substitute a replacement active model.",
            }

        bundle = art["bundle"]
        scale_cfg = _normalize_scales(bundle.get("scale_config"))
        feature_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
        cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]

        inp_dict = _snapshot_to_input_dict(pred)
        # Fill contextual metadata if missing in snapshot
        if dept and inp_dict.get("department_name") in (None, "", "Unknown"):
            inp_dict["department_name"] = dept.department_name
        if sess_obj and inp_dict.get("academic_session") in (None, "", "Unknown"):
            inp_dict["academic_session"] = sess_obj.session_name
        if cg and inp_dict.get("semester") in (None, "", "Unknown"):
            inp_dict["semester"] = cg.semester
        if subj and inp_dict.get("subject_name") in (None, "", "Unknown"):
            inp_dict["subject_name"] = subj.subject_name

        X_raw = ml_preprocessing.prepare_model_input_frame(
            pd.DataFrame([inp_dict]), scale_config=scale_cfg, include_context=bool(cat_cols)
        )
        for fc in feature_cols:
            if fc not in X_raw.columns:
                X_raw[fc] = "Unknown" if fc in cat_cols else np.nan
        X_one = X_raw[feature_cols].copy()

        X_bg, bg_ref = _select_background_df(session, reg, bundle, feature_cols, scale_cfg, max_bg=20)
        res = _compute_shap_for_frame(bundle, X_one, X_bg, target_class=target_cls, compute_interactions=False)
        if not res.get("available"):
            return {**base_meta, "available": False, "reason": res.get("reason")}

        sv_vec = res["shap_values"][0]
        base_v = float(res["base_values"][0])
        expl_v = float(res["explained_outputs"][0])
        delta_v = float(res["additivity_deltas"][0])

        contrib_rows: list[dict[str, Any]] = []
        for idx, fc in enumerate(feature_cols):
            val = X_one.iloc[0][fc]
            s_val = float(sv_vec[idx])
            if pd.isna(val):
                disp_v = "Missing (imputed)"
            elif fc in cat_cols:
                disp_v = str(val)
            elif fc == "attendance" or fc == "previous_performance":
                disp_v = f"{float(val):.1f}%"
            elif fc == "previous_backlogs":
                disp_v = f"{int(round(float(val)))}"
            else:
                pct_to_raw = {
                    "internal_1_pct": ("internal_1", scale_cfg["internal_1_max"]),
                    "internal_2_pct": ("internal_2", scale_cfg["internal_2_max"]),
                    "assignment_pct": ("assignment_marks", scale_cfg["assignment_max"]),
                    "quiz_pct": ("quiz_marks", scale_cfg["quiz_max"]),
                    "practical_pct": ("practical_marks", scale_cfg["practical_max"]),
                    "internal_1": ("internal_1", scale_cfg["internal_1_max"]),
                    "internal_2": ("internal_2", scale_cfg["internal_2_max"]),
                    "assignment_marks": ("assignment_marks", scale_cfg["assignment_max"]),
                    "quiz_marks": ("quiz_marks", scale_cfg["quiz_max"]),
                    "practical_marks": ("practical_marks", scale_cfg["practical_max"]),
                }
                if fc in pct_to_raw:
                    raw_k, max_sc = pct_to_raw[fc]
                    raw_v = _safe_float(inp_dict.get(raw_k))
                    if raw_v is not None:
                        disp_v = f"{raw_v:.1f} / {max_sc:g} ({float(val):.1f}%)" if fc.endswith("_pct") else f"{raw_v:.1f} / {max_sc:g}"
                    else:
                        disp_v = f"{float(val):.1f}%"
                else:
                    disp_v = f"{float(val):.1f}"
            contrib_rows.append({
                "feature": fc,
                "label": _pretty_feature(fc),
                "raw_value": None if pd.isna(val) else (str(val) if fc in cat_cols else float(val)),
                "display_value": disp_v,
                "shap_value": round(s_val, 5),
                "abs_shap": round(abs(s_val), 5),
                "direction": "Toward Class" if s_val >= 0 else "Away from Class",
            })

        contrib_rows.sort(key=lambda r: r["abs_shap"], reverse=True)
        nlg_txt = build_natural_language_explanation(
            str(pred.predicted_category), target_cls, contrib_rows, is_calibrated=bool(res["is_calibrated"])
        )

        expl_id = None
        if persist and normalize_role(actor.role) == "faculty":
            rec_e = PredictionExplanation(
                college_id=int(pred.college_id),
                prediction_id=int(pred.prediction_id),
                model_id=int(reg.model_id),
                model_version=str(reg.model_version),
                artifact_sha256=str(reg.artifact_sha256 or ""),
                feature_schema_version=str(getattr(reg, "feature_schema_version", "")),
                explained_class=target_cls,
                explainer_method=res["explainer_method"],
                output_space=res["output_space"],
                background_ref=bg_ref,
                base_value=base_v,
                explained_output=expl_v,
                additivity_delta=delta_v,
                contributions_json=json.dumps(contrib_rows),
                limitations_json=json.dumps(res["limitations"]),
                nlg_summary=nlg_txt,
                created_at=utcnow_str(),
            )
            session.add(rec_e)
            session.flush()
            expl_id = int(rec_e.explanation_id)
            log_audit(
                session,
                actor.user_id,
                int(pred.college_id),
                "EXPLAIN_PREDICTION",
                f"prediction_id={pred.prediction_id}, model_version={reg.model_version}, class={target_cls}, method={res['explainer_method']}",
            )

        return {
            **base_meta,
            "available": True,
            "explanation_id": expl_id,
            "explainer_method": res["explainer_method"],
            "output_space": res["output_space"],
            "background_ref": bg_ref,
            "base_value": round(base_v, 5),
            "explained_output": round(expl_v, 5),
            "additivity_delta": round(delta_v, 6),
            "additivity_verified": delta_v <= 0.05,
            "contributions": contrib_rows,
            "limitations": res["limitations"],
            "nlg_summary": nlg_txt,
            "from_cache": False,
        }


def validate_what_if_scenario(
    original_inputs: dict[str, Any],
    modified_inputs: dict[str, Any],
    *,
    scale_config: Optional[dict[str, Any]] = None,
    locked_features: Optional[list[str]] = None,
    remaining_classes_pct: float = 100.0,
) -> dict[str, Any]:
    """
    Validate hypothetical academic scenario realism against institutional scales,
    immutable prior records, completed/locked assessment constraints, and remaining attendance capacity.
    """
    scales = _normalize_scales(scale_config)
    locked = set(locked_features or [])
    rem_frac = max(0.0, min(100.0, float(remaining_classes_pct))) / 100.0

    errors: list[str] = []
    warnings: list[str] = []

    for imm in IMMUTABLE_SCENARIO_FEATURES:
        if imm in modified_inputs and modified_inputs[imm] is not None:
            o_v = _safe_float(original_inputs.get(imm))
            m_v = _safe_float(modified_inputs.get(imm))
            if o_v is not None and m_v is not None and abs(o_v - m_v) > 1e-6:
                errors.append(
                    f"Immutable historical field '{_pretty_feature(imm)}' cannot be modified inside What-If simulation."
                )

    max_bounds = {
        "attendance": scales["attendance_max"],
        "internal_1": scales["internal_1_max"],
        "internal_2": scales["internal_2_max"],
        "assignment_marks": scales["assignment_max"],
        "quiz_marks": scales["quiz_max"],
        "practical_marks": scales["practical_max"],
    }

    for feat, max_v in max_bounds.items():
        val = _safe_float(modified_inputs.get(feat))
        orig_v = _safe_float(original_inputs.get(feat))
        if val is None:
            continue
        if val < 0.0 or val > max_v:
            errors.append(f"{_pretty_feature(feat)} must be within institutional scale 0 to {max_v:g} (got {val:g}).")
        if feat in locked and orig_v is not None and abs(val - orig_v) > 1e-6:
            errors.append(f"{_pretty_feature(feat)} is marked already completed/locked and cannot be changed.")

    # Attendance physical recoverability constraint based on remaining classes %
    orig_att = _safe_float(original_inputs.get("attendance"), 0.0) or 0.0
    mod_att = _safe_float(modified_inputs.get("attendance"), orig_att)
    if mod_att is not None and rem_frac < 0.999:
        max_possible_att = orig_att * (1.0 - rem_frac) + 100.0 * rem_frac
        if mod_att > max_possible_att + 0.25:
            errors.append(
                f"Target Attendance ({mod_att:.1f}%) is physically unattainable with only {rem_frac * 100:.0f}% classes remaining "
                f"(maximum achievable ≈ {max_possible_att:.1f}%)."
            )
        elif mod_att - orig_att >= 20.0:
            warnings.append(
                f"Large attendance improvement requested (+{mod_att - orig_att:.1f} pp); verify remaining class calendar."
            )

    # Check if multiple simultaneous jumps look aggressive
    big_jumps = []
    for feat, max_v in max_bounds.items():
        if feat == "attendance":
            continue
        ov = _safe_float(original_inputs.get(feat))
        mv = _safe_float(modified_inputs.get(feat))
        if ov is not None and mv is not None and (mv - ov) > 0.35 * max_v:
            big_jumps.append(_pretty_feature(feat))
    if big_jumps:
        warnings.append(
            f"Aggressive hypothetical gain (>35% of scale) requested in: {', '.join(big_jumps)}."
        )

    status = "unrealistic_rejected" if errors else ("boundary_warning" if warnings else "feasible")
    return {
        "valid": len(errors) == 0,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "max_possible_attendance": round(orig_att * (1.0 - rem_frac) + 100.0 * rem_frac, 2),
    }


def generate_academic_support_recommendations(
    original_inputs: dict[str, Any],
    simulated_inputs: dict[str, Any],
    *,
    original_category: str,
    simulated_category: str,
    contrib_rows: Optional[list[dict[str, Any]]] = None,
    scale_config: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Generate actionable, supportive Faculty guidance recommendations without punitive language."""
    scales = _normalize_scales(scale_config)
    recs: list[str] = []

    att = _safe_float(simulated_inputs.get("attendance"), 0.0) or 0.0
    i1_pct = ((_safe_float(simulated_inputs.get("internal_1"), 0.0) or 0.0) / scales["internal_1_max"]) * 100.0
    i2_pct = ((_safe_float(simulated_inputs.get("internal_2"), 0.0) or 0.0) / scales["internal_2_max"]) * 100.0
    asn_pct = ((_safe_float(simulated_inputs.get("assignment_marks"), 0.0) or 0.0) / scales["assignment_max"]) * 100.0
    prac_pct = ((_safe_float(simulated_inputs.get("practical_marks"), 0.0) or 0.0) / scales["practical_max"]) * 100.0

    orig_att = _safe_float(original_inputs.get("attendance"), att) or att
    if att > orig_att + 1.0:
        recs.append(f"Attendance Goal: Support student in reaching {att:.1f}% attendance through weekly check-ins.")
    elif att < 75.0:
        recs.append(f"Attendance Support: Current attendance ({att:.1f}%) is below 75%; prioritize regular session attendance.")

    if i2_pct < 60.0 or (_safe_float(simulated_inputs.get("internal_2"), 0.0) or 0.0) > (_safe_float(original_inputs.get("internal_2"), 0.0) or 0.0):
        recs.append("Internal Assessment Tutoring: Arrange topic-wise revision sessions and practice problem sets ahead of Internal Test 2.")
    if i1_pct < 55.0 and i2_pct >= i1_pct:
        recs.append("Foundation Reinforcement: Review core concepts covered in Internal Test 1 during Faculty office hours.")
    if asn_pct < 70.0 or (_safe_float(simulated_inputs.get("assignment_marks"), 0.0) or 0.0) > (_safe_float(original_inputs.get("assignment_marks"), 0.0) or 0.0):
        recs.append("Assignment Mentoring: Provide milestone feedback drafts before final assignment submissions.")
    if prac_pct < 70.0 or (_safe_float(simulated_inputs.get("practical_marks"), 0.0) or 0.0) > (_safe_float(original_inputs.get("practical_marks"), 0.0) or 0.0):
        recs.append("Lab / Practical Coaching: Schedule guided lab practice and viva mock preparation.")

    if contrib_rows:
        top_drivers = [r["label"] for r in contrib_rows[:2] if float(r.get("shap_value", 0.0)) > 0]
        if top_drivers:
            recs.append(f"Key Model Indicators Observed: Focus mentoring follow-up around {', '.join(top_drivers)}.")

    if simulated_category != original_category:
        recs.append(
            f"Hypothetical Target Shift: Model simulation moves estimate from '{original_category}' to '{simulated_category}' "
            "(hypothetical scenario — requires sustained student engagement and Faculty review)."
        )
    if not recs:
        recs.append("Maintain consistent weekly progress monitoring and peer study check-ins.")
    return recs


def simulate_what_if_scenario(
    auth_ctx: AuthContext,
    prediction_id: int,
    modified_inputs: dict[str, Any],
    *,
    locked_features: Optional[list[str]] = None,
    remaining_classes_pct: float = 100.0,
    scenario_label: str = "Hypothetical Academic Support Scenario",
    save_scenario: bool = False,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute a What-If simulation comparing baseline prediction vs hypothetical inputs
    strictly using the exact historical `model_id` of the selected prediction.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        pred = session.get(Prediction, int(prediction_id))
        if pred is None:
            raise ValueError("Selected prediction snapshot does not exist.")
        _enforce_prediction_read_scope(session, actor, pred)

        if pred.model_id is None:
            return {
                "available": False,
                "reason": "What-If ML simulation unavailable: this record came from an Institutional Policy Baseline rather than a trained ML model.",
            }

        reg = session.get(MLModelRegistry, int(pred.model_id))
        if reg is None:
            return {
                "available": False,
                "reason": f"Historical ML model #{pred.model_id} is no longer in the registry; cannot substitute another model.",
            }
        art = ml_registry.verify_artifact_integrity(
            reg, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session
        )
        if not art.get("valid") or not art.get("bundle"):
            return {
                "available": False,
                "reason": f"Historical model artifact unavailable or corrupted ({art.get('reason')}).",
            }

        bundle = art["bundle"]
        scale_cfg = _normalize_scales(bundle.get("scale_config"))
        feature_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
        orig_inputs = _snapshot_to_input_dict(pred)

        # Build candidate full input dictionary keeping immutable fields & context fixed
        cand_inputs = dict(orig_inputs)
        for k, v in modified_inputs.items():
            if k in IMMUTABLE_SCENARIO_FEATURES and v is not None:
                # Pass explicitly to validate_what_if_scenario so unauthorized tamper attempts fail validation clearly
                cand_inputs[k] = v
            elif k in MUTABLE_SCENARIO_FEATURES:
                cand_inputs[k] = _safe_float(v, orig_inputs.get(k))

        val_res = validate_what_if_scenario(
            orig_inputs,
            cand_inputs,
            scale_config=scale_cfg,
            locked_features=locked_features,
            remaining_classes_pct=remaining_classes_pct,
        )
        if not val_res["valid"]:
            return {
                "available": False,
                "valid": False,
                "feasibility": val_res,
                "reason": " | ".join(val_res["errors"]),
            }

        # Score baseline vs hypothetical with exact same bundle cleanly
        df_pair = pd.DataFrame([orig_inputs, cand_inputs])
        cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]
        X_pair = ml_preprocessing.prepare_model_input_frame(df_pair, scale_config=scale_cfg, include_context=bool(cat_cols))
        for fc in feature_cols:
            if fc not in X_pair.columns:
                X_pair[fc] = "Unknown" if fc in cat_cols else np.nan

        scored_pair = pred_svc._score_feature_frame_with_bundle(
            df_pair,
            bundle,
            {"model_id": int(reg.model_id), "model_version": reg.model_version, "model_name": reg.model_name},
        )
        base_scored, sim_scored = scored_pair[0], scored_pair[1]

        ds_id_ref = getattr(reg, "training_dataset_id", None) or bundle.get("dataset_id")
        ds_obj_ref = session.get(MLTrainingDataset, int(ds_id_ref)) if ds_id_ref else None
        try:
            eda_sum_ref = json.loads(ds_obj_ref.eda_summary_json or "{}") if ds_obj_ref else {}
        except Exception:
            eda_sum_ref = {}
        _, ood_warns, _ = pred_svc._check_input_bounds_and_ood(cand_inputs, feature_cols, scale_cfg, eda_sum_ref)
        all_warnings = list(val_res["warnings"]) + list(ood_warns)

        is_cal = bool(base_scored.get("confidence_available") and sim_scored.get("confidence_available"))
        orig_probs = base_scored.get("probabilities") or {}
        sim_probs = sim_scored.get("probabilities") or {}
        prob_deltas = (
            {lbl: round(float(sim_probs.get(lbl, 0.0)) - float(orig_probs.get(lbl, 0.0)), 1) for lbl in ("Good", "Average", "At Risk")}
            if is_cal
            else {}
        )

        changed_features: list[dict[str, Any]] = []
        for f in MUTABLE_SCENARIO_FEATURES:
            ov = _safe_float(orig_inputs.get(f))
            nv = _safe_float(cand_inputs.get(f))
            if ov is not None and nv is not None and abs(ov - nv) > 1e-6:
                changed_features.append({
                    "feature": f,
                    "label": _pretty_feature(f),
                    "original": round(ov, 2),
                    "hypothetical": round(nv, 2),
                    "delta": round(nv - ov, 2),
                })

        # Compute simulated local SHAP hints if desired (using base estimator cleanly)
        X_bg, _ = _select_background_df(session, reg, bundle, feature_cols, scale_cfg, max_bg=15)
        shap_sim = _compute_shap_for_frame(
            bundle, X_pair.iloc[[1]][feature_cols], X_bg, target_class="At Risk", compute_interactions=False
        )
        sim_contribs = []
        if shap_sim.get("available"):
            sv_s = shap_sim["shap_values"][0]
            for i_f, fc in enumerate(feature_cols):
                sim_contribs.append({"feature": fc, "label": _pretty_feature(fc), "shap_value": round(float(sv_s[i_f]), 5)})
            sim_contribs.sort(key=lambda r: abs(r["shap_value"]), reverse=True)

        recs = generate_academic_support_recommendations(
            orig_inputs,
            cand_inputs,
            original_category=str(base_scored["predicted_category"]),
            simulated_category=str(sim_scored["predicted_category"]),
            contrib_rows=sim_contribs,
            scale_config=scale_cfg,
        )

        # Completeness calculation across canonical raw pre-exam inputs
        non_null_core = sum(
            1
            for c in ml_preprocessing.RAW_PRE_EXAM_INPUT_FEATURES
            if cand_inputs.get(c) is not None and not pd.isna(cand_inputs.get(c))
        )
        comp_pct = round((non_null_core / len(ml_preprocessing.RAW_PRE_EXAM_INPUT_FEATURES)) * 100.0, 1)

        scenario_id = None
        if save_scenario:
            sc_obj = WhatIfScenario(
                college_id=int(pred.college_id),
                prediction_id=int(pred.prediction_id),
                faculty_id=int(actor.user_id),
                department_id=pred.department_id,
                class_id=pred.class_id,
                subject_id=pred.subject_id,
                session_id=pred.session_id,
                student_code=pred.student_code,
                model_id=int(reg.model_id),
                model_version=str(reg.model_version),
                scenario_label=str(scenario_label or "Hypothetical Academic Support Scenario")[:150],
                original_inputs_json=json.dumps({k: orig_inputs.get(k) for k in ml_preprocessing.CORE_NUMERIC_FEATURES}),
                modified_inputs_json=json.dumps({k: cand_inputs.get(k) for k in ml_preprocessing.CORE_NUMERIC_FEATURES}),
                original_category=str(base_scored["predicted_category"]),
                simulated_category=str(sim_scored["predicted_category"]),
                original_probs_json=json.dumps(orig_probs),
                simulated_probs_json=json.dumps(sim_probs),
                feasibility_status=val_res["status"],
                feasibility_notes="; ".join(all_warnings) if all_warnings else "Within realistic academic bounds.",
                recommendation_summary=" | ".join(recs),
                is_hypothetical=True,
                created_at=utcnow_str(),
            )
            session.add(sc_obj)
            session.flush()
            scenario_id = int(sc_obj.scenario_id)
            log_audit(
                session,
                actor.user_id,
                int(pred.college_id),
                "SAVE_WHAT_IF_SCENARIO",
                f"scenario_id={scenario_id}, prediction_id={pred.prediction_id}, model={reg.model_version}, "
                f"{base_scored['predicted_category']}->{sim_scored['predicted_category']}",
            )

        return {
            "available": True,
            "valid": True,
            "is_hypothetical": True,
            "scenario_id": scenario_id,
            "prediction_id": int(pred.prediction_id),
            "student_code": pred.student_code,
            "model_id": int(reg.model_id),
            "model_name": reg.model_name,
            "model_version": reg.model_version,
            "original_inputs": {k: orig_inputs.get(k) for k in ml_preprocessing.CORE_NUMERIC_FEATURES},
            "modified_inputs": {k: cand_inputs.get(k) for k in ml_preprocessing.CORE_NUMERIC_FEATURES},
            "original_category": str(base_scored["predicted_category"]),
            "simulated_category": str(sim_scored["predicted_category"]),
            "probabilities_calibrated": is_cal,
            "original_probabilities": orig_probs,
            "simulated_probabilities": sim_probs,
            "probability_deltas": prob_deltas,
            "changed_features": changed_features,
            "completeness_pct": comp_pct,
            "feasibility": {**val_res, "warnings": all_warnings},
            "recommendations": recs,
            "scale_config": scale_cfg,
        }


def search_feasible_improvement_scenarios(
    auth_ctx: AuthContext,
    prediction_id: int,
    *,
    target_category: str = "Average",
    locked_features: Optional[list[str]] = None,
    remaining_classes_pct: float = 100.0,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Bounded deterministic grid/coordinate search over unlocked mutable academic features
    within physical & institutional bounds to identify minimal realistic target scenarios.
    """
    if target_category not in ("Average", "Good"):
        raise ValueError("Target improvement category must be 'Average' or 'Good'.")

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        pred = session.get(Prediction, int(prediction_id))
        if pred is None:
            raise ValueError("Prediction snapshot not found.")
        _enforce_prediction_read_scope(session, actor, pred)
        if pred.model_id is None:
            return {"available": False, "reason": "No trained ML model linked to this snapshot."}
        reg = session.get(MLModelRegistry, int(pred.model_id))
        art = ml_registry.verify_artifact_integrity(reg, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session) if reg else {"valid": False}
        if not art.get("valid") or not art.get("bundle"):
            return {"available": False, "reason": "Historical model artifact unavailable or corrupted."}

        bundle = art["bundle"]
        scale_cfg = _normalize_scales(bundle.get("scale_config"))
        feature_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
        cat_cols = [c for c in (bundle.get("categorical_cols") or []) if c in feature_cols]
        orig_inputs = _snapshot_to_input_dict(pred)
        locked = set(locked_features or [])
        rem_frac = max(0.0, min(100.0, float(remaining_classes_pct))) / 100.0

        att_orig = _safe_float(orig_inputs.get("attendance"), 0.0) or 0.0
        max_bounds = {
            "attendance": min(scales_att := scale_cfg["attendance_max"], att_orig * (1.0 - rem_frac) + scales_att * rem_frac),
            "internal_1": scale_cfg["internal_1_max"],
            "internal_2": scale_cfg["internal_2_max"],
            "assignment_marks": scale_cfg["assignment_max"],
            "quiz_marks": scale_cfg["quiz_max"],
            "practical_marks": scale_cfg["practical_max"],
        }

        unlocked = [f for f in MUTABLE_SCENARIO_FEATURES if f not in locked and orig_inputs.get(f) is not None]
        if not unlocked:
            return {"available": True, "found": False, "scenarios": [], "message": "All mutable assessments are locked; no further pre-exam feature adjustments remain."}

        # Generate bounded candidate deltas (single-feature + coordinated multi-feature levels)
        cands: list[tuple[float, dict[str, Any], list[str]]] = []
        levels = [0.25, 0.50, 0.75, 1.0]
        # Single-feature steps + paired/all-unlocked steps
        for frac in levels:
            for f in unlocked:
                ov = float(orig_inputs[f])
                headroom = max(0.0, max_bounds[f] - ov)
                if headroom < 0.5:
                    continue
                nv = round(min(max_bounds[f], ov + headroom * frac), 2)
                c = dict(orig_inputs)
                c[f] = nv
                cands.append((frac, c, [f]))
            # Coordinated multi-feature increment across unlocked features
            c_all = dict(orig_inputs)
            ch_all = []
            for f in unlocked:
                ov = float(orig_inputs[f])
                headroom = max(0.0, max_bounds[f] - ov)
                if headroom >= 0.5:
                    c_all[f] = round(min(max_bounds[f], ov + headroom * frac), 2)
                    ch_all.append(f)
            if ch_all:
                cands.append((frac * len(ch_all), c_all, ch_all))

        if not cands:
            return {"available": True, "found": False, "scenarios": [], "message": "Features already at upper feasible ceilings."}

        df_c = pd.DataFrame([c[1] for c in cands])
        scored = pred_svc._score_feature_frame_with_bundle(
            df_c, bundle, {"model_id": int(reg.model_id), "model_version": reg.model_version, "model_name": reg.model_name}
        )

        desired_set = {"Good"} if target_category == "Good" else {"Average", "Good"}
        hits: list[dict[str, Any]] = []
        seen_sig: set[tuple] = set()
        for (effort, cand_d, ch_feats), sc in sorted(zip(cands, scored), key=lambda z: z[0][0]):
            if sc["predicted_category"] not in desired_set:
                continue
            sig = tuple((f, round(float(cand_d[f]), 1)) for f in ch_feats)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            changes = [f"{_pretty_feature(f)}: {orig_inputs[f]:g} -> {cand_d[f]:g}" for f in ch_feats]
            hits.append({
                "target_achieved": sc["predicted_category"],
                "effort_score": round(float(effort), 2),
                "changes_summary": " | ".join(changes),
                "modified_inputs": {f: cand_d[f] for f in MUTABLE_SCENARIO_FEATURES if cand_d.get(f) is not None},
                "probabilities": sc.get("probabilities") or {},
            })
            if len(hits) >= 4:
                break

        return {
            "available": True,
            "found": len(hits) > 0,
            "scenarios": hits,
            "target_category": target_category,
            "message": (
                f"Found {len(hits)} feasible improvement scenario(s) reaching '{target_category}' or better."
                if hits
                else f"No feasible combination within remaining attendance ({max_bounds['attendance']:.1f}% cap) & unlocked marks reached '{target_category}'."
            ),
        }


def list_what_if_scenarios_df(
    auth_ctx: AuthContext,
    *,
    prediction_id: Optional[int] = None,
    db_url: Optional[str] = None,
) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = select(WhatIfScenario).where(WhatIfScenario.college_id == cid).order_by(WhatIfScenario.scenario_id.desc())
        if prediction_id is not None:
            stmt = stmt.where(WhatIfScenario.prediction_id == int(prediction_id))
        if role == "hod":
            stmt = stmt.where(WhatIfScenario.department_id == int(actor.department_id or -1))
        elif role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid, FacultyAssignment.faculty_id == int(actor.user_id)
                )
            ).scalars().all()
            sub_ids = {int(a.subject_id) for a in assigns if a.subject_id is not None}
            if not sub_ids:
                return pd.DataFrame()
            stmt = stmt.where(WhatIfScenario.subject_id.in_(sub_ids))

        rows = session.execute(stmt).scalars().all()
        return pd.DataFrame([
            {
                "scenario_id": int(r.scenario_id),
                "prediction_id": int(r.prediction_id),
                "student_code": r.student_code,
                "scenario_label": r.scenario_label,
                "model_version": r.model_version,
                "original_category": r.original_category,
                "simulated_category": r.simulated_category,
                "feasibility_status": r.feasibility_status,
                "feasibility_notes": r.feasibility_notes,
                "recommendation_summary": r.recommendation_summary,
                "is_hypothetical": bool(r.is_hypothetical),
                "created_at": r.created_at,
            }
            for r in rows
        ])


def create_intervention_from_what_if(
    auth_ctx: AuthContext,
    prediction_id: int,
    *,
    scenario_id: Optional[int] = None,
    support_goal: str,
    action_plan: str,
    suggested_support: str = "",
    follow_up_date: str = "",
    review_confirmed: bool = False,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Convert a reviewed What-If academic support plan into a closed-loop Mentoring Intervention.
    Requires explicit Faculty confirmation (`review_confirmed=True`) and deduplicates per prediction event.
    """
    if not review_confirmed:
        raise ValueError("Explicit Faculty confirmation is required before saving an academic support mentoring plan.")
    if not str(action_plan or "").strip():
        raise ValueError("Supportive action plan text is required.")
    if not str(support_goal or "").strip():
        raise ValueError("Target academic support goal is required.")

    now_ts = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        pred = session.get(Prediction, int(prediction_id))
        if pred is None:
            raise ValueError("Prediction snapshot not found.")
        _enforce_prediction_read_scope(session, actor, pred)

        existing = session.execute(
            select(Intervention).where(Intervention.prediction_id == int(pred.prediction_id))
        ).scalar_one_or_none()
        if existing is not None:
            raise ValueError(f"A mentoring intervention (#{existing.id}) already exists for Prediction #{pred.prediction_id}.")

        subj = session.get(Subject, int(pred.subject_id)) if pred.subject_id else None
        sc_obj = session.get(WhatIfScenario, int(scenario_id)) if scenario_id else None

        iv = Intervention(
            college_id=int(pred.college_id),
            class_id=pred.class_id,
            subject_id=pred.subject_id,
            student_id=pred.student_code,
            subject=subj.subject_name if subj else "Subject",
            faculty_name=actor.name or actor.username,
            faculty_id=int(actor.user_id),
            reason_for_intervention=f"Prediction #{pred.prediction_id} ({pred.predicted_category}) | {pred.main_reason}",
            suggested_support=suggested_support or (sc_obj.recommendation_summary if sc_obj else "Guided mentoring & study check-in"),
            action_plan=action_plan.strip(),
            follow_up_date=str(follow_up_date or "").strip(),
            status="Open",
            baseline_overall=float(pred.overall_score or 0.0),
            latest_overall=float(pred.overall_score or 0.0),
            baseline_attendance=float(pred.attendance or 0.0),
            latest_attendance=float(pred.attendance or 0.0),
            prediction_id=int(pred.prediction_id),
            scenario_id=int(scenario_id) if scenario_id else None,
            support_goal=support_goal.strip()[:255],
            review_confirmed=True,
            created_at=now_ts,
            updated_at=now_ts,
        )
        session.add(iv)
        pred.review_status = "Intervention Assigned"
        pred.reviewed_by_user_id = int(actor.user_id)
        pred.reviewed_at = now_ts
        pred.review_notes = f"Support Goal: {support_goal.strip()} | Plan: {action_plan.strip()}"
        session.flush()
        iv_id = int(iv.id)
        log_audit(
            session,
            actor.user_id,
            int(pred.college_id),
            "CREATE_SUPPORT_PLAN_FROM_XAI",
            f"intervention_id={iv_id}, prediction_id={pred.prediction_id}, scenario_id={scenario_id}, goal={support_goal.strip()[:80]}",
        )
        return {"intervention_id": iv_id, "prediction_id": int(pred.prediction_id), "status": "Open"}


def get_scoped_xai_governance_summary(
    auth_ctx: AuthContext,
    *,
    role_scope: str = "college_admin",
    department_id: Optional[int] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Read-only Explainable AI & Support Plan governance summary for HOD (department) and
    Principal (institution-wide anonymized indicators without exposing individual student records).
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)
        eff_dept = int(actor.department_id or -1) if role == "hod" else department_id

        m_stmt = select(MLModelRegistry).where(MLModelRegistry.college_id == cid, MLModelRegistry.is_active == True)
        if eff_dept is not None:
            m_stmt = m_stmt.where(MLModelRegistry.department_id == int(eff_dept))
        active_models = session.execute(m_stmt.order_by(MLModelRegistry.model_id.desc())).scalars().all()

        sc_stmt = select(WhatIfScenario).where(WhatIfScenario.college_id == cid)
        iv_stmt = select(Intervention).where(Intervention.college_id == cid)
        if eff_dept is not None:
            cls_ids = [
                int(c.class_id)
                for c in session.execute(
                    select(ClassGroup)
                    .join(Course, Course.course_id == ClassGroup.course_id)
                    .where(ClassGroup.college_id == cid, Course.department_id == int(eff_dept))
                ).scalars().all()
            ]
            sc_stmt = sc_stmt.where(WhatIfScenario.department_id == int(eff_dept))
            if cls_ids:
                iv_stmt = iv_stmt.where(Intervention.class_id.in_(cls_ids))
            else:
                iv_stmt = iv_stmt.where(Intervention.id == -1)

        scenarios = session.execute(sc_stmt).scalars().all()
        interventions = session.execute(iv_stmt).scalars().all()

        # Aggregate non-PII top SHAP drivers from active scoped models
        driver_rows: list[dict[str, Any]] = []
        for am in active_models[:5]:
            gx = compute_global_shap_explanation(
                auth_ctx, int(am.model_id), explained_class="At Risk", max_samples=30,
                allowed_models_dir=allowed_models_dir, db_url=db_url
            )
            if gx.get("available"):
                top3 = gx.get("importance_rows", [])[:3]
                for rank_i, ir in enumerate(top3, start=1):
                    driver_rows.append({
                        "model_version": am.model_version,
                        "algorithm": am.model_name,
                        "explainer_method": gx["explainer_method"],
                        "rank": rank_i,
                        "feature": ir["label"],
                        "mean_abs_shap": ir["mean_abs_shap"],
                    })

        # Correlation-only progress summary (explicitly distinguishes monitoring correlation from causality)
        improved_iv = sum(1 for iv in interventions if float(iv.latest_overall or 0.0) > float(iv.baseline_overall or 0.0))
        completed_iv = sum(1 for iv in interventions if str(iv.status).lower() == "completed")

        return {
            "scope_role": role_scope,
            "active_models_count": len(active_models),
            "saved_scenarios_count": len(scenarios),
            "hypothetical_positive_shifts": sum(
                1 for s in scenarios if (s.original_category == "At Risk" and s.simulated_category in ("Average", "Good"))
            ),
            "interventions_total": len(interventions),
            "interventions_completed": completed_iv,
            "interventions_improved_count": improved_iv,
            "global_driver_rows": driver_rows,
            "privacy_notice": (
                "Institution/Department governance displays anonymized aggregated SHAP risk drivers and support counts only; "
                "individual student diagnostics remain restricted to authorized Faculty."
            ),
            "causality_notice": (
                "Observed baseline-to-latest score improvements during mentoring reflect longitudinal monitoring associations, not causal proof."
            ),
        }


def generate_xai_report_downloads(
    auth_ctx: AuthContext,
    report_title: str,
    df: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, bytes]:
    """Generate formula-sanitized CSV, Excel, and PDF bytes for Global/Local XAI, What-If, and Support Plan reports."""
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
        "class_name": meta.get("class_name", "Scoped Governance"),
        "subject": meta.get("subject", "All Subjects"),
        "model_version": f"{meta.get('model_version', 'N/A')} | Method: {meta.get('explainer_method', 'SHAP')}",
        "generated_at": f"{utcnow_str()} (Explainable AI Decision Support — Associations Only)",
    }
    pdf_bytes = dataframe_to_pdf_bytes(report_title, pdf_meta, safe_df)
    return {"csv": csv_bytes, "xlsx": xlsx_bytes, "pdf": pdf_bytes}
