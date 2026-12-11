"""
Phase G4 Authoritative Model Evaluation, Curve Analysis, Initial Feature Importance,
Academic Group Slice Diagnostics, Reliability Controls, and Report Exports.

Scientific Guarantees:
- Never reuses or tunes against the untouched Independent Test partition.
- Never fabricates missing ROC, PR, calibration, or legacy metrics.
- Suppresses small-group (< 5 records) statistics and exposes zero student IDs.
- Clearly watermarks synthetic demonstration runs across UI summaries and exports.
"""

from __future__ import annotations

import io
import json
from typing import Any, Optional

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import label_binarize
from sqlalchemy import select

from backend import ml_validation
from backend.db import get_session
from backend.models import (
    Department,
    MLAlgorithmEvaluation,
    MLModelRegistry,
    MLTrainingDataset,
    TrainingHistory,
    User,
    utcnow_str,
)
from backend.security import (
    AuthContext,
    enforce_college_scope,
    normalize_role,
    require_roles,
    verify_auth_context,
)


MIN_GROUP_EVALUATION_SAMPLES = 5

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "attendance": "Attendance (%)",
    "internal_1": "Internal Test 1",
    "internal_1_pct": "Internal Test 1 (%)",
    "internal_2": "Internal Test 2",
    "internal_2_pct": "Internal Test 2 (%)",
    "assignment": "Assignment Marks",
    "assignment_marks": "Assignment Marks",
    "assignment_pct": "Assignment Marks (%)",
    "quiz": "Quiz Marks",
    "quiz_marks": "Quiz Marks",
    "quiz_pct": "Quiz Marks (%)",
    "practical": "Practical Marks",
    "practical_marks": "Practical Marks",
    "practical_pct": "Practical Marks (%)",
    "previous_performance": "Previous Performance (%)",
    "previous_backlogs": "Previous Backlogs",
    "dept_context": "Department Context",
    "sem_context": "Semester Context",
    "subj_context": "Subject Context",
}


def _map_transformed_feature_name(raw_name: str, base_features: list[str]) -> str:
    """Map ColumnTransformer output name (e.g. 'num__attendance', 'cat__dept_context_CSE') back cleanly."""
    clean = str(raw_name or "")
    if "__" in clean:
        clean = clean.split("__", 1)[1]
    if clean in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[clean]
    for bf in sorted(base_features, key=len, reverse=True):
        if clean == bf or clean.startswith(f"{bf}_"):
            return FEATURE_DISPLAY_NAMES.get(bf, bf)
    return FEATURE_DISPLAY_NAMES.get(clean, clean.replace("_", " ").title())


def _align_proba_matrix(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    present_proba_classes: Optional[np.ndarray],
) -> tuple[Optional[np.ndarray], list[int]]:
    if y_proba is None or np.ndim(y_proba) != 2 or len(y_proba) != len(y_true) or len(y_true) == 0:
        return None, []
    cls_arr = np.asarray(present_proba_classes if present_proba_classes is not None else [0, 1, 2], dtype=int)
    aligned = np.zeros((len(y_true), 3), dtype=float)
    present_in_proba: list[int] = []
    for c in (0, 1, 2):
        matches = np.where(cls_arr == c)[0]
        if len(matches) > 0:
            aligned[:, c] = y_proba[:, int(matches[0])]
            present_in_proba.append(c)
    row_sums = aligned.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    aligned = aligned / row_sums
    return aligned, present_in_proba


def compute_misclassification_analysis(cm: list[list[int]]) -> dict[str, Any]:
    """Compute normalized heatmap, correct/incorrect counts, and At-Risk error breakdown."""
    arr = np.asarray(cm or [[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=int)
    if arr.shape != (3, 3):
        arr = np.zeros((3, 3), dtype=int)
    total = int(arr.sum())
    correct = int(np.trace(arr))
    incorrect = int(total - correct)
    row_totals = arr.sum(axis=1, keepdims=True).astype(float)
    norm = np.where(row_totals > 0, np.round((arr / np.where(row_totals > 0, row_totals, 1.0)) * 100.0, 1), 0.0)

    # Row 0 = Actual At Risk -> predicted Average (col 1) or Good (col 2)
    ar_fn_avg = int(arr[0, 1])
    ar_fn_good = int(arr[0, 2])
    ar_fn_total = ar_fn_avg + ar_fn_good
    # Column 0 predicted At Risk when actual is Average (row 1) or Good (row 2)
    ar_fp_avg = int(arr[1, 0])
    ar_fp_good = int(arr[2, 0])
    ar_fp_total = ar_fp_avg + ar_fp_good

    return {
        "raw_matrix": arr.tolist(),
        "normalized_pct_matrix": norm.tolist(),
        "total_samples": total,
        "correct_count": correct,
        "incorrect_count": incorrect,
        "at_risk_fn_to_average": ar_fn_avg,
        "at_risk_fn_to_good": ar_fn_good,
        "at_risk_fn_total": ar_fn_total,
        "at_risk_fp_from_average": ar_fp_avg,
        "at_risk_fp_from_good": ar_fp_good,
        "at_risk_fp_total": ar_fp_total,
        "academic_significance": (
            "At-Risk false negatives mean vulnerable students are predicted as Average or Good and may miss early mentoring; "
            "false positives mean stable students are flagged for extra faculty check-in. Predictions support faculty advising only "
            "and must never serve as definitive student judgments or automated penalties."
        ),
    }


def compute_roc_and_pr_curves(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    present_proba_classes: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute genuine One-vs-Rest ROC curves and Precision-Recall curves without fabrication."""
    y_t = np.asarray(y_true, dtype=int)
    aligned, present_proba = _align_proba_matrix(y_t, y_proba, present_proba_classes)
    if aligned is None or len(np.unique(y_t)) < 2:
        return {
            "available": False,
            "reason": "Unavailable (requires predicted class probabilities and at least 2 distinct outcome classes).",
            "roc_curves": {},
            "pr_curves": {},
            "macro_roc_auc": None,
            "micro_roc_auc": None,
            "macro_average_precision": None,
        }

    roc_curves: dict[str, dict[str, Any]] = {}
    pr_curves: dict[str, dict[str, Any]] = {}
    valid_roc_aucs: list[float] = []
    valid_aps: list[float] = []

    for c_idx, lbl in enumerate(ml_validation.CLASS_LABELS):
        y_bin = (y_t == c_idx).astype(int)
        pos_cnt = int(y_bin.sum())
        neg_cnt = int(len(y_bin) - pos_cnt)
        if pos_cnt == 0 or neg_cnt == 0 or c_idx not in present_proba:
            roc_curves[lbl] = {"available": False, "reason": f"N/A (pos={pos_cnt}, neg={neg_cnt})", "auc": None}
            pr_curves[lbl] = {"available": False, "reason": f"N/A (support={pos_cnt})", "ap": None}
            continue

        scores = aligned[:, c_idx]
        fpr, tpr, _ = roc_curve(y_bin, scores)
        roc_val = round(float(auc(fpr, tpr)), 4)
        valid_roc_aucs.append(roc_val)
        roc_curves[lbl] = {
            "available": True,
            "auc": roc_val,
            "support": pos_cnt,
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(y), 4) for y in tpr],
        }

        prec, rec, _ = precision_recall_curve(y_bin, scores)
        ap_val = round(float(average_precision_score(y_bin, scores)), 4)
        valid_aps.append(ap_val)
        pr_curves[lbl] = {
            "available": True,
            "ap": ap_val,
            "support": pos_cnt,
            "baseline_rate": round(pos_cnt / max(len(y_bin), 1), 4),
            "precision": [round(float(p), 4) for p in prec],
            "recall": [round(float(r), 4) for r in rec],
        }

    micro_auc: Optional[float] = None
    micro_curve: Optional[dict[str, list[float]]] = None
    present_classes = sorted(set(y_t.tolist()) & set(present_proba))
    if len(present_classes) >= 2:
        try:
            y_bin_mat = label_binarize(y_t, classes=[0, 1, 2])
            cols_use = [c for c in (0, 1, 2) if c in present_classes]
            fpr_m, tpr_m, _ = roc_curve(y_bin_mat[:, cols_use].ravel(), aligned[:, cols_use].ravel())
            micro_auc = round(float(auc(fpr_m, tpr_m)), 4)
            micro_curve = {
                "fpr": [round(float(x), 4) for x in fpr_m],
                "tpr": [round(float(y), 4) for y in tpr_m],
            }
        except Exception:
            micro_auc = None

    return {
        "available": bool(valid_roc_aucs),
        "reason": "" if valid_roc_aucs else "Insufficient class variation to compute curves.",
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "macro_roc_auc": round(float(np.mean(valid_roc_aucs)), 4) if valid_roc_aucs else None,
        "micro_roc_auc": micro_auc,
        "micro_roc_curve": micro_curve,
        "macro_average_precision": round(float(np.mean(valid_aps)), 4) if valid_aps else None,
        "at_risk_average_precision": pr_curves.get("At Risk", {}).get("ap"),
    }


def compute_calibration_reliability(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    present_proba_classes: Optional[np.ndarray],
    is_calibrated: bool,
    calibration_strategy: str,
    calibration_notes: str,
    calibration_samples: int,
    calibration_min_class: int,
    brier_score_val: Optional[float],
    log_loss_val: Optional[float],
) -> dict[str, Any]:
    """Build genuine reliability diagram bins ONLY when calibrated probabilities are valid."""
    if not is_calibrated:
        return {
            "available": False,
            "probabilities_calibrated": False,
            "confidence_status": "N/A",
            "calibration_strategy": calibration_strategy,
            "calibration_samples": int(calibration_samples),
            "calibration_min_class": int(calibration_min_class),
            "brier_score": None,
            "log_loss": None,
            "curves": {},
            "note": calibration_notes or "Calibrated probabilities unavailable; confidence scores are displayed as N/A rather than 0%.",
            "reliability_caveat": (
                "Uncalibrated raw scores must never be presented as calibrated probabilities. "
                "Even when the minimum sample floor is met, small or shifted cohorts do not guarantee reliable calibration."
            ),
        }

    y_t = np.asarray(y_true, dtype=int)
    aligned, present_proba = _align_proba_matrix(y_t, y_proba, present_proba_classes)
    curves: dict[str, dict[str, Any]] = {}
    if aligned is not None and len(y_t) >= 6:
        n_bins = min(5, max(2, len(y_t) // 4))
        for c_idx, lbl in enumerate(ml_validation.CLASS_LABELS):
            y_bin = (y_t == c_idx).astype(int)
            if y_bin.sum() >= 2 and (len(y_bin) - y_bin.sum()) >= 2 and c_idx in present_proba:
                try:
                    prob_true, prob_pred = calibration_curve(y_bin, aligned[:, c_idx], n_bins=n_bins, strategy="quantile")
                    curves[lbl] = {
                        "available": True,
                        "mean_predicted": [round(float(x), 4) for x in prob_pred],
                        "fraction_positive": [round(float(y), 4) for y in prob_true],
                    }
                except Exception as exc:
                    curves[lbl] = {"available": False, "reason": str(exc)}
            else:
                curves[lbl] = {"available": False, "reason": "Insufficient class samples in evaluation slice."}

    return {
        "available": bool(curves),
        "probabilities_calibrated": True,
        "confidence_status": "Available (Calibrated)",
        "calibration_strategy": calibration_strategy,
        "calibration_samples": int(calibration_samples),
        "calibration_min_class": int(calibration_min_class),
        "brier_score": brier_score_val,
        "log_loss": log_loss_val,
        "curves": curves,
        "note": calibration_notes or "Calibrated probability estimates available.",
        "reliability_caveat": (
            "Caveat: Meeting the minimum calibration sample floor (n>=15 refit samples, >=5/class) reduces gross miscalibration "
            "but does NOT guarantee trustworthy probability estimates under small samples or distribution shift."
        ),
    }


def compute_learning_curves(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splitter: Any = None,
    groups_train: Optional[pd.Series] = None,
    strategy_family: str = "stratified",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compute genuine Train vs Validation learning curves strictly inside X_train/inner CV folds
    (NEVER touching Independent Test X_test).
    """
    n_tr = len(X_train)
    vc = pd.Series(y_train).value_counts()
    if n_tr < 12 or cv_splitter is None or int(vc.min()) < 3:
        return {
            "available": False,
            "reason": f"Insufficient training samples ({n_tr}) for multi-size learning curves.",
            "train_sizes": [],
            "train_scores_mean": [],
            "train_scores_std": [],
            "val_scores_mean": [],
            "val_scores_std": [],
            "diagnosis": "Unavailable",
        }

    splits = (
        list(cv_splitter.split(X_train, y_train, groups_train))
        if strategy_family == "student_grouped" and groups_train is not None
        else list(cv_splitter.split(X_train, y_train))
    )
    if not splits:
        return {"available": False, "reason": "No CV splits generated.", "diagnosis": "Unavailable"}

    fractions = [0.35, 0.55, 0.75, 1.0]
    rng = np.random.RandomState(random_state)
    sizes_out: list[int] = []
    tr_means: list[float] = []
    tr_stds: list[float] = []
    va_means: list[float] = []
    va_stds: list[float] = []

    for frac in fractions:
        fold_tr_f1: list[float] = []
        fold_va_f1: list[float] = []
        sub_sizes: list[int] = []
        for tr_idx, va_idx in splits:
            if frac >= 0.999:
                pick_idx = tr_idx
            else:
                target_n = max(6, int(round(len(tr_idx) * frac)))
                if target_n >= len(tr_idx):
                    pick_idx = tr_idx
                else:
                    # Stratified subsample inside training fold
                    y_fold = y_train[tr_idx]
                    chosen: list[int] = []
                    for cls_v in np.unique(y_fold):
                        cls_positions = np.where(y_fold == cls_v)[0]
                        take_k = max(1, int(round(len(cls_positions) * frac)))
                        take_k = min(take_k, len(cls_positions))
                        chosen.extend(rng.choice(cls_positions, size=take_k, replace=False).tolist())
                    pick_idx = tr_idx[np.asarray(sorted(set(chosen)), dtype=int)]
            y_sub = y_train[pick_idx]
            if len(np.unique(y_sub)) < 2:
                continue
            try:
                est_c = clone(estimator)
                est_c.fit(X_train.iloc[pick_idx], y_sub)
                tr_p = est_c.predict(X_train.iloc[pick_idx])
                va_p = est_c.predict(X_train.iloc[va_idx])
                fold_tr_f1.append(float(f1_score(y_sub, tr_p, average="macro", zero_division=0)))
                fold_va_f1.append(float(f1_score(y_train[va_idx], va_p, average="macro", zero_division=0)))
                sub_sizes.append(len(pick_idx))
            except Exception:
                continue
        if fold_tr_f1 and fold_va_f1:
            sizes_out.append(int(round(float(np.mean(sub_sizes)))))
            tr_means.append(round(float(np.mean(fold_tr_f1)), 4))
            tr_stds.append(round(float(np.std(fold_tr_f1)), 4))
            va_means.append(round(float(np.mean(fold_va_f1)), 4))
            va_stds.append(round(float(np.std(fold_va_f1)), 4))

    if not sizes_out:
        return {"available": False, "reason": "Sub-fold class counts too small for learning curves.", "diagnosis": "Unavailable"}

    gap = tr_means[-1] - va_means[-1]
    if va_means[-1] < 0.60 and tr_means[-1] < 0.70:
        diag = "Potential Underfitting (High Bias) — both training and validation Macro-F1 remain low."
    elif gap > 0.15:
        diag = f"Potential Overfitting (High Variance) — training score exceeds validation by {gap:.3f}."
    else:
        diag = f"Healthy Generalization Fit (train-vs-val gap={gap:.3f})."

    return {
        "available": True,
        "reason": "",
        "train_sizes": sizes_out,
        "train_scores_mean": tr_means,
        "train_scores_std": tr_stds,
        "val_scores_mean": va_means,
        "val_scores_std": va_stds,
        "final_gap": round(float(gap), 4),
        "diagnosis": diag,
    }


def compute_initial_feature_importance(
    winner_est: Any,
    eval_X: pd.DataFrame,
    eval_y: np.ndarray,
    feature_cols: list[str],
    algorithm_name: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Extract model-appropriate initial feature importance + validation permutation importance.
    Explicitly separates statistical associations from causal claims (full SHAP reserved for Phase G7).
    """
    tree_algos = {"Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"}
    native_rows: list[dict[str, Any]] = []
    native_method = "Not applicable for this algorithm family (inspect permutation importance)."

    est_inner = getattr(winner_est, "estimator_", None)
    clf_step = est_inner.named_steps.get("clf") if hasattr(est_inner, "named_steps") else est_inner
    prep_step = est_inner.named_steps.get("prep") if hasattr(est_inner, "named_steps") else None

    raw_names: list[str]
    if getattr(winner_est, "_native_mode_", False):
        raw_names = list(eval_X.columns)
    elif prep_step is not None and hasattr(prep_step, "get_feature_names_out"):
        try:
            raw_names = list(prep_step.get_feature_names_out())
        except Exception:
            raw_names = list(feature_cols)
    else:
        raw_names = list(feature_cols)

    if algorithm_name in tree_algos and hasattr(clf_step, "feature_importances_"):
        importances = np.asarray(clf_step.feature_importances_, dtype=float)
        agg: dict[str, float] = {}
        for r_nm, val in zip(raw_names, importances):
            disp = _map_transformed_feature_name(r_nm, feature_cols)
            agg[disp] = agg.get(disp, 0.0) + abs(float(val))
        total_imp = sum(agg.values()) or 1.0
        for disp, v in sorted(agg.items(), key=lambda x: x[1], reverse=True):
            native_rows.append({"feature": disp, "importance": round(v / total_imp, 4), "direction": "Magnitude"})
        native_method = f"{algorithm_name} normalized split-based feature importances"
    elif algorithm_name == "Logistic Regression" and hasattr(clf_step, "coef_"):
        coef_arr = np.asarray(clf_step.coef_, dtype=float)
        mean_abs = np.mean(np.abs(coef_arr), axis=0) if coef_arr.ndim == 2 else np.abs(coef_arr)
        ar_coef = coef_arr[0] if (coef_arr.ndim == 2 and len(coef_arr) >= 1) else np.zeros(len(raw_names))
        agg_abs: dict[str, float] = {}
        agg_dir: dict[str, float] = {}
        for r_nm, a_v, s_v in zip(raw_names, mean_abs, ar_coef):
            disp = _map_transformed_feature_name(r_nm, feature_cols)
            agg_abs[disp] = agg_abs.get(disp, 0.0) + float(a_v)
            agg_dir[disp] = agg_dir.get(disp, 0.0) + float(s_v)
        total_imp = sum(agg_abs.values()) or 1.0
        for disp, v in sorted(agg_abs.items(), key=lambda x: x[1], reverse=True):
            dir_s = "Increases At-Risk odds" if agg_dir.get(disp, 0.0) > 0 else "Reduces At-Risk odds"
            native_rows.append({
                "feature": disp,
                "importance": round(v / total_imp, 4),
                "direction": dir_s,
                "at_risk_coef": round(agg_dir.get(disp, 0.0), 4),
            })
        native_method = "Logistic Regression standardized coefficient magnitudes & At-Risk directional sign"

    perm_rows: list[dict[str, Any]] = []
    perm_note = ""
    if eval_X is not None and len(eval_X) >= 6 and len(np.unique(eval_y)) >= 2:
        try:
            perm = permutation_importance(
                winner_est,
                eval_X,
                eval_y,
                scoring="f1_macro",
                n_repeats=5,
                random_state=random_state,
                n_jobs=1,
            )
            for col_nm, m_v, s_v in zip(eval_X.columns, perm.importances_mean, perm.importances_std):
                perm_rows.append({
                    "feature": _map_transformed_feature_name(str(col_nm), feature_cols),
                    "mean_drop_f1": round(float(m_v), 4),
                    "std_drop_f1": round(float(s_v), 4),
                })
            perm_rows.sort(key=lambda r: r["mean_drop_f1"], reverse=True)
        except Exception as exc:
            perm_note = f"Permutation importance unavailable ({exc})."
    else:
        perm_note = "Permutation importance skipped (< 6 validation samples or single class)."

    return {
        "native_method": native_method,
        "native_importances": native_rows,
        "permutation_importances": perm_rows,
        "permutation_note": perm_note,
        "statistical_notice": (
            "Feature importance reflects statistical predictive association within historical training/validation records, "
            "not causal proof. Full global/local SHAP explainability & What-If analysis unlock in Phase G7."
        ),
    }


def compute_academic_group_performance(
    df_slice: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_group_size: int = MIN_GROUP_EVALUATION_SAMPLES,
) -> dict[str, Any]:
    """
    Slice performance across Department, Semester, Subject, and Academic Session without exposing
    student identifiers and suppressing metrics when n < min_group_size.
    """
    dims = [
        ("department_name", "Department"),
        ("semester", "Semester"),
        ("subject_name", "Subject"),
        ("academic_session", "Academic Session"),
    ]
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    results: list[dict[str, Any]] = []

    for col_key, dim_lbl in dims:
        if col_key not in df_slice.columns:
            continue
        vals = df_slice[col_key].fillna("").astype(str).str.strip()
        non_empty = [v for v in sorted(vals.unique()) if v]
        for grp_val in non_empty:
            mask = (vals == grp_val).to_numpy()
            cnt = int(mask.sum())
            if cnt < min_group_size:
                results.append({
                    "dimension": dim_lbl,
                    "group": grp_val,
                    "sample_count": cnt,
                    "status": f"Suppressed (n < {min_group_size})",
                    "accuracy": None,
                    "macro_f1": None,
                    "at_risk_recall": None,
                })
            else:
                yt_g = y_t[mask]
                yp_g = y_p[mask]
                acc = round(float(accuracy_score(yt_g, yp_g)), 4)
                mf1 = round(float(f1_score(yt_g, yp_g, average="macro", zero_division=0)), 4)
                ar_sup = int((yt_g == 0).sum())
                ar_rec = (
                    round(float(recall_score(yt_g == 0, yp_g == 0, zero_division=0)), 4)
                    if ar_sup > 0
                    else None
                )
                results.append({
                    "dimension": dim_lbl,
                    "group": grp_val,
                    "sample_count": cnt,
                    "status": "Reported",
                    "accuracy": acc,
                    "macro_f1": mf1,
                    "at_risk_recall": ar_rec,
                })

    return {
        "min_group_size": min_group_size,
        "rows": results,
        "fairness_notice": (
            f"Groups with fewer than {min_group_size} evaluated records are suppressed to avoid misleading small-sample rates. "
            "No identifiable student IDs are exposed, no sensitive demographic attributes are used as predictive features, "
            "and subgroup differences reflect sample composition rather than unsupported fairness guarantees."
        ),
    }


def compute_uncertainty_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Wilson 95% CI on accuracy and bootstrap 95% CI on Macro-F1 when test size allows."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n = len(y_t)
    if n < 5:
        return {
            "available": False,
            "n_samples": n,
            "warning": f"Evaluation slice too small (n={n} < 5) for uncertainty intervals.",
        }

    p_hat = float(accuracy_score(y_t, y_p))
    z = 1.96
    denom = 1.0 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * n)) / n)) / denom
    acc_ci = [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]

    f1_ci: Optional[list[float]] = None
    if n >= 10 and len(np.unique(y_t)) >= 2:
        rng = np.random.RandomState(seed)
        boots: list[float] = []
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            boots.append(float(f1_score(y_t[idx], y_p[idx], average="macro", zero_division=0)))
        f1_ci = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]

    warn = (
        f"Small evaluation sample warning (n={n} < 30): confidence intervals are wide and provisional."
        if n < 30
        else ""
    )
    return {
        "available": True,
        "n_samples": n,
        "accuracy_ci_95": acc_ci,
        "macro_f1_ci_95": f1_ci,
        "warning": warn,
    }


def build_g4_evaluation_artifacts(
    *,
    best_algo: str,
    winner_base_est: Any,
    deployed_winner: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_preds: np.ndarray,
    test_probs: Optional[np.ndarray],
    test_cls: Optional[np.ndarray],
    val_preds: np.ndarray,
    val_probs: Optional[np.ndarray],
    val_cls: Optional[np.ndarray],
    eval_source_df: pd.DataFrame,
    feature_cols: list[str],
    cv_splitter: Any,
    groups_train: Optional[pd.Series],
    split_info: dict[str, Any],
    probabilities_calibrated: bool,
    calibration_strategy: str,
    calibration_notes: str,
    calibration_samples: int,
    calibration_min_class: int,
    ind_test_metrics: dict[str, Any],
    val_metrics_rec: dict[str, Any],
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute and assemble all genuine Phase G4 persisted evaluation artifacts once per run."""
    val_slice_y = y_val if (split_info["has_separate_val"] and not X_val.empty) else y_train
    val_slice_X = X_val if (split_info["has_separate_val"] and not X_val.empty) else X_train

    y_group = np.asarray(y_test, dtype=int)
    p_group = np.asarray(test_preds, dtype=int)
    grp_df = eval_source_df

    return {
        "artifact_version": "g4_v1",
        "validation_confusion": compute_misclassification_analysis(val_metrics_rec.get("confusion_matrix") or []),
        "test_confusion": compute_misclassification_analysis(ind_test_metrics.get("confusion_matrix") or []),
        "validation_curves": compute_roc_and_pr_curves(val_slice_y, val_probs, val_cls),
        "test_curves": compute_roc_and_pr_curves(y_test, test_probs, test_cls),
        "calibration_reliability": compute_calibration_reliability(
            y_test,
            test_probs,
            test_cls,
            is_calibrated=probabilities_calibrated,
            calibration_strategy=calibration_strategy,
            calibration_notes=calibration_notes,
            calibration_samples=calibration_samples,
            calibration_min_class=calibration_min_class,
            brier_score_val=ind_test_metrics.get("brier_score"),
            log_loss_val=ind_test_metrics.get("log_loss"),
        ),
        "learning_curves": compute_learning_curves(
            winner_base_est,
            X_train,
            y_train,
            cv_splitter=cv_splitter,
            groups_train=groups_train,
            strategy_family=split_info["strategy_family"],
            random_state=random_state,
        ),
        "feature_importance": compute_initial_feature_importance(
            winner_base_est,
            val_slice_X,
            val_slice_y,
            feature_cols=feature_cols,
            algorithm_name=best_algo,
            random_state=random_state,
        ),
        "group_analysis": compute_academic_group_performance(grp_df, y_group, p_group),
        "uncertainty_intervals": compute_uncertainty_intervals(y_test, test_preds, seed=random_state),
    }


def get_model_evaluation_report_data(
    auth_ctx: AuthContext,
    training_id: int,
    db_url: str | None = None,
) -> dict[str, Any]:
    """Fetch persisted Phase G4 evaluation payload enforcing Faculty / HOD / Principal read scopes."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        th = session.get(TrainingHistory, int(training_id))
        if th is None:
            raise ValueError("Training run not found.")
        reg = session.get(MLModelRegistry, int(th.model_id))
        if reg is None:
            raise ValueError("Associated model record not found.")
        enforce_college_scope(actor, reg.college_id)

        role = normalize_role(actor.role)
        if role == "faculty" and th.trained_by_user_id is not None and int(th.trained_by_user_id) != int(actor.user_id):
            raise PermissionError("Access denied: evaluation belongs to another faculty member.")
        if role == "hod" and th.department_id is not None and int(th.department_id) != int(actor.department_id):
            raise PermissionError("Access denied: evaluation belongs to a different department.")

        ds_obj = session.get(MLTrainingDataset, int(th.training_dataset_id)) if th.training_dataset_id else None
        dept_obj = session.get(Department, int(th.department_id)) if th.department_id else None
        trainer_user = session.get(User, int(th.trained_by_user_id)) if th.trained_by_user_id else None

        ev_rows = session.execute(
            select(MLAlgorithmEvaluation)
            .where(MLAlgorithmEvaluation.model_id == reg.model_id)
            .order_by(MLAlgorithmEvaluation.is_selected.desc(), MLAlgorithmEvaluation.macro_f1.desc(), MLAlgorithmEvaluation.eval_id)
        ).scalars().all()

        eval_list: list[dict[str, Any]] = []
        for ev in ev_rows:
            status_val = getattr(ev, "status", "Completed")
            eval_list.append({
                "Algorithm": ev.algorithm_name,
                "Status": status_val,
                "Recommended": bool(ev.is_selected),
                "Val Accuracy": round(float(ev.accuracy), 4) if status_val == "Completed" else None,
                "Balanced Accuracy": round(float(ev.balanced_accuracy), 4) if status_val == "Completed" else None,
                "Macro Precision": round(float(ev.macro_precision), 4) if status_val == "Completed" else None,
                "Macro Recall": round(float(ev.macro_recall), 4) if status_val == "Completed" else None,
                "Macro F1": round(float(ev.macro_f1), 4) if status_val == "Completed" else None,
                "Weighted F1": round(float(ev.weighted_f1), 4) if status_val == "Completed" else None,
                "Train Macro-F1": round(float(ev.train_macro_f1), 4) if getattr(ev, "train_macro_f1", None) is not None else None,
                "At-Risk Precision": round(float(ev.at_risk_precision), 4) if status_val == "Completed" else None,
                "At-Risk Recall": round(float(ev.at_risk_recall), 4) if status_val == "Completed" else None,
                "At-Risk F1": round(float(ev.at_risk_f1), 4) if status_val == "Completed" else None,
                "CV Mean": round(float(ev.cv_macro_f1), 4) if ev.cv_macro_f1 is not None else None,
                "CV Std": round(float(ev.cv_std), 4) if ev.cv_std is not None else None,
                "ROC-AUC (OvR)": round(float(ev.roc_auc_ovr), 4) if ev.roc_auc_ovr is not None else None,
                "PR-AUC (At-Risk)": round(float(ev.pr_auc_at_risk), 4) if getattr(ev, "pr_auc_at_risk", None) is not None else None,
                "Brier Score": round(float(ev.brier_score), 4) if ev.brier_score is not None else None,
                "Log Loss": round(float(ev.log_loss_val), 4) if ev.log_loss_val is not None else None,
                "Duration (s)": round(float(ev.fit_time_sec), 3) if ev.fit_time_sec is not None else None,
                "CV Fold Scores": json.loads(getattr(ev, "cv_fold_scores_json", "[]") or "[]"),
                "Split Role": getattr(ev, "split_role", "validation"),
                "Notes": getattr(ev, "error_message", ""),
                "Hyperparameters": json.loads(ev.hyperparameters_json or "{}"),
                "Confusion Matrix": json.loads(ev.confusion_matrix_json or "[]"),
                "Per-Class Metrics": json.loads(getattr(ev, "per_class_metrics_json", "{}") or "{}"),
                "Classification Report": getattr(ev, "classification_report_text", ""),
            })

        eval_meta = json.loads(reg.evaluation_metrics or "{}")
        artifacts = json.loads(getattr(reg, "evaluation_artifacts_json", "{}") or "{}")
        split_details = json.loads(getattr(th, "split_details_json", "{}") or "{}")
        prov_confirmed = bool(getattr(ds_obj, "provenance_confirmed", False)) if ds_obj else False
        src_type = getattr(th, "dataset_source_type", "historical_upload")

        return {
            "training_id": int(th.training_id),
            "model_id": int(reg.model_id),
            "model_version": reg.model_version,
            "selected_algorithm": getattr(th, "selected_algorithm", "") or reg.model_name,
            "dataset_id": th.training_dataset_id,
            "dataset_reference": th.dataset_reference,
            "dataset_version": getattr(th, "training_dataset_version", None),
            "dataset_source_type": src_type,
            "provenance_confirmed": prov_confirmed,
            "provenance_confirmed_at": getattr(ds_obj, "provenance_confirmed_at", None) if ds_obj else None,
            "provenance_notes": getattr(ds_obj, "provenance_notes", "") if ds_obj else "",
            "department_name": dept_obj.department_name if dept_obj else (ds_obj.department_name if ds_obj else "College-Wide"),
            "subject_name": ds_obj.subject_name if ds_obj else "",
            "academic_session": ds_obj.academic_session if ds_obj else "",
            "trained_by_name": trainer_user.name if trainer_user else "Faculty",
            "trained_at": th.trained_at,
            "training_mode": getattr(th, "training_mode", "quick"),
            "validation_strategy": th.validation_strategy,
            "target_definition": getattr(reg, "target_definition", ""),
            "feature_schema": json.loads(reg.feature_schema or "[]"),
            "algorithms_requested": json.loads(getattr(th, "algorithms_run_json", "[]") or "[]"),
            "completed_count": int(getattr(th, "completed_count", 0)),
            "failed_count": int(getattr(th, "failed_count", 0)),
            "skipped_count": int(getattr(th, "skipped_count", 0)),
            "training_duration_sec": th.training_duration_sec,
            "split_details": split_details,
            "baseline_macro_f1": getattr(reg, "baseline_macro_f1", None),
            "acceptance_passed": bool(getattr(reg, "acceptance_passed", False)),
            "acceptance_notes": getattr(reg, "acceptance_notes", ""),
            "production_eligible": bool(
                getattr(reg, "acceptance_passed", False)
                and src_type == "historical_upload"
                and prov_confirmed
            ),
            "model_status": getattr(reg, "status", "candidate"),
            "is_active": bool(reg.is_active),
            "probabilities_calibrated": bool(eval_meta.get("probabilities_calibrated")),
            "validation_summary": eval_meta.get("validation") or {},
            "independent_test": eval_meta.get("independent_test") or {},
            "regressor": eval_meta.get("regressor") or {},
            "dataset_missing_summary": json.loads(ds_obj.missing_summary_json or "{}") if ds_obj else {},
            "dataset_class_distribution": json.loads(ds_obj.class_distribution_json or "{}") if ds_obj else {},
            "dataset_warnings": json.loads(ds_obj.validation_warnings_json or "[]") if ds_obj else [],
            "artifacts": artifacts,
            "evaluations_df": pd.DataFrame(eval_list),
        }


def generate_evaluation_csv_bytes(eval_data: dict[str, Any]) -> bytes:
    """Export evaluation metrics table with explicit provenance & synthetic watermark header comments."""
    df = eval_data.get("evaluations_df")
    if df is None or df.empty:
        return b"No evaluation metrics recorded.\n"
    keep = [
        c for c in [
            "Algorithm", "Status", "Recommended", "Val Accuracy", "Balanced Accuracy",
            "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1",
            "At-Risk Precision", "At-Risk Recall", "CV Mean", "CV Std",
            "ROC-AUC (OvR)", "PR-AUC (At-Risk)", "Duration (s)", "Train Macro-F1", "Notes",
        ] if c in df.columns
    ]
    lines = [
        f"# SISTec-R AI Model Evaluation Metrics | Run #{eval_data['training_id']} | Model {eval_data['selected_algorithm']} ({eval_data['model_version']})",
        f"# Dataset: {eval_data['dataset_reference']} | Source: {eval_data['dataset_source_type']} | Provenance Confirmed: {eval_data['provenance_confirmed']}",
        f"# Acceptance Passed: {eval_data['acceptance_passed']} | Production Active: {eval_data['is_active']}",
    ]
    if eval_data.get("dataset_source_type") == "synthetic_demo":
        lines.insert(0, "# WATERMARK: SYNTHETIC DEMONSTRATION DATASET — DO NOT USE FOR REAL INSTITUTIONAL DECISIONS OR PRODUCTION")
    csv_body = df[keep].fillna("N/A").to_csv(index=False)
    return ("\n".join(lines) + "\n" + csv_body).encode("utf-8")


def generate_algorithm_comparison_excel_bytes(eval_data: dict[str, Any]) -> bytes:
    """Generate structured multi-sheet Excel workbook of Phase G4 comparison, evaluation & reliability checks."""
    buf = io.BytesIO()
    is_synth = eval_data.get("dataset_source_type") == "synthetic_demo"
    ind = eval_data.get("independent_test") or {}
    artifacts = eval_data.get("artifacts") or {}
    val_sum = eval_data.get("validation_summary") or {}

    summary_rows = [
        {"Field": "Institution", "Value": "SISTec-R"},
        {"Field": "Watermark / Governance Notice", "Value": "SYNTHETIC DEMONSTRATION — BLOCKED FROM PRODUCTION" if is_synth else ("Provenance Verified Historical" if eval_data.get("provenance_confirmed") else "Provenance Unconfirmed (Blocked from Production)")},
        {"Field": "Training Run ID", "Value": eval_data.get("training_id")},
        {"Field": "Model ID & Version", "Value": f"#{eval_data.get('model_id')} ({eval_data.get('model_version')})"},
        {"Field": "Dataset & Version", "Value": eval_data.get("dataset_reference")},
        {"Field": "Dataset Source Type", "Value": eval_data.get("dataset_source_type")},
        {"Field": "Dataset Provenance Confirmed", "Value": str(eval_data.get("provenance_confirmed"))},
        {"Field": "Validation Strategy", "Value": eval_data.get("validation_strategy")},
        {"Field": "Selected Candidate", "Value": eval_data.get("selected_algorithm")},
        {"Field": "Validation Macro-F1", "Value": val_sum.get("macro_f1", "N/A")},
        {"Field": "Independent Test Macro-F1", "Value": ind.get("macro_f1", "N/A")},
        {"Field": "Independent Test At-Risk Recall", "Value": ind.get("at_risk_recall", "N/A")},
        {"Field": "Probabilities Calibrated", "Value": "Yes" if eval_data.get("probabilities_calibrated") else "N/A (Unavailable)"},
        {"Field": "Statistical Acceptance", "Value": "PASSED" if eval_data.get("acceptance_passed") else "BLOCKED"},
        {"Field": "Production Activation Status", "Value": "Active" if eval_data.get("is_active") else "Inactive (Phase G5 Required)"},
        {"Field": "Acceptance Notes", "Value": eval_data.get("acceptance_notes", "")},
    ]

    df_eval = eval_data.get("evaluations_df")
    if df_eval is not None and not df_eval.empty:
        exp_cols = [c for c in [
            "Algorithm", "Status", "Recommended", "Val Accuracy", "Balanced Accuracy",
            "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1",
            "At-Risk Precision", "At-Risk Recall", "CV Mean", "CV Std",
            "ROC-AUC (OvR)", "PR-AUC (At-Risk)", "Duration (s)", "Train Macro-F1", "Notes",
        ] if c in df_eval.columns]
        algo_df = df_eval[exp_cols].fillna("N/A")
    else:
        algo_df = pd.DataFrame([{"Notice": "No algorithm evaluation records found."}])

    per_cls = ind.get("per_class") or val_sum.get("per_class") or {}
    cls_rows = [
        {"Class": lbl, **per_cls.get(lbl, {"precision": "N/A", "recall": "N/A", "f1": "N/A", "support": 0})}
        for lbl in ml_validation.CLASS_LABELS
    ]

    fi_info = artifacts.get("feature_importance") or {}
    fi_rows = fi_info.get("permutation_importances") or fi_info.get("native_importances") or [{"Notice": "Not recorded for this legacy run."}]
    grp_rows = (artifacts.get("group_analysis") or {}).get("rows") or [{"Notice": "Group slices unavailable or below threshold."}]

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, index=False, sheet_name="Run_Summary")
        algo_df.to_excel(writer, index=False, sheet_name="Algorithm_Comparison")
        pd.DataFrame(cls_rows).to_excel(writer, index=False, sheet_name="Classification_Report")
        pd.DataFrame(fi_rows).to_excel(writer, index=False, sheet_name="Feature_Importance")
        pd.DataFrame(grp_rows).to_excel(writer, index=False, sheet_name="Academic_Groups")
    return buf.getvalue()


def generate_model_evaluation_pdf_bytes(eval_data: dict[str, Any]) -> bytes:
    """Generate clean multi-page PDF model evaluation report using matplotlib PdfPages."""
    buf = io.BytesIO()
    is_synth = eval_data.get("dataset_source_type") == "synthetic_demo"
    val_sum = eval_data.get("validation_summary") or {}
    ind = eval_data.get("independent_test") or {}
    artifacts = eval_data.get("artifacts") or {}
    cal_info = artifacts.get("calibration_reliability") or {}
    uncer = artifacts.get("uncertainty_intervals") or {}
    df_eval = eval_data.get("evaluations_df")

    with PdfPages(buf) as pdf:
        # Page 1: Executive Summary, Governance & Selected Model Metrics
        fig = Figure(figsize=(11.69, 8.27), dpi=150)
        fig.text(0.04, 0.94, f"SISTec-R AI Model Evaluation Report — Run #{eval_data['training_id']}", fontsize=15, fontweight="bold", color="#1B2340")
        if is_synth:
            fig.text(
                0.04, 0.90,
                "WATERMARK: SYNTHETIC DEMONSTRATION RUN — METRICS DO NOT REFLECT REAL ACCURACY (PRODUCTION BLOCKED)",
                fontsize=9.5, fontweight="bold", color="#B91C1C",
            )
        else:
            prov_txt = "Confirmed Institutional Provenance" if eval_data.get("provenance_confirmed") else "Unconfirmed Provenance (Production Activation Blocked)"
            fig.text(0.04, 0.90, f"Dataset Provenance: {prov_txt} | Source: {eval_data.get('dataset_source_type')}", fontsize=9.5, color="#0F766E")

        y_cursor = 0.84
        summary_lines = [
            f"Dataset & Version: {eval_data.get('dataset_reference')} (v{eval_data.get('dataset_version') or 1}) | Dept: {eval_data.get('department_name')}",
            f"Training Mode: {eval_data.get('training_mode')} | Validation Strategy: {eval_data.get('validation_strategy')} | Trained At: {eval_data.get('trained_at')}",
            f"Selected Candidate: {eval_data.get('selected_algorithm')} ({eval_data.get('model_version')}) | Model ID: #{eval_data.get('model_id')}",
            f"Algorithms Completed: {eval_data.get('completed_count')} | Failed: {eval_data.get('failed_count')} | Skipped: {eval_data.get('skipped_count')}",
            f"Validation Macro-F1: {val_sum.get('macro_f1', 'N/A')} | Baseline Macro-F1: {eval_data.get('baseline_macro_f1', 'N/A')} | Val At-Risk Recall: {val_sum.get('at_risk_recall', 'N/A')}",
            f"Independent Test (Untouched n={ind.get('test_samples', 0)}): Accuracy={ind.get('accuracy', 'N/A')}, Macro-F1={ind.get('macro_f1', 'N/A')}, At-Risk Recall={ind.get('at_risk_recall', 'N/A')}",
            f"Probability Calibration: {'Available (' + str(cal_info.get('calibration_strategy', 'sigmoid')) + ')' if eval_data.get('probabilities_calibrated') else 'N/A (Unavailable — raw probabilities withheld)'} | Brier={ind.get('brier_score', 'N/A')} | LogLoss={ind.get('log_loss', 'N/A')}",
            f"Acceptance Status: {'PASSED' if eval_data.get('acceptance_passed') else 'BLOCKED'} | Production Active: {'YES' if eval_data.get('is_active') else 'NO (is_active=False)'}",
            f"Acceptance Rationale: {eval_data.get('acceptance_notes', '')}",
            f"Uncertainty Bounds: Acc 95% CI={uncer.get('accuracy_ci_95', 'N/A')} | Macro-F1 95% CI={uncer.get('macro_f1_ci_95', 'N/A')}",
            "Decision-Support Caveat: All outputs are pre-exam predictive estimates intended strictly for Faculty mentoring support.",
        ]
        for line in summary_lines:
            fig.text(0.04, y_cursor, line[:135], fontsize=8.8, color="#1E293B")
            y_cursor -= 0.042

        # Per-class test classification table
        per_cls = ind.get("per_class") or val_sum.get("per_class") or {}
        cls_table_rows = []
        for lbl in ml_validation.CLASS_LABELS:
            m = per_cls.get(lbl, {})
            cls_table_rows.append([lbl, str(m.get("precision", "N/A")), str(m.get("recall", "N/A")), str(m.get("f1", "N/A")), str(m.get("support", 0))])
        ax_cls = fig.add_axes([0.04, 0.08, 0.92, 0.25])
        ax_cls.axis("off")
        ax_cls.set_title("Per-Class Independent Test Metrics", loc="left", fontsize=10, fontweight="bold", color="#1B2340")
        tbl_c = ax_cls.table(
            cellText=cls_table_rows,
            colLabels=["Class", "Precision", "Recall", "F1-Score", "Support"],
            loc="upper left",
            cellLoc="left",
        )
        tbl_c.auto_set_font_size(False)
        tbl_c.set_fontsize(8)
        tbl_c.scale(1.0, 1.45)
        for (ri, _), cell in tbl_c.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if ri == 0:
                cell.set_facecolor("#1B2340")
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
        fig.text(0.96, 0.03, "Page 1 of 2", ha="right", fontsize=7.5, color="#475569")
        pdf.savefig(fig)

        # Page 2: All 10 Algorithms Comparison Table
        fig2 = Figure(figsize=(11.69, 8.27), dpi=150)
        fig2.text(0.04, 0.94, f"10-Algorithm Comparison Table — Run #{eval_data['training_id']}", fontsize=14, fontweight="bold", color="#1B2340")
        if is_synth:
            fig2.text(0.04, 0.90, "WATERMARK: SYNTHETIC DEMONSTRATION DATASET — DO NOT USE FOR REAL DECISIONS", fontsize=9, fontweight="bold", color="#B91C1C")
        ax2 = fig2.add_axes([0.03, 0.08, 0.94, 0.78])
        ax2.axis("off")
        if df_eval is not None and not df_eval.empty:
            p_cols = [c for c in ["Algorithm", "Status", "Recommended", "Val Accuracy", "Macro F1", "At-Risk Recall", "CV Mean", "CV Std", "ROC-AUC (OvR)", "Duration (s)"] if c in df_eval.columns]
            chunk = df_eval[p_cols].fillna("N/A").head(15)
            tbl2 = ax2.table(
                cellText=[[str(v)[:24] for v in r] for r in chunk.values.tolist()],
                colLabels=p_cols,
                loc="upper center",
                cellLoc="left",
            )
            tbl2.auto_set_font_size(False)
            tbl2.set_fontsize(7.2)
            tbl2.scale(1.0, 1.5)
            for (ri, _), cell in tbl2.get_celld().items():
                cell.set_edgecolor("#CBD5E1")
                if ri == 0:
                    cell.set_facecolor("#1B2340")
                    cell.set_text_props(color="#FFFFFF", fontweight="bold")
        fig2.text(0.04, 0.03, "SISTec-R AI Student Performance Analytics • Phase G4 Auditable Evaluation Report", fontsize=7.5, color="#64748B")
        fig2.text(0.96, 0.03, "Page 2 of 2", ha="right", fontsize=7.5, color="#475569")
        pdf.savefig(fig2)

    return buf.getvalue()
