from datetime import datetime
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import database

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

ML_FEATURES = [
    "Attendance (%)",
    "Internal Test 1 (out of 28)",
    "Internal Test 2 (out of 42)",
    "Assignment Score (out of 10)",
    "Practical Marks (out of 50)",
    "Exam Benchmark (out of 100)",
]

PRE_EXAM_FEATURES = [
    "Attendance (%)",
    "Internal Test 1 (out of 28)",
    "Internal Test 2 (out of 42)",
    "Assignment Score (out of 10)",
    "Practical Marks (out of 50)",
]

CLASS_MAP = {"At Risk": 0, "Average": 1, "Good": 2}
INV_CLASS_MAP = {0: "At Risk", 1: "Average", 2: "Good"}


def compute_overall_score(internal_1: float, internal_2: float, assignment: float, practical: float, exam_marks: float) -> float:
    avg_mst_20 = ((internal_1 + internal_2) / 70.0) * 20.0
    continuous_pct = ((avg_mst_20 + assignment + practical) / 80.0) * 100.0
    if exam_marks is None or exam_marks <= 0:
        return round(continuous_pct, 1)
    return round((0.40 * continuous_pct) + (0.60 * exam_marks), 1)


def generate_counterfactual_plan(attendance: float, internal_1: float, internal_2: float, assignment: float, practical: float, exam_marks: float, overall_score: float, thresholds: dict) -> str:
    """
    Generate realistic, constraint-aware counterfactual recourse (2025-2026 SC2R style)
    targeting modifiable factors (attendance, upcoming MST-II, assignments, practicals).
    """
    risk_att = thresholds["risk_att"]
    risk_score = thresholds["risk_score"]
    good_att = thresholds["good_att"]
    good_score = thresholds["good_score"]

    actions = []
    if attendance < risk_att:
        delta_att = round(risk_att - attendance, 1)
        actions.append(f"Raise attendance by +{delta_att}% (to reach {risk_att:g}% minimum)")
    elif attendance < good_att:
        delta_good = round(good_att - attendance, 1)
        actions.append(f"Raise attendance by +{delta_good}% (to reach {good_att:g}% Good target)")

    if overall_score < risk_score:
        gap = round(risk_score - overall_score, 1)
        # Practical + MST-II + Assignment recovery path
        needed_i2 = min(42.0 - internal_2, round((gap / 100.0) * 42.0 + 3.0, 1))
        actions.append(f"Close {gap}% score deficit (e.g., +{max(2.0, needed_i2):g} marks in MST-II / assignments)")
    elif overall_score < good_score:
        gap_good = round(good_score - overall_score, 1)
        actions.append(f"Improve overall score by +{gap_good}% across upcoming practicals and exams")

    if not actions:
        return "Target met across attendance and assessments. Maintain consistency."
    return " | ".join(actions)


def classify_student_record(attendance: float, internal_1: float, internal_2: float, assignment: float, practical: float, exam_marks: float, college_id: int = None, db_url: str = None):
    if db_url:
        from backend import repositories as repo
        thresholds = repo.get_college_thresholds(college_id=college_id, db_url=db_url)
    else:
        thresholds = database.get_thresholds(college_id=college_id)
    overall_score = compute_overall_score(internal_1, internal_2, assignment, practical, exam_marks)

    risk_att = thresholds["risk_att"]
    risk_score = thresholds["risk_score"]
    good_att = thresholds["good_att"]
    good_score = thresholds["good_score"]

    if attendance < risk_att or overall_score < risk_score:
        category = "At Risk"
        if attendance < risk_att and overall_score < risk_score:
            reason = f"Low attendance (<{risk_att:g}%) and low overall (<{risk_score:g}%)"
        elif attendance < risk_att:
            reason = f"Low attendance (below {risk_att:g}%)"
        elif (internal_1 + internal_2) < 30:
            reason = "Low internal test marks"
        elif practical < 25:
            reason = "Low practical / viva marks"
        else:
            reason = f"Low overall score (below {risk_score:g}%)"
    elif attendance >= good_att and overall_score >= good_score:
        category = "Good"
        if attendance >= 85 and overall_score >= 80:
            reason = "High attendance and strong overall marks"
        elif (internal_1 + internal_2) >= 50:
            reason = "Strong internal test scores"
        else:
            reason = "Consistent attendance and practicals"
    else:
        category = "Average"
        if attendance < good_att:
            reason = f"Attendance below {good_att:g}% target"
        elif (internal_1 + internal_2) < 42:
            reason = "Moderate internal test marks"
        else:
            reason = "Satisfactory baseline progress"

    recovery_plan = generate_counterfactual_plan(
        attendance, internal_1, internal_2, assignment, practical, exam_marks, overall_score, thresholds
    )
    return category, overall_score, reason, recovery_plan


def load_raw_dataframe(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    # Smart header recovery for multi-header college sheets
    # Check if column names look unnamed/blank and locate actual header row
    unnamed_ratio = sum(1 for c in df.columns if str(c).startswith("Unnamed") or str(c).strip() == "") / max(1, len(df.columns))
    if unnamed_ratio > 0.4:
        uploaded_file.seek(0)
        raw_df = pd.read_csv(uploaded_file, header=None) if name.endswith(".csv") else pd.read_excel(uploaded_file, header=None)
        header_idx = None
        for idx in range(min(15, len(raw_df))):
            row_vals = " ".join(str(x).lower() for x in raw_df.iloc[idx].tolist() if pd.notna(x))
            if any(k in row_vals for k in ["enrollment", "roll", "student_id", "student id", "attendance"]):
                header_idx = idx
                break
        if header_idx is not None:
            new_cols = [str(c).strip() if pd.notna(c) else f"Col_{i}" for i, c in enumerate(raw_df.iloc[header_idx].tolist())]
            df = raw_df.iloc[header_idx + 1 :].copy()
            df.columns = new_cols
            df = df.dropna(how="all").reset_index(drop=True)

    return df


def auto_detect_column_mapping(columns: list) -> dict:
    """Delegate column mapping detection to the strict multi-college upload validator."""
    from backend.upload_validator import detect_column_mapping
    return detect_column_mapping(columns)


def _safe_num(val, default_val=0.0, min_v=0.0, max_v=100.0):
    try:
        if pd.isna(val) or str(val).strip() == "":
            return default_val
        num = float(str(val).replace("%", "").strip())
        return max(min_v, min(max_v, num))
    except (TypeError, ValueError):
        return default_val


def clean_and_prepare_records(df: pd.DataFrame, col_map: dict, college_id: int = None) -> pd.DataFrame:
    cleaned = []
    seen_ids = set()

    for idx, row in df.iterrows():
        raw_id = row.get(col_map["student_id"]) if col_map.get("student_id") else f"ROW_{idx+1}"
        if pd.isna(raw_id) or str(raw_id).strip() == "":
            continue
        anon_id = database.anonymize_id(str(raw_id))
        if anon_id in seen_ids:
            continue
        seen_ids.add(anon_id)

        att = _safe_num(row.get(col_map["attendance"]) if col_map.get("attendance") else 75.0, 75.0, 0.0, 100.0)
        i1 = _safe_num(row.get(col_map["internal_1"]) if col_map.get("internal_1") else 14.0, 14.0, 0.0, 28.0)
        i2 = _safe_num(row.get(col_map["internal_2"]) if col_map.get("internal_2") else 24.0, 24.0, 0.0, 42.0)
        asn = _safe_num(row.get(col_map["assignment"]) if col_map.get("assignment") else 7.0, 7.0, 0.0, 10.0)
        prac = _safe_num(row.get(col_map["practical"]) if col_map.get("practical") else 32.0, 32.0, 0.0, 50.0)

        # If exam marks missing, estimate continuous baseline
        avg_mst_20 = ((i1 + i2) / 70.0) * 20.0
        cont_pct = ((avg_mst_20 + asn + prac) / 80.0) * 100.0
        exam = _safe_num(row.get(col_map["exam_marks"]) if col_map.get("exam_marks") else cont_pct, cont_pct, 0.0, 100.0)

        cat, ovr, reason, recovery = classify_student_record(att, i1, i2, asn, prac, exam, college_id=college_id)
        cleaned.append({
            "student_id": anon_id,
            "attendance": round(att, 1),
            "internal_1": round(i1, 1),
            "internal_2": round(i2, 1),
            "assignment": round(asn, 1),
            "practical": round(prac, 1),
            "exam_marks": round(exam, 1),
            "overall_score": ovr,
            "category": cat,
            "main_reason": reason,
            "recovery_plan": recovery,
        })

    return pd.DataFrame(cleaned)


def train_models_from_db():
    """
    Legacy training function disabled to prevent pre-exam data leakage
    (previously trained on current unlabelled Student exam_marks).
    Use backend.ml_pipeline.train_historical_models() instead.
    """
    return None, (
        "Legacy leakage training via train_models_from_db() is disabled. "
        "Upload a historical labelled dataset with actual final outcomes and train via ml_pipeline.train_historical_models()."
    )


def load_trained_bundle():
    rf_path = os.path.join(MODELS_DIR, "random_forest.joblib")
    reg_path = os.path.join(MODELS_DIR, "rf_regressor.joblib")
    meta_path = os.path.join(MODELS_DIR, "evaluation_metadata.joblib")
    if not (os.path.exists(rf_path) and os.path.exists(reg_path) and os.path.exists(meta_path)):
        return None
    rf = joblib.load(rf_path)
    reg = joblib.load(reg_path)
    meta = joblib.load(meta_path)
    explainer = shap.TreeExplainer(rf)
    return {"rf": rf, "regressor": reg, "meta": meta, "explainer": explainer}


def predict_single(
    attendance: float,
    internal_1: float,
    internal_2: float,
    assignment: float,
    practical: float,
    exam_marks: float = None,
    college_id: int = None,
    previous_performance: float = None,
    previous_backlogs: int = 0,
    models_dir: str = None,
    db_url: str = None,
    quiz: float = None,
    bundle_override: dict = None,
):
    from backend import ml_pipeline
    from backend import repositories as repo

    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hist_bundle = bundle_override if bundle_override is not None else ml_pipeline.load_active_historical_bundle(models_dir=models_dir, college_id=college_id)
    prev_perf_val = float(previous_performance) if previous_performance is not None else compute_overall_score(internal_1, internal_2, assignment, practical, 0.0)

    if hist_bundle is not None:
        # Preserve None/NaN when previous_performance is absent so trained SimpleImputer applies median consistently
        prev_perf_input = float(previous_performance) if previous_performance is not None else np.nan
        quiz_input = float(quiz) if quiz is not None else np.nan
        single_df = pd.DataFrame([{
            "attendance": attendance,
            "internal_1": internal_1,
            "internal_2": internal_2,
            "internal_marks": internal_1 + internal_2,
            "assignment": assignment,
            "assignment_marks": assignment,
            "quiz": quiz_input,
            "quiz_marks": quiz_input,
            "practical": practical,
            "practical_marks": practical,
            "previous_performance": prev_perf_input,
            "previous_backlogs": int(previous_backlogs or 0),
        }])
        pred_df = ml_pipeline.predict_pre_exam_dataframe(single_df, hist_bundle)
        row_p = pred_df.iloc[0]
        ml_category = str(row_p["ml_predicted_category"])
        raw_est = row_p.get("ml_estimated_final_marks")
        est_marks = (
            float(raw_est)
            if raw_est is not None and not pd.isna(raw_est)
            else compute_overall_score(internal_1, internal_2, assignment, practical, prev_perf_val)
        )
        raw_probs_dict = row_p["ml_probabilities"] if isinstance(row_p["ml_probabilities"], dict) else {}
        is_cal = bool(hist_bundle.get("probabilities_calibrated"))
        # Expose probability distribution only when properly calibrated
        probs_dict = raw_probs_dict if is_cal else {}
        confidence = round(float(max(probs_dict.values())), 1) if (is_cal and probs_dict) else 0.0

        _, _, policy_reason, recovery_plan = classify_student_record(
            attendance, internal_1, internal_2, assignment, practical, est_marks, college_id=college_id, db_url=db_url
        )

        # Compute SHAP contributions strictly aligned to the active/candidate classifier
        cls_idx = CLASS_MAP.get(ml_category, 1)
        shap_list, shap_explainer_name, imputed_vals = ml_pipeline.compute_aligned_shap_contributions(
            hist_bundle, single_df, cls_idx
        )
        if hist_bundle.get("pipeline_version") == "g3" and len(shap_list) >= 8:
            effective_prev_perf = float(previous_performance) if previous_performance is not None else float(imputed_vals[6])
            bk_score_pct = max(0.0, round(100.0 - min(5, int(previous_backlogs or 0)) * 20.0, 1))
            qz_disp = float(quiz) if quiz is not None else 0.0
            qz_pct_v = round(min(100.0, max(0.0, (qz_disp / 10.0) * 100.0)), 1) if quiz is not None else 0.0
            pre_specs = [
                ("Attendance", attendance, 100.0, "%", shap_list[0], round(min(100.0, max(0.0, attendance)), 1)),
                ("Internal Test 1", internal_1, 28.0, "/ 28", shap_list[1], round(min(100.0, (internal_1 / 28.0) * 100.0), 1)),
                ("Internal Test 2", internal_2, 42.0, "/ 42", shap_list[2], round(min(100.0, (internal_2 / 42.0) * 100.0), 1)),
                ("Assignment Marks", assignment, 10.0, "/ 10", shap_list[3], round(min(100.0, (assignment / 10.0) * 100.0), 1)),
                ("Quiz Marks", qz_disp, 10.0, "/ 10" if quiz is not None else "(Omitted)", shap_list[4], qz_pct_v),
                ("Practical Marks", practical, 50.0, "/ 50", shap_list[5], round(min(100.0, (practical / 50.0) * 100.0), 1)),
                ("Previous Performance", effective_prev_perf, 100.0, "%", shap_list[6], round(min(100.0, max(0.0, effective_prev_perf)), 1)),
                ("Previous Backlogs", float(previous_backlogs or 0), 5.0, "backlogs", shap_list[7], bk_score_pct),
            ]
        else:
            effective_prev_perf = float(previous_performance) if previous_performance is not None else float(imputed_vals[4])
            bk_score_pct = max(0.0, round(100.0 - min(5, int(previous_backlogs or 0)) * 20.0, 1))
            pre_specs = [
                ("Attendance", attendance, 100.0, "%", shap_list[0], round(min(100.0, max(0.0, attendance)), 1)),
                ("Internals Total", internal_1 + internal_2, 70.0, "/ 70", shap_list[1], round(((internal_1 + internal_2) / 70.0) * 100.0, 1)),
                ("Assignment Marks", assignment, 10.0, "/ 10", shap_list[2], round((assignment / 10.0) * 100.0, 1)),
                ("Practical Marks", practical, 50.0, "/ 50", shap_list[3], round((practical / 50.0) * 100.0, 1)),
                ("Previous Performance", effective_prev_perf, 100.0, "%", shap_list[4], round(min(100.0, max(0.0, effective_prev_perf)), 1)),
                ("Previous Backlogs", float(previous_backlogs or 0), 5.0, "backlogs", shap_list[5], bk_score_pct),
            ]
        factors = []
        for fname, val, _max_v, unit, s_val, score_pct in pre_specs:
            status = "low" if score_pct < 60.0 else ("good" if score_pct >= 75.0 else "moderate")
            color = "#B91C1C" if status == "low" else ("#2DD4A0" if status == "good" else "#F5B731")
            factors.append({
                "name": fname,
                "label": f"{fname} ({status})",
                "value_display": f"{round(val, 1):g} {unit}",
                "score_pct": score_pct,
                "shap_value": round(s_val, 4),
                "color": color,
            })

        active_rec = ml_pipeline.get_active_model_record(college_id=college_id, db_url=db_url)
        return {
            "category": ml_category,
            "ml_category": ml_category,
            "confidence": confidence,
            "probabilities": probs_dict,
            "probabilities_calibrated": is_cal,
            "model_version": f"{hist_bundle['selected_model_name']} ({hist_bundle['model_version']})",
            "model_id": hist_bundle.get("model_id") or (active_rec["model_id"] if active_rec else None),
            "prediction_timestamp": now_ts,
            "overall_score": est_marks,
            "predicted_final_marks": est_marks,
            "main_reason": f"{hist_bundle['selected_model_name']} ({hist_bundle['model_version']}) | {policy_reason}",
            "recovery_plan": recovery_plan,
            "factors": factors,
            "shap_explainer_name": shap_explainer_name,
            "has_trained_model": True,
        }

    # Explicit Institutional Policy Baseline when no historical trained ML model is active
    eval_marks = float(exam_marks) if exam_marks is not None else compute_overall_score(internal_1, internal_2, assignment, practical, prev_perf_val)
    category, overall_score, main_reason, recovery_plan = classify_student_record(
        attendance, internal_1, internal_2, assignment, practical, eval_marks, college_id=college_id, db_url=db_url
    )
    bk_score_pct = max(0.0, round(100.0 - min(5, int(previous_backlogs or 0)) * 20.0, 1))
    specs = [
        ("Attendance", attendance, 100.0, "%", round(min(100.0, max(0.0, attendance)), 1)),
        ("Internals Total", internal_1 + internal_2, 70.0, "/ 70", round(((internal_1 + internal_2) / 70.0) * 100.0, 1)),
        ("Assignment Marks", assignment, 10.0, "/ 10", round((assignment / 10.0) * 100.0, 1)),
        ("Practical Marks", practical, 50.0, "/ 50", round((practical / 50.0) * 100.0, 1)),
        ("Previous Performance", prev_perf_val, 100.0, "%", round(min(100.0, max(0.0, prev_perf_val)), 1)),
        ("Previous Backlogs", float(previous_backlogs or 0), 5.0, "backlogs", bk_score_pct),
    ]
    factors = []
    for fname, val, _max_v, unit, score_pct in specs:
        status = "low" if score_pct < 60.0 else ("good" if score_pct >= 75.0 else "moderate")
        color = "#B91C1C" if status == "low" else ("#2DD4A0" if status == "good" else "#F5B731")
        factors.append({
            "name": fname,
            "label": f"{fname} ({status})",
            "value_display": f"{round(val, 1):g} {unit}",
            "score_pct": score_pct,
            "shap_value": 0.0,
            "color": color,
        })

    return {
        "category": category,
        "ml_category": "Policy Baseline",
        "confidence": 0.0,
        "probabilities": {},
        "probabilities_calibrated": False,
        "model_version": "Policy Baseline (Train Historical Model to Enable ML Probabilities)",
        "model_id": None,
        "prediction_timestamp": now_ts,
        "overall_score": overall_score,
        "predicted_final_marks": round(eval_marks, 1),
        "main_reason": main_reason,
        "recovery_plan": recovery_plan,
        "factors": factors,
        "has_trained_model": False,
    }
