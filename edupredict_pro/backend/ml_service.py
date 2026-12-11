import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATASET_PATH = os.path.join(BASE_DIR, "StudentDataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CLASSIFIER_FEATURES = [
    "Attendance (%)",
    "Internal Test 1 (out of 28)",
    "Internal Test 2 (out of 42)",
    "Assignment Score (out of 10)",
    "Practical Marks (out of 50)",
    "Previous Exam Marks (out of 100)",
]

PRE_EXAM_FEATURES = [
    "Attendance (%)",
    "Internal Test 1 (out of 28)",
    "Internal Test 2 (out of 42)",
    "Assignment Score (out of 10)",
    "Previous Exam Marks (out of 100)",
]

INV_CLASS_MAP = {0: "At Risk", 1: "Average", 2: "Good"}


def determine_category_and_reason(attendance, internal_1, internal_2, assignment, practical, prev_exam=None):
    """
    Compute exact institutional score and classification category:
    - Avg MST (out of 20) = (internal_1 + internal_2) / 70 * 20
    - Overall Score (%) = (Avg MST + assignment + practical) / 80 * 100
    - At Risk: attendance < 60 OR overall < 50
    - Good: attendance >= 75 AND overall >= 75
    - Average: everything else
    """
    avg_mst_20 = ((internal_1 + internal_2) / 70.0) * 20.0
    overall_score = round(((avg_mst_20 + assignment + practical) / 80.0) * 100.0, 1)
    mst_pct = ((internal_1 + internal_2) / 70.0) * 100.0
    prac_pct = (practical / 50.0) * 100.0

    if attendance < 60 or overall_score < 50:
        category = "At Risk"
        if attendance < 60 and overall_score < 50:
            reason = "Low attendance and low overall score"
        elif attendance < 60:
            reason = "Low attendance (below 60%)"
        elif mst_pct < 50:
            reason = "Low internal test marks"
        elif prac_pct < 50:
            reason = "Low practical / viva marks"
        else:
            reason = "Low overall score (below 50%)"
        next_step = (
            "Alert the mentor, plan counselling and extra remedial classes. "
            "Estimates only; the teacher makes the final decision."
        )
    elif attendance >= 75 and overall_score >= 75:
        category = "Good"
        if attendance >= 85 and overall_score >= 80:
            reason = "High attendance and strong overall marks"
        elif mst_pct >= 75:
            reason = "Strong internal test scores"
        else:
            reason = "Consistent attendance and practical work"
        next_step = (
            "Student is performing well. Maintain engagement and recommend advanced coursework or mentoring. "
            "Estimates only; the teacher makes the final decision."
        )
    else:
        category = "Average"
        if attendance < 75:
            reason = "Attendance below 75% target"
        elif mst_pct < 60:
            reason = "Moderate internal test scores"
        else:
            reason = "Satisfactory baseline progress"
        next_step = (
            "Encourage regular attendance above 75% and targeted revision for internal tests. "
            "Estimates only; the teacher makes the final decision."
        )

    return category, overall_score, round(mst_pct, 1), reason, next_step


class MLService:
    """Encapsulates Random Forest classification, marks estimation, and SHAP attribution."""

    def __init__(self):
        self.rf_classifier = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))
        self.eval_metadata = joblib.load(os.path.join(MODELS_DIR, "evaluation_metadata.joblib"))
        self.explainer = shap.TreeExplainer(self.rf_classifier)
        self.regressor, self.regression_metrics = self._train_marks_regressor()

    def _train_marks_regressor(self):
        df = pd.read_csv(DATASET_PATH)
        X = df[PRE_EXAM_FEATURES]
        y = df["Final Exam Marks (out of 100)"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        reg = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)
        metrics = {
            "r2": round(float(r2_score(y_test, preds)), 3),
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "test_samples": int(len(y_test)),
            "train_samples": int(len(y_train)),
        }
        return reg, metrics

    def get_model_benchmarks(self):
        metrics = self.eval_metadata.get("metrics", {})
        rf_imp = self.eval_metadata.get("feature_importances", {}).get("Random Forest", [])
        feat_names = self.eval_metadata.get("features", CLASSIFIER_FEATURES)

        importances = []
        for name, val in zip(feat_names, rf_imp):
            importances.append({"feature": name, "importance": round(float(val) * 100, 1)})
        importances.sort(key=lambda x: x["importance"], reverse=True)

        return {
            "classifier_metrics": metrics,
            "regression_metrics": self.regression_metrics,
            "feature_importances": importances,
            "test_size": int(self.eval_metadata.get("test_shape", (0, 0))[0]),
            "train_size": int(self.eval_metadata.get("train_shape", (0, 0))[0]),
        }

    def predict(self, attendance, internal_1, internal_2, assignment, practical, prev_exam_marks):
        pre_df = pd.DataFrame([{
            "Attendance (%)": attendance,
            "Internal Test 1 (out of 28)": internal_1,
            "Internal Test 2 (out of 42)": internal_2,
            "Assignment Score (out of 10)": assignment,
            "Previous Exam Marks (out of 100)": prev_exam_marks,
        }])
        estimated_final = round(float(self.regressor.predict(pre_df)[0]), 1)
        estimated_final = max(0.0, min(100.0, estimated_final))

        category, overall_score, mst_pct, main_reason, next_step = determine_category_and_reason(
            attendance, internal_1, internal_2, assignment, practical, prev_exam_marks
        )

        clf_df = pd.DataFrame([{
            "Attendance (%)": attendance,
            "Internal Test 1 (out of 28)": internal_1,
            "Internal Test 2 (out of 42)": internal_2,
            "Assignment Score (out of 10)": assignment,
            "Practical Marks (out of 50)": practical,
            "Previous Exam Marks (out of 100)": prev_exam_marks,
        }])

        ml_idx = int(self.rf_classifier.predict(clf_df)[0])
        ml_category = INV_CLASS_MAP.get(ml_idx, "Average")
        probs = self.rf_classifier.predict_proba(clf_df)[0]
        confidence = round(float(np.max(probs)) * 100.0, 1)

        shap_vals = self.explainer.shap_values(clf_df)
        if isinstance(shap_vals, np.ndarray) and len(shap_vals.shape) == 3:
            class_shap = shap_vals[0, :, ml_idx]
        elif isinstance(shap_vals, list):
            class_shap = shap_vals[ml_idx][0]
        else:
            class_shap = shap_vals[0]

        specs = [
            ("Attendance", attendance, 100.0, "%", float(class_shap[0])),
            ("Internal Test 1", internal_1, 28.0, "/ 28", float(class_shap[1])),
            ("Internal Test 2", internal_2, 42.0, "/ 42", float(class_shap[2])),
            ("Assignment Score", assignment, 10.0, "/ 10", float(class_shap[3])),
            ("Practical Marks", practical, 50.0, "/ 50", float(class_shap[4])),
            ("Previous Exam Marks", prev_exam_marks, 100.0, "/ 100", float(class_shap[5])),
        ]

        factors = []
        max_abs_shap = max([abs(s[4]) for s in specs] + [0.001])
        for fname, val, max_v, unit, s_val in specs:
            score_pct = round(min(100.0, max(0.0, (val / max_v) * 100.0)), 1)
            impact_pct = round(min(100.0, max(8.0, (abs(s_val) / max_abs_shap) * 100.0)), 1)
            if score_pct < 60.0:
                status = "low"
            elif score_pct >= 75.0:
                status = "good"
            else:
                status = "moderate"
            factors.append({
                "name": fname,
                "label": f"{fname} ({status})",
                "value_display": f"{round(val, 1):g} {unit}",
                "score_pct": score_pct,
                "shap_value": round(s_val, 4),
                "impact_pct": impact_pct,
                "status": status,
            })

        return {
            "category": category,
            "ml_category": ml_category,
            "confidence": confidence,
            "probabilities": {
                "At Risk": round(float(probs[0]) * 100.0, 1),
                "Average": round(float(probs[1]) * 100.0, 1),
                "Good": round(float(probs[2]) * 100.0, 1),
            },
            "overall_score": overall_score,
            "mst_pct": mst_pct,
            "predicted_final_marks": estimated_final,
            "main_reason": main_reason,
            "suggested_next_step": next_step,
            "factors": factors,
        }
