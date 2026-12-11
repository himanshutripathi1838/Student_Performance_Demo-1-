"""
Phase G3 Authoritative Machine Learning Training, Tuning, Evaluation & Persistence Engine.

Reuses Phase G2 dataset validation (`backend.ml_validation`), preprocessing pipelines
(`backend.ml_preprocessing`), and scientific splitting (`backend.ml_splitter`).
Never touches the independent test partition during tuning/selection and never
automatically activates trained candidate models for production predictions.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
import re
import sys
import time
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sqlalchemy import select

from config import MODELS_DIR
from backend import ml_evaluation, ml_pipeline, ml_preprocessing, ml_splitter, ml_validation
from backend.db import get_session
from backend.models import (
    Department,
    MLAlgorithmEvaluation,
    MLModelRegistry,
    MLTrainingDataset,
    MLTrainingRecord,
    TrainingHistory,
    User,
    utcnow_str,
)
from backend.repositories import get_college_thresholds
from backend.security import (
    AuthContext,
    enforce_college_scope,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
)


MIN_CALIBRATION_TOTAL_SAMPLES = 15
MIN_CALIBRATION_PER_CLASS = 5


ADVANCED_PARAM_SPACES: dict[str, dict[str, list[Any]]] = {
    "Logistic Regression": {"C": [0.1, 0.5, 1.0, 2.5, 5.0]},
    "Decision Tree": {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [2, 4, 6]},
    "Random Forest": {"n_estimators": [100, 150, 200], "max_depth": [5, 8, 12], "min_samples_leaf": [1, 2, 4]},
    "Gradient Boosting": {"n_estimators": [80, 120, 160], "learning_rate": [0.03, 0.06, 0.1], "max_depth": [2, 3, 4]},
    "XGBoost": {"n_estimators": [80, 120, 160], "max_depth": [3, 4, 5], "learning_rate": [0.04, 0.08, 0.12]},
    "SVM (RBF)": {"C": [0.5, 1.0, 2.0, 4.0], "gamma": ["scale", "auto"]},
    "KNN": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    "Gaussian Naive Bayes": {"var_smoothing": [1e-9, 1e-8, 1e-6, 1e-4]},
    "LightGBM": {"n_estimators": [80, 120, 160], "learning_rate": [0.04, 0.08], "num_leaves": [7, 15, 25]},
    "CatBoost": {"iterations": [100, 150], "depth": [4, 5, 6], "learning_rate": [0.05, 0.1]},
}


class G3AlgorithmPipelineEstimator(BaseEstimator, ClassifierMixin):
    """
    Picklable fold-safe classifier wrapper reusing Phase G2 preprocessing pipelines.
    - Handles optional fold-only oversampling strictly inside `.fit()`
    - Handles native categorical inputs for CatBoost & LightGBM cleanly when enabled
    - Guarantees contiguous target encoding across arbitrary class subsets
    """

    def __init__(
        self,
        algorithm_name: str,
        categorical_cols: Optional[list[str]] = None,
        imbalance_strategy: str = "class_weight",
        use_native_categorical: bool = False,
        random_state: int = 42,
        **algo_params: Any,
    ):
        self.algorithm_name = algorithm_name
        self.categorical_cols = categorical_cols
        self.imbalance_strategy = imbalance_strategy
        self.use_native_categorical = use_native_categorical
        self.random_state = random_state
        for k, v in algo_params.items():
            setattr(self, k, v)
        self._algo_param_keys = sorted(algo_params.keys())

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = {
            "algorithm_name": self.algorithm_name,
            "categorical_cols": self.categorical_cols,
            "imbalance_strategy": self.imbalance_strategy,
            "use_native_categorical": self.use_native_categorical,
            "random_state": self.random_state,
        }
        for k in getattr(self, "_algo_param_keys", []):
            params[k] = getattr(self, k)
        return params

    def set_params(self, **params: Any):
        known_base = {"algorithm_name", "categorical_cols", "imbalance_strategy", "use_native_categorical", "random_state"}
        extra_keys = set(getattr(self, "_algo_param_keys", []))
        for k, v in params.items():
            setattr(self, k, v)
            if k not in known_base:
                extra_keys.add(k)
        self._algo_param_keys = sorted(extra_keys)
        return self

    def _extract_algo_overrides(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in getattr(self, "_algo_param_keys", [])}

    def fit(self, X: pd.DataFrame, y):
        y_raw = np.asarray(y, dtype=int)
        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw)
        self.label_encoder_ = le
        self.classes_ = le.classes_
        n_classes = max(2, len(self.classes_))

        X_fit = X.reset_index(drop=True)
        if self.imbalance_strategy == "random_oversample":
            X_fit, y_enc = ml_preprocessing.apply_fold_resampling(
                X_fit, y_enc, strategy="random_oversample", random_state=self.random_state
            )

        use_cw = self.imbalance_strategy == "class_weight"
        overrides = self._extract_algo_overrides()
        cat_cols = [c for c in (self.categorical_cols or []) if c in X_fit.columns]

        if self.use_native_categorical and cat_cols and self.algorithm_name in ml_preprocessing.ALGORITHMS_NATIVE_CATEGORICAL:
            X_nat, used_cats, medians = ml_preprocessing.prepare_native_categorical_frame(
                X_fit, categorical_cols=cat_cols
            )
            self._native_mode_ = True
            self._native_cats_ = used_cats
            self._native_medians_ = medians
            est = ml_preprocessing.build_classifier_estimator(
                self.algorithm_name,
                n_train_samples=len(X_nat),
                n_classes=n_classes,
                use_class_weight=use_cw,
                random_state=self.random_state,
            )
            if overrides:
                est.set_params(**{k: v for k, v in overrides.items() if k in est.get_params()})
            if self.algorithm_name == "CatBoost":
                for c in used_cats:
                    X_nat[c] = X_nat[c].astype(str)
                est.fit(X_nat, y_enc, cat_features=used_cats)
            else:
                est.fit(X_nat, y_enc)
            self.estimator_ = est
            return self

        self._native_mode_ = False
        pipe = ml_preprocessing.build_classification_pipeline(
            self.algorithm_name,
            n_train_samples=len(X_fit),
            n_classes=n_classes,
            categorical_cols=cat_cols,
            use_class_weight=use_cw,
            random_state=self.random_state,
        )
        if overrides:
            clf_params = pipe.named_steps["clf"].get_params()
            pipe.named_steps["clf"].set_params(**{k: v for k, v in overrides.items() if k in clf_params})
        if self.algorithm_name == "KNN":
            cur_k = int(pipe.named_steps["clf"].get_params().get("n_neighbors", 5))
            if cur_k > max(1, len(X_fit)):
                pipe.named_steps["clf"].set_params(n_neighbors=max(1, min(3, len(X_fit))))
        pipe.fit(X_fit, y_enc)
        self.estimator_ = pipe
        return self

    def _prepare_inference_X(self, X: pd.DataFrame):
        if getattr(self, "_native_mode_", False):
            X_nat, used_cats, _ = ml_preprocessing.prepare_native_categorical_frame(
                X, numeric_medians=self._native_medians_, categorical_cols=self._native_cats_
            )
            if self.algorithm_name == "CatBoost":
                for c in used_cats:
                    X_nat[c] = X_nat[c].astype(str)
            return X_nat
        return X

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_in = self._prepare_inference_X(X)
        raw = self.estimator_.predict(X_in)
        raw_int = np.asarray(raw).reshape(-1).astype(int)
        return self.label_encoder_.inverse_transform(raw_int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_in = self._prepare_inference_X(X)
        if hasattr(self.estimator_, "predict_proba"):
            return np.asarray(self.estimator_.predict_proba(X_in), dtype=float)
        preds = np.asarray(self.estimator_.predict(X_in)).reshape(-1).astype(int)
        out = np.zeros((len(preds), len(self.classes_)), dtype=float)
        for idx, p in enumerate(preds):
            out[idx, min(max(p, 0), len(self.classes_) - 1)] = 1.0
        return out


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    present_proba_classes: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute genuine multiclass evaluation metrics without fabricating unsupported metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    present_labels = sorted(set(y_t.tolist()) | set(y_p.tolist()))
    if not present_labels:
        present_labels = [0, 1, 2]

    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    macro_prec = float(precision_score(y_t, y_p, labels=present_labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_t, y_p, labels=present_labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_t, y_p, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, labels=present_labels, average="weighted", zero_division=0))

    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2]).tolist()
    per_prec = precision_score(y_t, y_p, labels=[0, 1, 2], average=None, zero_division=0)
    per_rec = recall_score(y_t, y_p, labels=[0, 1, 2], average=None, zero_division=0)
    per_f1 = f1_score(y_t, y_p, labels=[0, 1, 2], average=None, zero_division=0)
    per_class = {
        lbl: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f_v), 4),
            "support": int((y_t == idx).sum()),
        }
        for idx, (lbl, p, r, f_v) in enumerate(zip(ml_validation.CLASS_LABELS, per_prec, per_rec, per_f1))
    }

    report_txt = classification_report(
        y_t,
        y_p,
        labels=[0, 1, 2],
        target_names=ml_validation.CLASS_LABELS,
        zero_division=0,
    )

    roc_auc_val: Optional[float] = None
    pr_auc_ar: Optional[float] = None
    roc_note = ""
    brier_val: Optional[float] = None
    ll_val: Optional[float] = None

    if y_proba is not None and y_proba.ndim == 2 and len(y_proba) == len(y_t):
        cls_arr = np.asarray(present_proba_classes if present_proba_classes is not None else [0, 1, 2], dtype=int)
        # Align probability matrix cleanly to the classes present in y_t
        unique_t = np.sort(np.unique(y_t))
        if len(unique_t) >= 2 and set(unique_t.tolist()).issubset(set(cls_arr.tolist())):
            col_indices = [int(np.where(cls_arr == c)[0][0]) for c in unique_t]
            aligned_probs = y_proba[:, col_indices]
            row_sums = aligned_probs.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            aligned_probs = aligned_probs / row_sums
            try:
                if len(unique_t) == 2:
                    roc_auc_val = round(float(roc_auc_score(y_t == unique_t[1], aligned_probs[:, 1])), 4)
                else:
                    roc_auc_val = round(
                        float(roc_auc_score(y_t, aligned_probs, labels=unique_t, multi_class="ovr", average="macro")),
                        4,
                    )
            except Exception as exc:
                roc_note = f"N/A ({exc})"
            try:
                if 0 in unique_t and int((y_t == 0).sum()) > 0 and int((y_t != 0).sum()) > 0:
                    ar_pos = list(unique_t).index(0)
                    pr_auc_ar = round(float(average_precision_score((y_t == 0).astype(int), aligned_probs[:, ar_pos])), 4)
            except Exception:
                pr_auc_ar = None
            try:
                ll_val = round(float(log_loss(y_t, aligned_probs, labels=unique_t)), 4)
            except Exception:
                ll_val = None
            try:
                brier_scores = [
                    float(brier_score_loss((y_t == c).astype(int), aligned_probs[:, idx]))
                    for idx, c in enumerate(unique_t)
                ]
                brier_val = round(float(np.mean(brier_scores)), 4)
            except Exception:
                brier_val = None
        else:
            roc_note = "N/A (evaluation slice missing >= 2 probability-aligned classes)"
    else:
        roc_note = "N/A (predict_proba unavailable)"

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "at_risk_precision": round(float(per_prec[0]), 4),
        "at_risk_recall": round(float(per_rec[0]), 4),
        "at_risk_f1": round(float(per_f1[0]), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_txt,
        "roc_auc_ovr": roc_auc_val,
        "pr_auc_at_risk": pr_auc_ar,
        "roc_auc_note": roc_note,
        "brier_score": brier_val,
        "log_loss": ll_val,
    }


def _build_cv_splitter(y_arr: np.ndarray, strategy_family: str, groups: Optional[pd.Series], random_state: int):
    vc = pd.Series(y_arr).value_counts()
    min_cls = int(vc.min()) if not vc.empty else 0
    if min_cls < 2 or len(y_arr) < 6:
        return None, 0

    if strategy_family == "student_grouped" and groups is not None and groups.nunique() >= 4:
        n_splits = min(5, int(groups.nunique()), min_cls)
        if n_splits >= 2:
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state), n_splits

    n_splits = min(5, min_cls)
    if n_splits < 2:
        return None, 0
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state), n_splits


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")


def _build_justified_context_cols(X_train_full: pd.DataFrame, use_categorical_context: Optional[bool]) -> list[str]:
    if use_categorical_context is False:
        return []
    justified: list[str] = []
    for c in ml_preprocessing.CONTEXT_CATEGORICAL_FEATURES:
        if c in X_train_full.columns:
            non_empty = {
                str(v).strip()
                for v in X_train_full[c].dropna().tolist()
                if str(v).strip() and str(v).strip().lower() != "unknown"
            }
            if len(non_empty) >= 2:
                justified.append(c)
    return justified


def run_training_pipeline(
    auth_ctx: AuthContext,
    dataset_id: int | None = None,
    selected_algorithms: list[str] | None = None,
    training_mode: str = "quick",
    validation_strategy: str = "auto",
    imbalance_strategy: str = "class_weight",
    use_categorical_context: bool | None = None,
    tuning_max_iter: int = 6,
    random_state: int = 42,
    models_dir: str | None = None,
    db_url: str | None = None,
    progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[Optional[dict[str, Any]], str]:
    """
    Execute complete Phase G3 Faculty-controlled ML training, CV/tuning, validation selection,
    untouched independent test evaluation, and non-activated candidate artifact persistence.
    """
    mode = str(training_mode or "quick").strip().lower()
    if mode not in ("quick", "advanced"):
        raise ValueError("Training mode must be 'quick' or 'advanced'.")

    imb_strat = str(imbalance_strategy or "class_weight").strip().lower()
    if imb_strat not in ("class_weight", "random_oversample", "none"):
        raise ValueError("Imbalance strategy must be 'class_weight', 'random_oversample', or 'none'.")

    algos_to_run = list(selected_algorithms) if selected_algorithms else list(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS)
    if not algos_to_run:
        raise ValueError("Select at least one classification algorithm.")
    invalid_algos = [a for a in algos_to_run if a not in ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS]
    if invalid_algos:
        raise ValueError(f"Unsupported classification algorithm(s): {invalid_algos}")

    m_dir = models_dir or MODELS_DIR
    candidates_dir = os.path.join(m_dir, "candidates")
    os.makedirs(candidates_dir, exist_ok=True)

    # 1. Verify Faculty permission and academic dataset authorization
    ds_meta: dict[str, Any] = {}
    scale_config = dict(ml_validation.DEFAULT_MARK_SCALES)
    source_type = "historical_upload"
    ds_version = 1
    dept_id = None
    sess_id = None
    subj_id = None
    scope_type = "college"

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        scope_cid = int(actor.college_id)

        if dataset_id is not None:
            ds_obj = session.get(MLTrainingDataset, int(dataset_id))
            if ds_obj is None:
                raise ValueError("Selected historical dataset was not found.")
            enforce_college_scope(actor, ds_obj.college_id)
            if ds_obj.uploaded_by_user_id != actor.user_id:
                raise PermissionError("Access denied: you can train models only on your authorized datasets.")
            if not ds_obj.is_active:
                raise ValueError("Selected dataset is archived. Restore it before training.")
            ds_meta = {
                "dataset_id": int(ds_obj.dataset_id),
                "dataset_name": ds_obj.dataset_name,
                "dataset_version": int(ds_obj.dataset_version),
                "source_type": str(ds_obj.source_type or "historical_upload"),
                "department_name": ds_obj.department_name or "",
                "academic_session": ds_obj.academic_session or "",
                "subject_name": ds_obj.subject_name or "",
            }
            scale_config = json.loads(ds_obj.scale_config_json or "{}") or dict(ml_validation.DEFAULT_MARK_SCALES)
            source_type = ds_meta["source_type"]
            ds_version = ds_meta["dataset_version"]
            dept_id = ds_obj.department_id
            sess_id = ds_obj.session_id
            subj_id = ds_obj.subject_id
            scope_type = "subject" if subj_id else ("department" if dept_id else "college")
            df = ml_pipeline.get_historical_training_dataframe(
                college_id=scope_cid, dataset_id=int(dataset_id), db_url=db_url
            )
        else:
            # Aggregate active datasets owned by this faculty + legacy actual results if present
            df = ml_pipeline.get_historical_training_dataframe(college_id=scope_cid, db_url=db_url)
            if not df.empty and "source_type" in df.columns:
                src_vals = {str(v) for v in df["source_type"].dropna().unique()}
                source_type = "synthetic_demo" if src_vals == {"synthetic_demo"} else "historical_upload"

    thresholds = get_college_thresholds(college_id=scope_cid, db_url=db_url)
    target_definition = ml_pipeline.get_labelling_policy_statement(thresholds)

    # 2. Readiness & Scientific Splitting Checks
    readiness = ml_splitter.assess_training_readiness(df, source_type=source_type, scale_config=scale_config)
    if readiness["readiness_level"] == "blocked":
        return None, (
            "Dataset is insufficient for training ML models: "
            + " ".join(readiness["limitations"])
        )

    split_info = ml_splitter.split_historical_dataset(
        df, requested_strategy=validation_strategy, random_state=random_state
    )
    train_df = df.loc[split_info["train_idx"]].reset_index(drop=True)
    val_df = df.loc[split_info["val_idx"]].reset_index(drop=True) if split_info["has_separate_val"] else pd.DataFrame()
    test_df = df.loc[split_info["test_idx"]].reset_index(drop=True)

    # 3. Feature Preparation (Strictly pre-exam schema; metadata context ONLY when justified)
    X_train_raw = ml_preprocessing.prepare_model_input_frame(train_df, scale_config=scale_config, include_context=True)
    y_train = ml_preprocessing.encode_target_labels(train_df["performance_label"])
    groups_train = train_df["student_identifier_hash"] if "student_identifier_hash" in train_df.columns else None

    cat_cols = _build_justified_context_cols(X_train_raw, use_categorical_context)
    feature_cols_used = list(ml_preprocessing.CORE_NUMERIC_FEATURES) + cat_cols
    X_train = X_train_raw[feature_cols_used].copy()

    if split_info["has_separate_val"]:
        X_val_raw = ml_preprocessing.prepare_model_input_frame(val_df, scale_config=scale_config, include_context=True)
        X_val = X_val_raw[feature_cols_used].copy()
        y_val = ml_preprocessing.encode_target_labels(val_df["performance_label"])
    else:
        X_val = pd.DataFrame()
        y_val = np.asarray([], dtype=int)

    X_test_raw = ml_preprocessing.prepare_model_input_frame(test_df, scale_config=scale_config, include_context=True)
    X_test = X_test_raw[feature_cols_used].copy()
    y_test = ml_preprocessing.encode_target_labels(test_df["performance_label"])

    cv_splitter, cv_folds = _build_cv_splitter(
        y_train, split_info["strategy_family"], groups_train, random_state=random_state
    )

    # Naive Baseline Reference evaluated strictly on Validation (or CV)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    if split_info["has_separate_val"]:
        base_preds = dummy.predict(X_val)
        baseline_macro_f1 = round(float(f1_score(y_val, base_preds, average="macro", zero_division=0)), 4)
    else:
        base_preds = dummy.predict(X_train)
        baseline_macro_f1 = round(float(f1_score(y_train, base_preds, average="macro", zero_division=0)), 4)

    # 4. Initialize Progress State & Train Selected Algorithms
    run_start_ts = time.perf_counter()
    algo_records: dict[str, dict[str, Any]] = {
        algo: {"algorithm": algo, "status": "Pending", "duration_sec": 0.0, "macro_f1": None, "at_risk_recall": None, "notes": ""}
        for algo in algos_to_run
    }
    fitted_candidates: dict[str, G3AlgorithmPipelineEstimator] = {}
    val_eval_arrays: dict[str, dict[str, Any]] = {}

    def _emit_progress(current_algo: str = "", message: str = ""):
        if progress_callback is None:
            return
        completed_c = sum(1 for v in algo_records.values() if v["status"] == "Completed")
        failed_c = sum(1 for v in algo_records.values() if v["status"] == "Failed")
        skipped_c = sum(1 for v in algo_records.values() if v["status"] == "Skipped")
        progress_callback({
            "total": len(algos_to_run),
            "completed": completed_c,
            "failed": failed_c,
            "skipped": skipped_c,
            "current_algorithm": current_algo,
            "message": message,
            "elapsed_sec": round(time.perf_counter() - run_start_ts, 2),
            "statuses": [dict(algo_records[a]) for a in algos_to_run],
        })

    _emit_progress(message="Initialized scientific partitions cleanly.")

    for algo in algos_to_run:
        algo_start = time.perf_counter()
        algo_records[algo]["status"] = "Training"
        _emit_progress(current_algo=algo, message=f"Training {algo} ({mode} mode)...")

        # Check algorithm-specific sample prerequisite (e.g., KNN min fold size)
        if algo == "KNN" and cv_folds >= 2:
            min_fold_train = int(len(X_train) * (cv_folds - 1) / cv_folds)
            if min_fold_train < 3:
                dur = round(time.perf_counter() - algo_start, 3)
                algo_records[algo].update({
                    "status": "Skipped",
                    "duration_sec": dur,
                    "notes": f"Skipped KNN: smallest CV fold has {min_fold_train} training rows (< 3).",
                })
                _emit_progress(current_algo=algo, message=algo_records[algo]["notes"])
                continue

        try:
            use_native = bool(cat_cols and algo in ml_preprocessing.ALGORITHMS_NATIVE_CATEGORICAL)
            base_est = G3AlgorithmPipelineEstimator(
                algorithm_name=algo,
                categorical_cols=cat_cols,
                imbalance_strategy=imb_strat,
                use_native_categorical=use_native,
                random_state=random_state,
            )

            best_params: dict[str, Any] = {}
            cv_macro_scores: list[float] = []
            cv_at_risk_scores: list[float] = []
            oof_pred_map: dict[int, int] = {}
            oof_prob_map: dict[int, np.ndarray] = {}

            if mode == "advanced" and cv_splitter is not None and algo in ADVANCED_PARAM_SPACES:
                param_grid = ADVANCED_PARAM_SPACES[algo]
                # Guard n_neighbors grid values against small fold size
                if algo == "KNN":
                    min_fold_n = max(1, int(len(X_train) * (cv_folds - 1) / cv_folds) - 1)
                    valid_neighbors = [k for k in param_grid["n_neighbors"] if k <= min_fold_n] or [min(3, min_fold_n)]
                    param_grid = {"n_neighbors": valid_neighbors, "weights": param_grid["weights"]}
                total_combos = 1
                for vals in param_grid.values():
                    total_combos *= len(vals)
                split_arg = (
                    list(cv_splitter.split(X_train, y_train, groups_train))
                    if split_info["strategy_family"] == "student_grouped"
                    else cv_splitter
                )
                search = RandomizedSearchCV(
                    estimator=clone(base_est),
                    param_distributions=param_grid,
                    n_iter=min(int(tuning_max_iter), total_combos),
                    cv=split_arg,
                    scoring="f1_macro",
                    n_jobs=1,
                    random_state=random_state,
                    error_score="raise",
                )
                search.fit(X_train, y_train)
                best_params = dict(search.best_params_)
                best_est = clone(base_est).set_params(**best_params)
            else:
                best_est = clone(base_est)

            # Compute genuine inner CV metrics & OOF predictions strictly inside X_train
            if cv_splitter is not None:
                iter_splits = (
                    cv_splitter.split(X_train, y_train, groups_train)
                    if split_info["strategy_family"] == "student_grouped"
                    else cv_splitter.split(X_train, y_train)
                )
                for tr_f, va_f in iter_splits:
                    fold_est = clone(best_est)
                    fold_est.fit(X_train.iloc[tr_f], y_train[tr_f])
                    f_pred = fold_est.predict(X_train.iloc[va_f])
                    f_prob = fold_est.predict_proba(X_train.iloc[va_f])
                    f_macro = float(f1_score(y_train[va_f], f_pred, average="macro", zero_division=0))
                    f_rec_arr = recall_score(y_train[va_f], f_pred, labels=[0, 1, 2], average=None, zero_division=0)
                    f_f1_arr = f1_score(y_train[va_f], f_pred, labels=[0, 1, 2], average=None, zero_division=0)
                    cv_macro_scores.append(f_macro)
                    cv_at_risk_scores.append(float(f_f1_arr[0]))
                    for local_i, row_pos in enumerate(va_f):
                        oof_pred_map[int(row_pos)] = int(f_pred[local_i])
                        # Align fold probabilities onto [0, 1, 2]
                        aligned_row = np.zeros(3, dtype=float)
                        for col_j, cls_val in enumerate(fold_est.classes_):
                            if 0 <= int(cls_val) < 3:
                                aligned_row[int(cls_val)] = float(f_prob[local_i, col_j])
                        oof_prob_map[int(row_pos)] = aligned_row

            # Fit final candidate on full X_train
            final_est = clone(best_est)
            final_est.fit(X_train, y_train)
            fitted_candidates[algo] = final_est

            train_preds = final_est.predict(X_train)
            train_macro_f1 = round(float(f1_score(y_train, train_preds, average="macro", zero_division=0)), 4)

            # Evaluate strictly on Validation Holdout (if 3-way) or OOF Train CV (if 2-way small sample)
            t_inf0 = time.perf_counter()
            if split_info["has_separate_val"] and not X_val.empty:
                val_preds = final_est.predict(X_val)
                val_probs = final_est.predict_proba(X_val)
                inf_ms_100 = round(((time.perf_counter() - t_inf0) / max(len(X_val), 1)) * 100.0 * 1000.0, 3)
                eval_m = compute_classification_metrics(
                    y_val, val_preds, y_proba=val_probs, present_proba_classes=final_est.classes_
                )
                val_eval_arrays[algo] = {
                    "preds": val_preds,
                    "probs": val_probs,
                    "cls": np.asarray(final_est.classes_),
                }
                split_role = "validation"
            else:
                oof_indices = sorted(oof_pred_map.keys())
                oof_y_true = y_train[oof_indices] if oof_indices else y_train
                oof_y_pred = np.asarray([oof_pred_map[i] for i in oof_indices], dtype=int) if oof_indices else train_preds
                oof_y_prob = np.vstack([oof_prob_map[i] for i in oof_indices]) if oof_indices else final_est.predict_proba(X_train)
                inf_ms_100 = round(((time.perf_counter() - t_inf0) / max(len(X_train), 1)) * 100.0 * 1000.0, 3)
                eval_m = compute_classification_metrics(
                    oof_y_true, oof_y_pred, y_proba=oof_y_prob, present_proba_classes=np.asarray([0, 1, 2])
                )
                val_eval_arrays[algo] = {
                    "preds": oof_y_pred,
                    "probs": oof_y_prob,
                    "cls": np.asarray([0, 1, 2]),
                }
                split_role = "cv_validation"

            dur = round(time.perf_counter() - algo_start, 3)
            cv_mean = round(float(np.mean(cv_macro_scores)), 4) if cv_macro_scores else None
            cv_ar_mean = round(float(np.mean(cv_at_risk_scores)), 4) if cv_at_risk_scores else None
            cv_std = round(float(np.std(cv_macro_scores)), 4) if cv_macro_scores else None
            overfit_gap = round(float(train_macro_f1 - eval_m["macro_f1"]), 4)

            algo_records[algo].update({
                "status": "Completed",
                "split_role": split_role,
                "duration_sec": dur,
                "inference_ms_per_100": inf_ms_100,
                "train_macro_f1": train_macro_f1,
                "overfit_gap": overfit_gap,
                "cv_folds": int(cv_folds),
                "cv_macro_f1": cv_mean,
                "cv_at_risk_f1": cv_ar_mean,
                "cv_std": cv_std,
                "cv_fold_scores": [round(float(s), 4) for s in cv_macro_scores],
                "hyperparameters": best_params,
                **eval_m,
            })
        except Exception as exc:
            dur = round(time.perf_counter() - algo_start, 3)
            algo_records[algo].update({
                "status": "Failed",
                "duration_sec": dur,
                "error_message": str(exc),
                "notes": f"Training failed: {exc}",
            })
        _emit_progress(current_algo=algo, message=f"{algo}: {algo_records[algo]['status']}")

    completed_algos = [a for a in algos_to_run if algo_records[a]["status"] == "Completed"]
    if not completed_algos:
        return None, "All selected algorithms failed or were skipped during training."

    # 5. Transparent Validation-Based Candidate Ranking (NEVER uses Independent Test)
    def _candidate_rank_tuple(algo_name: str) -> tuple:
        rec = algo_records[algo_name]
        val_mf1 = float(rec.get("macro_f1") or 0.0)
        ar_rec = float(rec.get("at_risk_recall") or 0.0)
        ar_prec = float(rec.get("at_risk_precision") or 0.0)
        bal_acc = float(rec.get("balanced_accuracy") or 0.0)
        stab = -float(rec.get("cv_std") or 0.0)
        gap_pen = -max(0.0, float(rec.get("overfit_gap") or 0.0) - 0.15)
        return (
            round(val_mf1, 5),
            round(ar_rec, 5),
            round(bal_acc, 5),
            round(ar_prec, 5),
            round(stab, 5),
            round(gap_pen, 5),
        )

    best_algo = max(completed_algos, key=_candidate_rank_tuple)
    best_val_rec = algo_records[best_algo]

    # 6. Pre-Test Model Acceptance Checks + Final Refit on Train (+Val if present) -> Independent Test Evaluation ONCE
    is_synthetic = source_type == "synthetic_demo"
    is_sufficient = readiness["readiness_level"] == "ready"
    beats_baseline = float(best_val_rec["macro_f1"]) > float(baseline_macro_f1)
    meets_mf1 = float(best_val_rec["macro_f1"]) >= 0.55
    has_ar_in_val = (
        int((y_val == 0).sum()) > 0
        if split_info["has_separate_val"]
        else int((y_train == 0).sum()) > 0
    )
    meets_at_risk = (float(best_val_rec["at_risk_recall"]) >= 0.50) if has_ar_in_val else True
    overfit_ok = float(best_val_rec.get("overfit_gap") or 0.0) <= 0.25

    reasons_block: list[str] = []
    if is_synthetic:
        reasons_block.append("Synthetic demonstration dataset cannot be promoted for real student predictions.")
    if not is_sufficient:
        reasons_block.append("Dataset below minimum production size (requires >= 45 records and >= 8 per class).")
    if not beats_baseline:
        reasons_block.append(f"Validation Macro-F1 ({best_val_rec['macro_f1']:.3f}) does not exceed naive baseline ({baseline_macro_f1:.3f}).")
    if not meets_mf1:
        reasons_block.append(f"Validation Macro-F1 ({best_val_rec['macro_f1']:.3f}) is below acceptance threshold (0.55).")
    if not meets_at_risk:
        reasons_block.append(f"Validation At-Risk Recall ({best_val_rec['at_risk_recall']:.3f}) is below threshold (0.50).")
    if not overfit_ok:
        reasons_block.append(f"Overfitting gap ({best_val_rec.get('overfit_gap', 0.0):.3f}) exceeds 0.25 limit.")

    acceptance_passed = len(reasons_block) == 0
    acceptance_notes = (
        f"Passed all acceptance gates (beats baseline {baseline_macro_f1:.3f}, Macro-F1 {best_val_rec['macro_f1']:.3f}, At-Risk Recall {best_val_rec['at_risk_recall']:.3f}). Ready as candidate awaiting Phase G5 review."
        if acceptance_passed
        else " | ".join(reasons_block)
    )
    model_status = "synthetic_demo" if is_synthetic else ("candidate" if acceptance_passed else "unreliable")

    # Fit winning configuration cleanly respecting temporal & student-group boundaries
    if split_info["has_separate_val"] and not X_val.empty:
        X_refit = pd.concat([X_train, X_val], axis=0, ignore_index=True)
        y_refit = np.concatenate([y_train, y_val], axis=0)
    else:
        X_refit = X_train
        y_refit = y_train

    winner_template = clone(fitted_candidates[best_algo])
    winner_refit_est = clone(winner_template)
    winner_refit_est.fit(X_refit, y_refit)

    probabilities_calibrated = False
    deployed_winner: Any = winner_refit_est
    calibration_strategy = "none"
    calibration_notes = ""
    calibration_samples = int(len(X_refit))
    refit_min_cls = int(pd.Series(y_refit).value_counts().min())
    calibration_min_cls = refit_min_cls

    if split_info["strategy_family"] == "chronological":
        # Strictly forbid shuffled K-fold calibration across temporal boundaries; only allow forward holdout calibration on validation
        if split_info["has_separate_val"] and not X_val.empty:
            val_min_cls = int(pd.Series(y_val).value_counts().min()) if len(y_val) > 0 else 0
            calibration_samples = int(len(X_val))
            calibration_min_cls = val_min_cls
            if len(X_val) >= MIN_CALIBRATION_TOTAL_SAMPLES and val_min_cls >= MIN_CALIBRATION_PER_CLASS:
                try:
                    fwd_base = clone(winner_template)
                    fwd_base.fit(X_train, y_train)
                    cal_fwd = CalibratedClassifierCV(FrozenEstimator(fwd_base), method="sigmoid")
                    cal_fwd.fit(X_val, y_val)
                    deployed_winner = cal_fwd
                    probabilities_calibrated = True
                    calibration_strategy = "chronological_forward_val_sigmoid"
                    calibration_notes = "Calibrated strictly forward on later-session validation holdout (zero future-session leakage)."
                except Exception as exc:
                    deployed_winner = winner_refit_est
                    probabilities_calibrated = False
                    calibration_strategy = "skipped_chronological_error"
                    calibration_notes = f"Forward chronological calibration skipped ({exc}); probabilities reported as N/A."
            else:
                calibration_strategy = "skipped_temporal_leakage_guard"
                calibration_notes = (
                    f"Calibration skipped on chronological split (validation slice has n={len(X_val)}, min_class={val_min_cls}; "
                    f"shuffled K-fold calibration disabled to prevent future-session temporal leakage). Confidence displayed as N/A."
                )
        else:
            calibration_strategy = "skipped_temporal_leakage_guard"
            calibration_notes = "Calibration skipped on 2-way chronological split to avoid temporal leakage across shuffled folds. Confidence displayed as N/A."
    elif split_info["strategy_family"] == "student_grouped":
        calibration_strategy = "skipped_student_group_guard"
        calibration_notes = "Calibration skipped on student-grouped split to prevent shared-student fold leakage. Confidence displayed as N/A."
    elif refit_min_cls >= MIN_CALIBRATION_PER_CLASS and len(X_refit) >= MIN_CALIBRATION_TOTAL_SAMPLES:
        try:
            cal_cv = StratifiedKFold(n_splits=min(3, refit_min_cls), shuffle=True, random_state=random_state)
            cal_clf = CalibratedClassifierCV(clone(winner_template), method="sigmoid", cv=cal_cv)
            cal_clf.fit(X_refit, y_refit)
            deployed_winner = cal_clf
            probabilities_calibrated = True
            calibration_strategy = f"stratified_{min(3, refit_min_cls)}fold_sigmoid"
            calibration_notes = f"Platt sigmoid calibration fit via {min(3, refit_min_cls)}-fold stratified CV inside Train+Val refit pool."
        except Exception as exc:
            deployed_winner = winner_refit_est
            probabilities_calibrated = False
            calibration_strategy = "skipped_calibration_error"
            calibration_notes = f"Calibration failed ({exc}); confidence displayed as N/A."
    else:
        calibration_strategy = "skipped_insufficient_samples"
        calibration_notes = (
            f"Calibration skipped: refit pool has n={len(X_refit)} (min {MIN_CALIBRATION_TOTAL_SAMPLES}) and "
            f"smallest class={refit_min_cls} (min {MIN_CALIBRATION_PER_CLASS}). Confidence displayed as N/A."
        )

    # Single untouched Independent Test evaluation (executed ONCE after selection & calibration)
    test_preds = deployed_winner.predict(X_test)
    test_probs = deployed_winner.predict_proba(X_test)
    test_cls = getattr(deployed_winner, "classes_", winner_refit_est.classes_)
    independent_test_metrics = compute_classification_metrics(
        y_test, test_preds, y_proba=test_probs, present_proba_classes=test_cls
    )
    independent_test_metrics["test_samples"] = int(len(X_test))

    best_val_arrays = val_eval_arrays.get(best_algo) or {}
    eval_artifacts = ml_evaluation.build_g4_evaluation_artifacts(
        best_algo=best_algo,
        winner_base_est=fitted_candidates[best_algo],
        deployed_winner=deployed_winner,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        test_preds=test_preds,
        test_probs=test_probs if probabilities_calibrated else None,
        test_cls=test_cls,
        val_preds=best_val_arrays.get("preds", np.asarray([])),
        val_probs=best_val_arrays.get("probs"),
        val_cls=best_val_arrays.get("cls"),
        eval_source_df=test_df,
        feature_cols=feature_cols_used,
        cv_splitter=cv_splitter,
        groups_train=groups_train,
        split_info=split_info,
        probabilities_calibrated=probabilities_calibrated,
        calibration_strategy=calibration_strategy,
        calibration_notes=calibration_notes,
        calibration_samples=calibration_samples,
        calibration_min_class=calibration_min_cls,
        ind_test_metrics=independent_test_metrics,
        val_metrics_rec=best_val_rec,
        random_state=random_state,
    )

    # 7. Auxiliary Random Forest Regressor ONLY when genuine numerical Final_Marks exist
    tr_fin_mask = train_df["final_marks"].notna() if "final_marks" in train_df.columns else pd.Series([False] * len(train_df))
    te_fin_mask = test_df["final_marks"].notna() if "final_marks" in test_df.columns else pd.Series([False] * len(test_df))
    if int(tr_fin_mask.sum()) >= 10 and int(te_fin_mask.sum()) >= 2:
        X_reg_tr = X_train.loc[tr_fin_mask.to_numpy(), ml_preprocessing.CORE_NUMERIC_FEATURES]
        y_reg_tr = pd.to_numeric(train_df.loc[tr_fin_mask, "final_marks"], errors="coerce")
        X_reg_te = X_test.loc[te_fin_mask.to_numpy(), ml_preprocessing.CORE_NUMERIC_FEATURES]
        y_reg_te = pd.to_numeric(test_df.loc[te_fin_mask, "final_marks"], errors="coerce")
        reg_pipe = ml_preprocessing.build_regression_pipeline(categorical_cols=None, random_state=random_state)
        reg_pipe.fit(X_reg_tr, y_reg_tr)
        reg_preds = reg_pipe.predict(X_reg_te)
        reg_metrics = {
            "status": "trained",
            "r2": round(float(r2_score(y_reg_te, reg_preds)), 3),
            "mae": round(float(mean_absolute_error(y_reg_te, reg_preds)), 2),
            "train_samples": int(len(X_reg_tr)),
            "test_samples": int(len(X_reg_te)),
        }
    else:
        reg_pipe = None
        reg_metrics = {
            "status": "skipped",
            "reason": "Insufficient genuine numerical Final_Marks rows (never fabricated).",
            "r2": None,
            "mae": None,
            "train_samples": int(tr_fin_mask.sum()),
            "test_samples": int(te_fin_mask.sum()),
        }

    total_duration = round(time.perf_counter() - run_start_ts, 3)
    completed_cnt = len(completed_algos)
    failed_cnt = sum(1 for r in algo_records.values() if r["status"] == "Failed")
    skipped_cnt = sum(1 for r in algo_records.values() if r["status"] == "Skipped")

    now = utcnow_str()
    version_tag = datetime.now().strftime("v%Y%m%d_%H%M%S_%f")[:22]
    ds_ref = (
        f"{ds_meta['dataset_name']} v{ds_version} ({len(df)} rows)"
        if ds_meta
        else f"college_{scope_cid}_historical ({len(df)} rows)"
    )
    artifact_path = os.path.join(candidates_dir, f"col_{scope_cid}_{version_tag}_{_slugify(best_algo)}.joblib")

    scope_key = f"college:{scope_cid}|dept:{int(dept_id or 0)}|subj:{int(subj_id or 0)}|sess:{int(sess_id or 0)}"
    target_policy_ver = hashlib.sha256(target_definition.encode("utf-8")).hexdigest()[:16]
    feature_schema_ver = "g3_8feat_v1"
    dep_versions = {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }

    # 8. Persist DB Metadata + Atomic Artifact Serialization (.tmp -> rename -> SHA-256 recorded in transaction)
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])

        reg_model = MLModelRegistry(
            college_id=scope_cid,
            training_dataset_id=ds_meta.get("dataset_id"),
            trained_by_user_id=actor.user_id,
            department_id=dept_id,
            session_id=sess_id,
            subject_id=subj_id,
            scope_type=scope_type,
            scope_key=scope_key,
            deployed_session_id=sess_id,
            deployment_scope_key=scope_key,
            status=model_status,
            model_name=best_algo,
            model_version=version_tag,
            training_dataset_reference=ds_ref,
            training_dataset_version=ds_version if ds_meta else None,
            dataset_source_type=source_type,
            training_mode=mode,
            target_definition=target_definition,
            feature_schema=json.dumps(feature_cols_used),
            feature_schema_version=feature_schema_ver,
            target_policy_version=target_policy_ver,
            dependency_versions_json=json.dumps(dep_versions),
            evaluation_metrics=json.dumps({
                "selected_model": best_algo,
                "baseline_macro_f1": baseline_macro_f1,
                "validation": {k: v for k, v in best_val_rec.items() if k != "classification_report"},
                "independent_test": {k: v for k, v in independent_test_metrics.items() if k != "classification_report"},
                "regressor": reg_metrics,
                "probabilities_calibrated": probabilities_calibrated,
                "calibration_strategy": calibration_strategy,
                "calibration_notes": calibration_notes,
            }),
            evaluation_artifacts_json=json.dumps(eval_artifacts),
            hyperparameters_json=json.dumps(best_val_rec.get("hyperparameters") or {}),
            validation_strategy=split_info["strategy"],
            split_details_json=json.dumps({"reason": split_info["reason"], **split_info["audit"]}),
            training_duration_sec=total_duration,
            selection_score=float(best_val_rec["macro_f1"]),
            baseline_macro_f1=baseline_macro_f1,
            acceptance_passed=acceptance_passed,
            acceptance_notes=acceptance_notes,
            model_file_reference=artifact_path,
            is_archived=False,
            is_active=False,  # Strictly NO auto-activation in Phase G3-G5!
            created_at=now,
        )
        session.add(reg_model)
        session.flush()

        th_obj = TrainingHistory(
            model_id=reg_model.model_id,
            training_dataset_id=ds_meta.get("dataset_id"),
            training_dataset_version=ds_version if ds_meta else None,
            dataset_source_type=source_type,
            department_id=dept_id,
            session_id=sess_id,
            subject_id=subj_id,
            training_status="completed" if failed_cnt == 0 else "completed_with_warnings",
            training_mode=mode,
            selected_algorithm=best_algo,
            dataset_reference=ds_ref,
            algorithms_run_json=json.dumps(algos_to_run),
            validation_strategy=split_info["strategy"],
            split_details_json=json.dumps({"reason": split_info["reason"], **split_info["audit"]}),
            completed_count=completed_cnt,
            failed_count=failed_cnt,
            skipped_count=skipped_cnt,
            training_duration_sec=total_duration,
            notes=acceptance_notes,
            trained_by_user_id=actor.user_id,
            trained_at=now,
        )
        session.add(th_obj)
        session.flush()

        for algo in algos_to_run:
            rec = algo_records[algo]
            session.add(
                MLAlgorithmEvaluation(
                    model_id=reg_model.model_id,
                    training_id=th_obj.training_id,
                    training_dataset_id=ds_meta.get("dataset_id"),
                    algorithm_name=algo,
                    status=rec["status"],
                    error_message=str(rec.get("error_message") or rec.get("notes") or ""),
                    split_role=str(rec.get("split_role") or "validation"),
                    accuracy=float(rec.get("accuracy") or 0.0),
                    balanced_accuracy=float(rec.get("balanced_accuracy") or 0.0),
                    macro_precision=float(rec.get("macro_precision") or 0.0),
                    macro_recall=float(rec.get("macro_recall") or 0.0),
                    macro_f1=float(rec.get("macro_f1") or 0.0),
                    weighted_f1=float(rec.get("weighted_f1") or 0.0),
                    train_macro_f1=rec.get("train_macro_f1"),
                    at_risk_precision=float(rec.get("at_risk_precision") or 0.0),
                    at_risk_recall=float(rec.get("at_risk_recall") or 0.0),
                    at_risk_f1=float(rec.get("at_risk_f1") or 0.0),
                    roc_auc_ovr=rec.get("roc_auc_ovr"),
                    pr_auc_at_risk=rec.get("pr_auc_at_risk"),
                    brier_score=rec.get("brier_score"),
                    log_loss_val=rec.get("log_loss"),
                    cv_macro_f1=rec.get("cv_macro_f1"),
                    cv_at_risk_f1=rec.get("cv_at_risk_f1"),
                    cv_std=rec.get("cv_std"),
                    cv_fold_scores_json=json.dumps(rec.get("cv_fold_scores") or []),
                    fit_time_sec=rec.get("duration_sec"),
                    inference_ms_per_100=rec.get("inference_ms_per_100"),
                    confusion_matrix_json=json.dumps(rec.get("confusion_matrix") or []),
                    per_class_metrics_json=json.dumps(rec.get("per_class") or {}),
                    classification_report_text=str(rec.get("classification_report") or ""),
                    hyperparameters_json=json.dumps(rec.get("hyperparameters") or {}),
                    is_selected=(algo == best_algo and rec["status"] == "Completed"),
                    created_at=now,
                )
            )

        model_id = int(reg_model.model_id)
        training_id = int(th_obj.training_id)

        bundle = {
            "pipeline_version": "g3",
            "model_id": model_id,
            "training_id": training_id,
            "college_id": scope_cid,
            "trained_by_user_id": int(auth_ctx.user_id),
            "department_id": dept_id,
            "session_id": sess_id,
            "subject_id": subj_id,
            "scope_type": scope_type,
            "scope_key": scope_key,
            "dataset_id": ds_meta.get("dataset_id"),
            "dataset_name": ds_meta.get("dataset_name", ""),
            "dataset_version": ds_version if ds_meta else None,
            "dataset_source_type": source_type,
            "dataset_reference": ds_ref,
            "model_version": version_tag,
            "selected_model_name": best_algo,
            "selected_classifier": deployed_winner,
            "winner_base_pipeline": winner_refit_est,
            "candidate_estimators": fitted_candidates,
            "shap_background": X_train[ml_preprocessing.CORE_NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(X_train[ml_preprocessing.CORE_NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").median()).fillna(0.0).head(20).to_numpy(dtype=float),
            "regressor_pipeline": reg_pipe,
            "reg_metrics": reg_metrics,
            "feature_cols": feature_cols_used,
            "feature_schema_version": feature_schema_ver,
            "target_policy_version": target_policy_ver,
            "dependency_versions": dep_versions,
            "categorical_cols": cat_cols,
            "scale_config": scale_config,
            "target_definition": target_definition,
            "training_mode": mode,
            "imbalance_strategy": imb_strat,
            "validation_strategy": split_info["strategy"],
            "split_info": {"reason": split_info["reason"], **split_info["audit"]},
            "baseline_macro_f1": baseline_macro_f1,
            "probabilities_calibrated": probabilities_calibrated,
            "calibration_strategy": calibration_strategy,
            "calibration_notes": calibration_notes,
            "acceptance_passed": acceptance_passed,
            "acceptance_notes": acceptance_notes,
            "model_status": model_status,
            "is_active": False,
            "validation_metrics": {k: v for k, v in algo_records.items()},
            "independent_test_metrics": independent_test_metrics,
            "evaluation_artifacts": eval_artifacts,
            "hyperparameters": best_val_rec.get("hyperparameters") or {},
            "training_duration_sec": total_duration,
            "completed_count": completed_cnt,
            "failed_count": failed_cnt,
            "skipped_count": skipped_cnt,
            "trained_at": now,
        }
        tmp_artifact = artifact_path + ".tmp"
        joblib.dump(bundle, tmp_artifact)
        with open(tmp_artifact, "rb") as fh:
            sha_hex = hashlib.sha256(fh.read()).hexdigest()
        size_bytes = int(os.path.getsize(tmp_artifact))
        os.replace(tmp_artifact, artifact_path)

        reg_model.artifact_sha256 = sha_hex
        reg_model.artifact_size_bytes = size_bytes
        bundle["artifact_sha256"] = sha_hex
        bundle["artifact_size_bytes"] = size_bytes

        log_audit(
            session,
            actor.user_id,
            scope_cid,
            "TRAIN_ML_G3_MODELS",
            f"model_id={model_id}, training_id={training_id}, algo={best_algo}, mode={mode}, "
            f"status={model_status}, source={source_type}, sha256={sha_hex[:12]}, auto_activated=False",
        )
    _emit_progress(current_algo=best_algo, message=f"Training run #{training_id} completed (no auto-activation).")

    summary_msg = (
        f"Training run #{training_id} finished in {total_duration:.2f}s ({completed_cnt} completed, "
        f"{failed_cnt} failed, {skipped_cnt} skipped). Recommended candidate: {best_algo} "
        f"[Val Macro-F1={best_val_rec['macro_f1']*100:.1f}%, Indep. Test Macro-F1={independent_test_metrics['macro_f1']*100:.1f}%]. "
        f"Status='{model_status}' (is_active=False — not activated for production)."
    )
    return bundle, summary_msg


def load_candidate_model_bundle(
    auth_ctx: AuthContext,
    model_id: int,
    db_url: str | None = None,
    allowed_models_dir: str | None = None,
) -> dict[str, Any]:
    """Load an authorized saved candidate artifact cleanly after path-containment & SHA-256 verification."""
    from backend import ml_registry

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        rec = session.get(MLModelRegistry, int(model_id))
        if rec is None:
            raise ValueError("Model record not found.")
        enforce_college_scope(actor, rec.college_id)
        role = normalize_role(actor.role)
        if role == "faculty" and rec.trained_by_user_id is not None and int(rec.trained_by_user_id) != int(actor.user_id):
            raise PermissionError("Access denied: model artifact belongs to another faculty member.")
        if role == "hod" and rec.department_id is not None and int(rec.department_id) != int(actor.department_id):
            raise PermissionError("Access denied: model belongs to a different department.")
        art = ml_registry.verify_artifact_integrity(
            rec, allowed_models_dir=allowed_models_dir, load_bundle=True, session=session
        )
        if not art["valid"] or art.get("bundle") is None:
            raise FileNotFoundError(art["reason"])
        return art["bundle"]


def predict_with_candidate_bundle(bundle: dict[str, Any], raw_df: pd.DataFrame) -> pd.DataFrame:
    """Reproducibly run pre-exam classification inference using a loaded G3 candidate bundle."""
    scales = bundle.get("scale_config") or ml_validation.DEFAULT_MARK_SCALES
    cat_cols = list(bundle.get("categorical_cols") or [])
    feat_cols = list(bundle.get("feature_cols") or ml_preprocessing.CORE_NUMERIC_FEATURES)
    X_full = ml_preprocessing.prepare_model_input_frame(raw_df, scale_config=scales, include_context=True)
    for col in feat_cols:
        if col not in X_full.columns:
            X_full[col] = np.nan if col in ml_preprocessing.CORE_NUMERIC_FEATURES else "Unknown"
    X_in = X_full[feat_cols].copy()

    clf = bundle["selected_classifier"]
    preds = np.asarray(clf.predict(X_in), dtype=int)
    probs = np.asarray(clf.predict_proba(X_in), dtype=float)
    cls_order = [int(c) for c in getattr(clf, "classes_", [0, 1, 2])]

    pred_labels = ml_preprocessing.decode_target_labels(preds)
    probs_list: list[dict[str, float]] = []
    confs: list[Optional[float]] = []
    conf_displays: list[str] = []
    is_cal = bool(bundle.get("probabilities_calibrated"))
    cal_reason = str(bundle.get("calibration_notes") or "Calibrated probabilities unavailable; raw probabilities withheld.")
    for row_p in probs:
        if is_cal:
            p_dict = {
                ml_validation.CLASS_LABELS[c_idx]: round(float(p_val) * 100.0, 2)
                for c_idx, p_val in zip(cls_order, row_p)
                if 0 <= c_idx < len(ml_validation.CLASS_LABELS)
            }
            probs_list.append(p_dict)
            if p_dict:
                c_val = round(float(max(p_dict.values())), 2)
                confs.append(c_val)
                conf_displays.append(f"{c_val:.1f}%")
            else:
                confs.append(None)
                conf_displays.append("N/A")
        else:
            # Never expose uncalibrated probabilities or fake 0% confidence when calibration was skipped/insufficient
            probs_list.append({})
            confs.append(None)
            conf_displays.append("N/A")

    out = raw_df.copy()
    out["ml_predicted_category"] = pred_labels
    out["ml_probabilities"] = probs_list
    out["confidence"] = confs
    out["confidence_display"] = conf_displays
    out["confidence_note"] = "" if is_cal else cal_reason

    reg_pipe = bundle.get("regressor_pipeline")
    if reg_pipe is not None:
        reg_preds = reg_pipe.predict(X_full[ml_preprocessing.CORE_NUMERIC_FEATURES])
        out["ml_estimated_final_marks"] = [round(max(0.0, min(100.0, float(v))), 1) for v in reg_preds]
    else:
        out["ml_estimated_final_marks"] = np.nan
    return out


def validate_model_activation_eligibility(
    auth_ctx: AuthContext,
    model_id: int,
    db_url: str | None = None,
    allowed_models_dir: str | None = None,
) -> tuple[bool, str]:
    """Delegate production eligibility validation cleanly to the centralized Phase G5 registry."""
    from backend import ml_registry

    chk = ml_registry.check_model_eligibility(
        auth_ctx, model_id, allowed_models_dir=allowed_models_dir, db_url=db_url
    )
    if chk["eligible"]:
        return True, "Candidate passes all 15 Phase G5 reliability, integrity, and provenance checks."
    return False, "; ".join(chk["blocking_reasons"])


def list_training_runs_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    """List training runs respecting Faculty / HOD / Principal authorization scopes."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = (
            select(
                TrainingHistory.training_id,
                TrainingHistory.model_id,
                TrainingHistory.training_dataset_id,
                TrainingHistory.training_dataset_version,
                TrainingHistory.dataset_source_type,
                TrainingHistory.training_status,
                TrainingHistory.training_mode,
                TrainingHistory.selected_algorithm,
                TrainingHistory.dataset_reference,
                TrainingHistory.validation_strategy,
                TrainingHistory.completed_count,
                TrainingHistory.failed_count,
                TrainingHistory.skipped_count,
                TrainingHistory.training_duration_sec,
                TrainingHistory.trained_at,
                MLModelRegistry.model_version,
                MLModelRegistry.status.label("model_status"),
                MLModelRegistry.is_active,
                MLModelRegistry.acceptance_passed,
                MLModelRegistry.selection_score,
                Department.department_name,
                User.name.label("trained_by_name"),
            )
            .join(MLModelRegistry, MLModelRegistry.model_id == TrainingHistory.model_id)
            .outerjoin(Department, Department.department_id == TrainingHistory.department_id)
            .outerjoin(User, User.user_id == TrainingHistory.trained_by_user_id)
            .where(MLModelRegistry.college_id == cid)
            .order_by(TrainingHistory.training_id.desc())
        )
        if role == "hod":
            stmt = stmt.where(TrainingHistory.department_id == int(actor.department_id))
        elif role == "faculty":
            stmt = stmt.where(TrainingHistory.trained_by_user_id == int(actor.user_id))

        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def get_training_run_comparison(auth_ctx: AuthContext, training_id: int, db_url: str | None = None) -> dict[str, Any]:
    """Fetch persisted 10-algorithm comparison table, split details, and independent test results for a training run."""
    data = ml_evaluation.get_model_evaluation_report_data(auth_ctx, training_id, db_url=db_url)
    df = data["evaluations_df"]
    if not df.empty and "CV Mean" in df.columns and "CV Mean Macro-F1" not in df.columns:
        df["CV Mean Macro-F1"] = df["CV Mean"]
    return data
