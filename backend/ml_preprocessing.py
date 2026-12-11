"""
Phase G2 Fold-Safe ML Preprocessing & 10-Algorithm Pipeline Factory.

All transformers fit strictly inside training folds (never on the full dataset)
and support all 10 classification algorithms plus backward-compatible inputs
missing optional fields such as quiz_marks or previous_performance.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from backend.ml_validation import CLASS_LABELS, DEFAULT_MARK_SCALES, normalize_scale_config

ALL_CLASSIFICATION_ALGORITHMS: list[str] = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "SVM (RBF)",
    "KNN",
    "Gaussian Naive Bayes",
    "LightGBM",
    "CatBoost",
]

CORE_NUMERIC_FEATURES: list[str] = [
    "attendance",
    "internal_1_pct",
    "internal_2_pct",
    "assignment_pct",
    "quiz_pct",
    "practical_pct",
    "previous_performance",
    "previous_backlogs",
]

RAW_PRE_EXAM_INPUT_FEATURES: list[str] = [
    "attendance",
    "internal_1",
    "internal_2",
    "assignment_marks",
    "quiz_marks",
    "practical_marks",
    "previous_performance",
    "previous_backlogs",
]

CONTEXT_CATEGORICAL_FEATURES: list[str] = [
    "department_name",
    "semester",
    "subject_name",
]

ALGORITHMS_REQUIRING_SCALING: set[str] = {
    "Logistic Regression",
    "SVM (RBF)",
    "KNN",
    "Gaussian Naive Bayes",
}

ALGORITHMS_NATIVE_CATEGORICAL: set[str] = {
    "CatBoost",
    "LightGBM",
}

LABEL_TO_INT: dict[str, int] = {lbl: idx for idx, lbl in enumerate(CLASS_LABELS)}
INT_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(CLASS_LABELS)}


def encode_target_labels(y: pd.Series | list | np.ndarray) -> np.ndarray:
    arr = []
    for v in y:
        s = str(v).strip()
        if s not in LABEL_TO_INT:
            raise ValueError(f"Unsupported performance label '{v}'. Expected one of {CLASS_LABELS}.")
        arr.append(LABEL_TO_INT[s])
    return np.asarray(arr, dtype=int)


def decode_target_labels(y_idx: pd.Series | list | np.ndarray) -> list[str]:
    return [INT_TO_LABEL[int(v)] for v in y_idx]


class DenseArrayConverter(BaseEstimator, TransformerMixin):
    """Guarantee a finite 2D float64 dense ndarray (required by GaussianNB & dense estimators)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        arr = np.asarray(X, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=0.0)


def _coalesce_series(df: pd.DataFrame, candidates: list[str], default_val: Any = np.nan) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return pd.Series([default_val] * len(df), index=df.index)


def compute_feature_completeness_pct(df: pd.DataFrame) -> float:
    """Percentage of the 8 pre-exam predictive features populated across rows."""
    if df is None or df.empty:
        return 0.0
    normalized = prepare_model_input_frame(df, include_context=False)
    present_means = [float(normalized[c].notna().mean()) for c in CORE_NUMERIC_FEATURES]
    return round((sum(present_means) / len(CORE_NUMERIC_FEATURES)) * 100.0, 2)


def prepare_model_input_frame(
    df: pd.DataFrame,
    scale_config: Optional[dict[str, float]] = None,
    include_context: bool = False,
) -> pd.DataFrame:
    """
    Convert raw historical or current pre-exam student DataFrames into normalized,
    leakage-free model inputs preserving internal_1, internal_2, assignment, and quiz separately.
    """
    scales = normalize_scale_config(scale_config)
    out = pd.DataFrame(index=df.index)

    att = pd.to_numeric(_coalesce_series(df, ["attendance", "Attendance"]), errors="coerce")
    i1_raw = pd.to_numeric(_coalesce_series(df, ["internal_1", "Internal_1"]), errors="coerce")
    i2_raw = pd.to_numeric(_coalesce_series(df, ["internal_2", "Internal_2"]), errors="coerce")
    asn_raw = pd.to_numeric(
        _coalesce_series(df, ["assignment_marks", "assignment", "Assignment"]), errors="coerce"
    )
    qz_raw = pd.to_numeric(
        _coalesce_series(df, ["quiz_marks", "quiz", "Quiz_Marks", "Quiz"]), errors="coerce"
    )
    prac_raw = pd.to_numeric(
        _coalesce_series(df, ["practical_marks", "practical", "Practical"]), errors="coerce"
    )
    prev_perf = pd.to_numeric(
        _coalesce_series(df, ["previous_performance", "Previous_Performance"]), errors="coerce"
    )
    prev_bk = pd.to_numeric(
        _coalesce_series(df, ["previous_backlogs", "Previous_Backlogs"], default_val=0),
        errors="coerce",
    )

    out["attendance"] = np.clip(att, 0.0, 100.0)
    out["internal_1_pct"] = np.clip((i1_raw / scales["internal_1_max"]) * 100.0, 0.0, 100.0)
    out["internal_2_pct"] = np.clip((i2_raw / scales["internal_2_max"]) * 100.0, 0.0, 100.0)
    out["assignment_pct"] = np.clip((asn_raw / scales["assignment_max"]) * 100.0, 0.0, 100.0)
    out["quiz_pct"] = np.clip((qz_raw / scales["quiz_max"]) * 100.0, 0.0, 100.0)
    out["practical_pct"] = np.clip((prac_raw / scales["practical_max"]) * 100.0, 0.0, 100.0)
    out["previous_performance"] = np.clip(prev_perf, 0.0, 100.0)
    out["previous_backlogs"] = np.clip(prev_bk.fillna(0.0), 0.0, 20.0)

    if include_context:
        out["department_name"] = (
            _coalesce_series(df, ["department_name", "department", "Department"], default_val="Unknown")
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )
        out["semester"] = (
            _coalesce_series(df, ["semester", "Semester"], default_val="Unknown")
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )
        out["subject_name"] = (
            _coalesce_series(df, ["subject_name", "subject", "Subject"], default_val="Unknown")
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )

    return out


def build_column_transformer(
    use_scaler: bool,
    categorical_cols: Optional[list[str]] = None,
) -> ColumnTransformer:
    """
    Build fold-safe ColumnTransformer producing dense float outputs compatible with all 10 models.
    `keep_empty_features=True` ensures optional 100%-NaN fields (like quiz_pct or previous_performance)
    preserve deterministic shape cleanly across training and inference.
    """
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if use_scaler:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_pipe, list(CORE_NUMERIC_FEATURES)),
    ]
    cat_cols = [c for c in (categorical_cols or []) if c in CONTEXT_CATEGORICAL_FEATURES]
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_native_categorical_frame(
    X: pd.DataFrame,
    numeric_medians: Optional[dict[str, float]] = None,
    categorical_cols: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """
    Prepare native categorical inputs (Pandas category / string labels) inside a training fold
    for CatBoost / LightGBM without exploding feature count via one-hot encoding.
    """
    df = X.copy()
    medians = dict(numeric_medians or {})
    for col in CORE_NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        s = pd.to_numeric(df[col], errors="coerce")
        if col not in medians:
            med = float(s.median()) if s.notna().any() else 0.0
            medians[col] = 0.0 if not np.isfinite(med) else med
        df[col] = s.fillna(medians[col]).astype(float)

    used_cats: list[str] = []
    for col in (categorical_cols or []):
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).replace("", "Unknown").astype("category")
            used_cats.append(col)

    return df[CORE_NUMERIC_FEATURES + used_cats], used_cats, medians


def apply_fold_resampling(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    strategy: str = "none",
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Optional imbalance hook intended strictly INSIDE training folds.
    Supports 'none' and 'random_oversample' (up-sampling minority classes only on training fold).
    """
    strat = str(strategy or "none").strip().lower()
    if strat in ("none", "", "class_weight"):
        return X_train, y_train
    if strat != "random_oversample":
        raise ValueError(f"Unsupported fold resampling strategy: '{strategy}'")

    rng = np.random.RandomState(random_state)
    y_arr = np.asarray(y_train)
    unique_cls, counts = np.unique(y_arr, return_counts=True)
    max_cnt = int(counts.max())
    picked_indices: list[int] = []
    for cls, cnt in zip(unique_cls, counts):
        cls_idx = np.where(y_arr == cls)[0]
        picked_indices.extend(cls_idx.tolist())
        if cnt < max_cnt:
            extra = rng.choice(cls_idx, size=max_cnt - int(cnt), replace=True)
            picked_indices.extend(extra.tolist())
    rng.shuffle(picked_indices)
    return X_train.iloc[picked_indices].reset_index(drop=True), y_arr[picked_indices]


def build_classifier_estimator(
    algorithm_name: str,
    n_train_samples: int = 60,
    n_classes: int = 3,
    use_class_weight: bool = True,
    random_state: int = 42,
):
    """Instantiate one of the 10 approved classification algorithms cleanly."""
    name = str(algorithm_name).strip()
    cw = "balanced" if use_class_weight else None
    n_neighbors = max(3, min(7, max(3, n_train_samples // 6)))

    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1500, class_weight=cw, random_state=random_state)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, class_weight=cw, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=2, class_weight=cw, random_state=random_state
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=random_state
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            random_state=random_state,
            n_jobs=1,
        )
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", C=1.5, probability=True, class_weight=cw, random_state=random_state)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")
    if name == "Gaussian Naive Bayes":
        return GaussianNB(var_smoothing=1e-8)
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=max(2, min(10, n_train_samples // 10)),
            class_weight=cw,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        )
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=150,
            depth=5,
            learning_rate=0.08,
            auto_class_weights="Balanced" if use_class_weight else None,
            random_seed=random_state,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"Unsupported classification algorithm: '{algorithm_name}'")


def build_classification_pipeline(
    algorithm_name: str,
    n_train_samples: int = 60,
    n_classes: int = 3,
    categorical_cols: Optional[list[str]] = None,
    use_class_weight: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Return a fold-safe scikit-learn Pipeline wrapping ColumnTransformer + Estimator."""
    name = str(algorithm_name).strip()
    use_scaler = name in ALGORITHMS_REQUIRING_SCALING
    preprocessor = build_column_transformer(use_scaler=use_scaler, categorical_cols=categorical_cols)
    estimator = build_classifier_estimator(
        name,
        n_train_samples=n_train_samples,
        n_classes=n_classes,
        use_class_weight=use_class_weight,
        random_state=random_state,
    )
    steps: list[tuple[str, Any]] = [("preprocess", preprocessor)]
    if name == "Gaussian Naive Bayes":
        steps.append(("dense", DenseArrayConverter()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def build_all_ten_pipelines(
    n_train_samples: int = 60,
    n_classes: int = 3,
    categorical_cols: Optional[list[str]] = None,
    selected_algorithms: Optional[list[str]] = None,
    use_class_weight: bool = True,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Build fold-safe Pipelines for all 10 approved algorithms or a selected subset."""
    targets = selected_algorithms if selected_algorithms else ALL_CLASSIFICATION_ALGORITHMS
    return {
        algo: build_classification_pipeline(
            algo,
            n_train_samples=n_train_samples,
            n_classes=n_classes,
            categorical_cols=categorical_cols,
            use_class_weight=use_class_weight,
            random_state=random_state,
        )
        for algo in targets
    }


def build_regression_pipeline(
    categorical_cols: Optional[list[str]] = None,
    random_state: int = 42,
) -> Pipeline:
    """Separate fold-safe regressor pipeline used ONLY when genuine numeric Final_Marks exist."""
    preprocessor = build_column_transformer(use_scaler=False, categorical_cols=categorical_cols)
    return Pipeline([
        ("preprocess", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=2, random_state=random_state)),
    ])
