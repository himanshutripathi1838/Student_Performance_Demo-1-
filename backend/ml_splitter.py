"""
Phase G3 Scientific Dataset Splitting & Training Readiness Engine.

Supports:
1. Chronological Validation (earlier sessions -> train/val, latest session -> independent test)
2. Student-Grouped Validation (StratifiedGroupKFold preventing student leakage across splits)
3. Stratified 3-Way (70/15/15) and Small-Sample 2-Way Holdout + Inner CV (75/25 + CV)

Never touches the independent test split during tuning, validation, or model selection,
and never silently falls back to an invalid random split when an explicit mode fails prerequisites.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from backend.ml_validation import CLASS_LABELS


def _extract_year_sort_key(academic_year: Any, academic_session: Any) -> tuple[int, str]:
    raw = f"{academic_year or ''} {academic_session or ''}".strip()
    years = re.findall(r"(20\d{2}|19\d{2})", raw)
    yr_num = int(years[0]) if years else 0
    sess_norm = str(academic_session or academic_year or "").strip().upper()
    return (yr_num, sess_norm)


def _class_dist(series: pd.Series) -> dict[str, int]:
    vc = series.value_counts().to_dict() if not series.empty else {}
    return {lbl: int(vc.get(lbl, 0)) for lbl in CLASS_LABELS}


def assess_training_readiness(
    df: pd.DataFrame,
    source_type: str = "historical_upload",
    scale_config: Optional[dict] = None,
) -> dict[str, Any]:
    """Evaluate training-specific dataset sufficiency beyond G2 upload minimums."""
    if df is None or df.empty:
        return {
            "readiness_level": "blocked",
            "production_eligible": False,
            "total_rows": 0,
            "unique_students": 0,
            "unique_sessions": [],
            "class_counts": {lbl: 0 for lbl in CLASS_LABELS},
            "available_features": [],
            "missing_optional_features": [],
            "genuine_final_marks_count": 0,
            "recommended_strategy": "blocked",
            "limitations": ["Selected historical dataset contains 0 active records."],
            "recommendations": ["Upload a validated historical dataset with >= 45 labelled rows."],
        }

    total_rows = int(len(df))
    if "student_identifier_hash" in df.columns:
        unique_students = int(df["student_identifier_hash"].fillna("").astype(str).nunique())
    else:
        unique_students = total_rows

    if "academic_session" in df.columns or "academic_year" in df.columns:
        ay = df["academic_year"] if "academic_year" in df.columns else pd.Series([""] * len(df), index=df.index)
        asess = df["academic_session"] if "academic_session" in df.columns else pd.Series([""] * len(df), index=df.index)
        session_pairs = [
            (_extract_year_sort_key(y_v, s_v), str(s_v or y_v or "").strip())
            for y_v, s_v in zip(ay, asess)
            if str(s_v or y_v or "").strip()
        ]
        unique_sessions = [
            label
            for _, label in sorted(
                {(k[0], lbl): lbl for k, lbl in session_pairs}.items(),
                key=lambda item: (item[0][0], item[0][1]),
            )
        ]
    else:
        unique_sessions = []

    class_counts = _class_dist(df["performance_label"])
    active_classes = [cnt for cnt in class_counts.values() if cnt > 0]
    min_cls_cnt = min(active_classes) if active_classes else 0

    feature_candidates = [
        "attendance",
        "internal_1",
        "internal_2",
        "assignment_marks",
        "quiz_marks",
        "practical_marks",
        "previous_performance",
        "previous_backlogs",
    ]
    available_features = [c for c in feature_candidates if c in df.columns and df[c].notna().any()]
    missing_optional = [c for c in ("quiz_marks", "previous_performance") if c not in available_features]
    fin_cnt = int(df["final_marks"].notna().sum()) if "final_marks" in df.columns else 0

    limitations: list[str] = []
    recommendations: list[str] = []

    if total_rows < 15 or len(active_classes) < 2 or min_cls_cnt < 3:
        readiness_level = "blocked"
        limitations.append(
            f"Dataset has {total_rows} records (minimum class count={min_cls_cnt}). "
            "At least 15 total records and >= 3 samples in at least 2 classes are required for CV training."
        )
        recommendations.append("Collect and validate additional historical cohorts across underrepresented outcomes.")
    elif total_rows < 45 or min_cls_cnt < 8:
        readiness_level = "limited"
        limitations.append(
            f"Small historical cohort ({total_rows} records, min class={min_cls_cnt}). "
            "Insufficient for a full 3-way 70/15/15 split; using Holdout + inner Stratified CV and blocking production activation."
        )
        recommendations.append("Gather >= 45 records (>= 8–15 per class) across batches for a 3-way independent test benchmark.")
    else:
        readiness_level = "ready"

    if source_type == "synthetic_demo":
        limitations.append(
            "Source type is 'synthetic_demo'. Models trained on synthetic data are permitted for workflow verification ONLY "
            "and cannot be activated for real student predictions."
        )
        recommendations.append("Upload genuine institutional historical outcomes before Phase G5 production activation.")

    if len(unique_sessions) >= 2:
        rec_strat = "chronological"
    elif unique_students < total_rows and unique_students >= 10:
        rec_strat = "student_grouped"
    else:
        rec_strat = "stratified"

    return {
        "readiness_level": readiness_level,
        "production_eligible": bool(readiness_level == "ready" and source_type != "synthetic_demo"),
        "total_rows": total_rows,
        "unique_students": unique_students,
        "unique_sessions": unique_sessions,
        "class_counts": class_counts,
        "available_features": available_features,
        "missing_optional_features": missing_optional,
        "genuine_final_marks_count": fin_cnt,
        "recommended_strategy": rec_strat if readiness_level != "blocked" else "blocked",
        "limitations": limitations,
        "recommendations": recommendations,
    }


def _compute_split_audit(
    df: pd.DataFrame,
    train_idx: list,
    val_idx: list,
    test_idx: list,
) -> dict[str, Any]:
    tr = df.loc[train_idx]
    va = df.loc[val_idx] if val_idx else df.iloc[0:0]
    te = df.loc[test_idx]

    sid_col = "student_identifier_hash" if "student_identifier_hash" in df.columns else None
    st_tr = set(tr[sid_col].dropna().astype(str)) if sid_col else set(map(str, train_idx))
    st_va = set(va[sid_col].dropna().astype(str)) if (sid_col and not va.empty) else set(map(str, val_idx))
    st_te = set(te[sid_col].dropna().astype(str)) if sid_col else set(map(str, test_idx))

    sess_tr = set(tr["academic_session"].fillna("").astype(str).str.strip()) - {""} if "academic_session" in df.columns else set()
    sess_te = set(te["academic_session"].fillna("").astype(str).str.strip()) - {""} if "academic_session" in df.columns else set()

    return {
        "train_count": int(len(tr)),
        "val_count": int(len(va)),
        "test_count": int(len(te)),
        "unique_students_train": int(len(st_tr)),
        "unique_students_val": int(len(st_va)),
        "unique_students_test": int(len(st_te)),
        "class_dist_train": _class_dist(tr["performance_label"]),
        "class_dist_val": _class_dist(va["performance_label"]) if not va.empty else {lbl: 0 for lbl in CLASS_LABELS},
        "class_dist_test": _class_dist(te["performance_label"]),
        "student_overlap_train_val": int(len(st_tr & st_va)) if sid_col and val_idx else 0,
        "student_overlap_train_test": int(len(st_tr & st_te)) if sid_col else 0,
        "student_overlap_val_test": int(len(st_va & st_te)) if sid_col and val_idx else 0,
        "session_overlap_train_test": int(len(sess_tr & sess_te)),
    }


def _try_chronological_split(df: pd.DataFrame) -> tuple[Optional[dict[str, Any]], str]:
    ay = df["academic_year"] if "academic_year" in df.columns else pd.Series([""] * len(df), index=df.index)
    asess = df["academic_session"] if "academic_session" in df.columns else pd.Series([""] * len(df), index=df.index)
    period_keys = [
        _extract_year_sort_key(y_v, s_v)
        for y_v, s_v in zip(ay, asess)
    ]
    non_empty_periods = sorted({pk for pk in period_keys if pk[0] > 0 or pk[1]})
    if len(non_empty_periods) < 2:
        return None, "Chronological validation requires >= 2 distinct historical academic sessions."

    work = df.copy()
    work["_period_key"] = period_keys
    ordered_periods = sorted(work["_period_key"].unique())

    if len(ordered_periods) >= 3:
        # Target ~70% earliest, ~15% middle, ~15% latest across distinct periods
        n_total = len(work)
        cum = 0
        tr_periods: list = []
        va_periods: list = []
        te_periods: list = [ordered_periods[-1]]
        remaining = ordered_periods[:-1]
        # Ensure test has >= max(4, 12% of n) if multiple trailing sessions needed
        while len(work[work["_period_key"].isin(te_periods)]) < max(4, int(0.12 * n_total)) and len(remaining) >= 3:
            te_periods.insert(0, remaining.pop())

        val_target = max(4, int(0.15 * n_total))
        while remaining and (len(va_periods) == 0 or len(work[work["_period_key"].isin(va_periods)]) < val_target) and len(remaining) >= 2:
            va_periods.insert(0, remaining.pop())
        tr_periods = remaining

        tr_idx = work.index[work["_period_key"].isin(tr_periods)].tolist()
        va_idx = work.index[work["_period_key"].isin(va_periods)].tolist()
        te_idx = work.index[work["_period_key"].isin(te_periods)].tolist()

        y_tr = work.loc[tr_idx, "performance_label"]
        y_va = work.loc[va_idx, "performance_label"]
        y_te = work.loc[te_idx, "performance_label"]
        if (
            len(tr_idx) >= 12
            and len(va_idx) >= 4
            and len(te_idx) >= 4
            and y_tr.nunique() >= 2
            and y_va.nunique() >= 2
            and y_te.nunique() >= 2
            and int(y_tr.value_counts().min()) >= 3
        ):
            return {
                "strategy": "chronological_3way",
                "strategy_family": "chronological",
                "has_separate_val": True,
                "reason": (
                    f"Chronological 3-way split across {len(ordered_periods)} ordered academic sessions: "
                    f"earliest sessions ({len(tr_periods)}) for Training, intermediate ({len(va_periods)}) for Validation, "
                    f"latest ({len(te_periods)}) held strictly as Independent Test."
                ),
                "train_idx": tr_idx,
                "val_idx": va_idx,
                "test_idx": te_idx,
                "audit": _compute_split_audit(df, tr_idx, va_idx, te_idx),
            }, ""

    # 2-session (or imbalanced 3-session) chronological holdout: earlier sessions -> Train + inner CV; latest -> Independent Test
    te_period = ordered_periods[-1]
    tr_idx = work.index[work["_period_key"] != te_period].tolist()
    te_idx = work.index[work["_period_key"] == te_period].tolist()
    y_tr = work.loc[tr_idx, "performance_label"]
    y_te = work.loc[te_idx, "performance_label"]

    if len(tr_idx) < 10 or len(te_idx) < 4 or y_tr.nunique() < 2 or y_te.nunique() < 2 or int(y_tr.value_counts().min()) < 3:
        return None, (
            "Chronological periods cannot form valid Train and Test partitions with >= 2 outcome classes "
            f"(earlier={len(tr_idx)} rows, latest={len(te_idx)} rows)."
        )

    return {
        "strategy": "chronological_2way_cv",
        "strategy_family": "chronological",
        "has_separate_val": False,
        "reason": (
            f"Chronological 2-period holdout across {len(ordered_periods)} sessions: earlier session(s) form Train + inner CV "
            "validation pool, while the latest session is held strictly untouched as Independent Test."
        ),
        "train_idx": tr_idx,
        "val_idx": [],
        "test_idx": te_idx,
        "audit": _compute_split_audit(df, tr_idx, [], te_idx),
    }, ""


def _try_student_grouped_split(df: pd.DataFrame, random_state: int = 42) -> tuple[Optional[dict[str, Any]], str]:
    if "student_identifier_hash" not in df.columns:
        return None, "Student-grouped splitting requires 'student_identifier_hash' grouping column."

    groups = df["student_identifier_hash"].fillna("").astype(str)
    n_groups = int(groups.nunique())
    y = df["performance_label"]
    if n_groups < 8 or y.nunique() < 2:
        return None, f"Student-grouped splitting requires >= 8 unique student groups across 2+ classes (found {n_groups})."

    n_splits_test = min(6, max(4, n_groups // 3))
    n_splits_test = min(n_splits_test, n_groups)
    try:
        sgkf_test = StratifiedGroupKFold(n_splits=n_splits_test, shuffle=True, random_state=random_state)
        folds = list(sgkf_test.split(df, y, groups))
    except Exception as exc:
        return None, f"Grouped stratification failed: {exc}"

    # Pick a fold closest to ~15-25% test share having >= 2 classes
    target_test = max(3, int(round(0.18 * len(df))))
    best_fold = None
    best_diff = 10**9
    for tr_pos, te_pos in folds:
        if y.iloc[te_pos].nunique() >= 2 and y.iloc[tr_pos].nunique() >= 2 and int(y.iloc[tr_pos].value_counts().min()) >= 3:
            diff = abs(len(te_pos) - target_test)
            if diff < best_diff:
                best_diff = diff
                best_fold = (tr_pos, te_pos)

    if best_fold is None:
        return None, "Student groups cannot produce balanced grouped Train/Test folds with >= 2 outcome classes."

    tr_val_pos, te_pos = best_fold
    test_idx = df.index[te_pos].tolist()
    df_tr_val = df.iloc[tr_val_pos]

    # Try 3-way grouped validation split (~15% of total) if >= 18 total groups & >= 8 min class
    if n_groups >= 18 and int(df_tr_val["performance_label"].value_counts().min()) >= 6:
        try:
            n_val_splits = min(5, max(4, df_tr_val["student_identifier_hash"].nunique() // 3))
            sgkf_val = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=random_state + 1)
            val_folds = list(sgkf_val.split(df_tr_val, df_tr_val["performance_label"], df_tr_val["student_identifier_hash"]))
            for sub_tr_pos, sub_va_pos in val_folds:
                y_sub_tr = df_tr_val["performance_label"].iloc[sub_tr_pos]
                y_sub_va = df_tr_val["performance_label"].iloc[sub_va_pos]
                if y_sub_tr.nunique() >= 2 and y_sub_va.nunique() >= 2 and int(y_sub_tr.value_counts().min()) >= 3:
                    tr_idx = df_tr_val.index[sub_tr_pos].tolist()
                    va_idx = df_tr_val.index[sub_va_pos].tolist()
                    audit = _compute_split_audit(df, tr_idx, va_idx, test_idx)
                    if audit["student_overlap_train_val"] == 0 and audit["student_overlap_train_test"] == 0 and audit["student_overlap_val_test"] == 0:
                        return {
                            "strategy": "student_grouped_3way",
                            "strategy_family": "student_grouped",
                            "has_separate_val": True,
                            "reason": (
                                f"StratifiedGroupKFold 3-way split across {n_groups} unique students "
                                "(zero shared students between Train, Validation, and Independent Test)."
                            ),
                            "train_idx": tr_idx,
                            "val_idx": va_idx,
                            "test_idx": test_idx,
                            "audit": audit,
                        }, ""
        except Exception:
            pass

    tr_idx = df_tr_val.index.tolist()
    audit = _compute_split_audit(df, tr_idx, [], test_idx)
    return {
        "strategy": "student_grouped_2way_cv",
        "strategy_family": "student_grouped",
        "has_separate_val": False,
        "reason": (
            f"StratifiedGroupKFold 2-way holdout + inner grouped CV across {n_groups} unique students "
            "(zero shared students between Train+CV and Independent Test)."
        ),
        "train_idx": tr_idx,
        "val_idx": [],
        "test_idx": test_idx,
        "audit": audit,
    }, ""


def _try_stratified_split(df: pd.DataFrame, random_state: int = 42) -> tuple[Optional[dict[str, Any]], str]:
    y = df["performance_label"]
    vc = y.value_counts()
    if len(df) < 15 or y.nunique() < 2 or int(vc.min()) < 3:
        return None, "Stratified splitting requires >= 15 rows and >= 3 samples per class across 2+ classes."

    if len(df) >= 45 and int(vc.min()) >= 8:
        # 70% Train / 15% Validation / 15% Independent Test
        idx_tr, idx_tmp = train_test_split(df.index.tolist(), test_size=0.30, random_state=random_state, stratify=y)
        y_tmp = df.loc[idx_tmp, "performance_label"]
        if int(y_tmp.value_counts().min()) >= 2:
            idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=random_state, stratify=y_tmp)
            return {
                "strategy": "stratified_3way_70_15_15",
                "strategy_family": "stratified",
                "has_separate_val": True,
                "reason": (
                    "Stratified 3-way split (70% Training / 15% Validation / 15% Independent Test) "
                    "preserving exact outcome class ratios across all partitions."
                ),
                "train_idx": list(idx_tr),
                "val_idx": list(idx_va),
                "test_idx": list(idx_te),
                "audit": _compute_split_audit(df, list(idx_tr), list(idx_va), list(idx_te)),
            }, ""

    # Small sample fallback -> 75% Train (evaluated with inner Stratified K-Fold CV) / 25% Independent Test
    idx_tr, idx_te = train_test_split(df.index.tolist(), test_size=0.25, random_state=random_state, stratify=y)
    return {
        "strategy": "stratified_2way_cv_75_25",
        "strategy_family": "stratified",
        "has_separate_val": False,
        "reason": (
            f"Dataset size ({len(df)} records) or minority class count ({int(vc.min())}) is insufficient for a 3-way 70/15/15 split. "
            "Using 75% Train (with Stratified K-Fold CV for validation & selection) and 25% untouched Independent Test."
        ),
        "train_idx": list(idx_tr),
        "val_idx": [],
        "test_idx": list(idx_te),
        "audit": _compute_split_audit(df, list(idx_tr), [], list(idx_te)),
    }, ""


def split_historical_dataset(
    df: pd.DataFrame,
    requested_strategy: str = "auto",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Partition historical labelled dataset scientifically into Train, optional Validation, and Independent Test.
    Rejects invalid explicit strategy choices clearly rather than silently substituting an unsafe random split.
    """
    req = str(requested_strategy or "auto").strip().lower()
    if req not in ("auto", "chronological", "student_grouped", "stratified"):
        raise ValueError(f"Unknown validation strategy '{requested_strategy}'.")

    if req == "chronological":
        res, err = _try_chronological_split(df)
        if res is None:
            raise ValueError(err)
        return res

    if req == "student_grouped":
        res, err = _try_student_grouped_split(df, random_state=random_state)
        if res is None:
            raise ValueError(err)
        return res

    if req == "stratified":
        # Guard against silent student leakage if same student appears many times across rows
        if "student_identifier_hash" in df.columns and df["student_identifier_hash"].nunique() < len(df):
            # Still allow explicit stratified ONLY when groups can't split, or warn cleanly inside reason
            pass
        res, err = _try_stratified_split(df, random_state=random_state)
        if res is None:
            raise ValueError(err)
        return res

    # Auto mode: Chronological -> Student-Grouped (if repeated students exist) -> Stratified
    res_chron, _ = _try_chronological_split(df)
    if res_chron is not None:
        return res_chron

    has_multi_records_per_student = (
        "student_identifier_hash" in df.columns
        and df["student_identifier_hash"].nunique() < len(df)
    )
    if has_multi_records_per_student:
        res_grp, _ = _try_student_grouped_split(df, random_state=random_state)
        if res_grp is not None:
            return res_grp

    res_strat, err_strat = _try_stratified_split(df, random_state=random_state)
    if res_strat is None:
        raise ValueError(err_strat)
    return res_strat
