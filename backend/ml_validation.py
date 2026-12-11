import hashlib
import io
import json
import math
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.security import anonymize_student_code, is_legacy_16bit_student_code

STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-/.]{1,63}$")

CLASS_LABELS = ["At Risk", "Average", "Good"]

DEFAULT_MARK_SCALES: dict[str, float] = {
    "internal_1_max": 28.0,
    "internal_2_max": 42.0,
    "assignment_max": 10.0,
    "quiz_max": 10.0,
    "practical_max": 50.0,
    "final_max": 100.0,
}

# Predictive features strictly before final examination (student_id & final_marks excluded)
HISTORICAL_PREDICTIVE_FEATURES: list[str] = [
    "attendance",
    "internal_1",
    "internal_2",
    "assignment_marks",
    "quiz_marks",
    "practical_marks",
    "previous_performance",
    "previous_backlogs",
]

CONTEXT_ORGANIZATIONAL_COLUMNS: list[str] = [
    "academic_year",
    "academic_session",
    "department",
    "semester",
    "subject",
]

LEAKAGE_COLUMN_KEYWORDS: tuple[str, ...] = (
    "predicted_category",
    "predicted_final_marks",
    "ml_category",
    "prediction_probabilities",
    "overall_score",
    "main_reason",
    "recovery_plan",
    "model_version",
    "post_exam",
    "future_grade",
    "future_marks",
    "target_leak",
    "leakage",
)

SYNTHETIC_ID_PREFIXES: tuple[str, ...] = (
    "DEMO-SYNTH",
    "SYNTH-",
    "SYNTH_",
    "MOCK-",
    "FAKE-",
    "TEST-SYNTH",
)

_SYNTH_SIGNATURE_CACHE: Optional[set[tuple[float, float, float, float, float, float]]] = None


def _get_synthetic_signature_tuples() -> set[tuple[float, float, float, float, float, float]]:
    """Precompute core feature tuples produced by the deterministic synthetic demo generator."""
    global _SYNTH_SIGNATURE_CACHE
    if _SYNTH_SIGNATURE_CACHE is None:
        demo_df = generate_synthetic_demo_historical_df(n_per_class=40)
        sigs: set[tuple[float, float, float, float, float, float]] = set()
        for _, r in demo_df.iterrows():
            sigs.add((
                round(float(r["Attendance"]), 1),
                round(float(r["Internal_1"]), 1),
                round(float(r["Internal_2"]), 1),
                round(float(r["Assignment"]), 1),
                round(float(r["Practical"]), 1),
                round(float(r["Final_Marks"]), 1),
            ))
        _SYNTH_SIGNATURE_CACHE = sigs
    return _SYNTH_SIGNATURE_CACHE


def detect_synthetic_dataset(
    raw_df: Optional[pd.DataFrame],
    file_name: str = "",
    col_map: Optional[dict[str, Optional[str]]] = None,
) -> dict[str, Any]:
    """
    Detect synthetic/demonstration datasets using content-based signals first
    (Student ID markers, explicit metadata tags, and deterministic generator signatures)
    rather than relying solely on filenames.
    """
    content_reasons: list[str] = []
    filename_reasons: list[str] = []

    if raw_df is not None and not raw_df.empty:
        cmap = col_map if col_map is not None else detect_historical_column_mapping(list(raw_df.columns))

        # 1. Student_ID content marker patterns
        sid_col = cmap.get("student_id")
        if sid_col and sid_col in raw_df.columns:
            sids = raw_df[sid_col].dropna().astype(str).str.strip().str.upper()
            matched_prefixes = [pref for pref in SYNTHETIC_ID_PREFIXES if sids.str.startswith(pref).any()]
            if matched_prefixes:
                content_reasons.append(f"Student IDs carry synthetic/demo prefix ({', '.join(matched_prefixes)})")

        # 2. Explicit synthetic/source metadata columns inside the tabular file
        cols_lower = {str(c).strip().lower(): c for c in raw_df.columns}
        for meta_key in ("source_type", "dataset_source", "is_synthetic", "synthetic", "synthetic_flag", "data_origin"):
            if meta_key in cols_lower:
                vals = raw_df[cols_lower[meta_key]].dropna().astype(str).str.strip().str.lower()
                if vals.isin(["synthetic", "synthetic_demo", "demo", "mock", "fake", "generated", "true", "1", "yes"]).any():
                    content_reasons.append(f"Column '{cols_lower[meta_key]}' marks rows as synthetic/demo")

        # 3. Structural row-fingerprint check against deterministic demo generator (catches renamed + re-ID'd copies)
        needed = ("attendance", "internal_1", "internal_2", "assignment_marks", "practical_marks", "final_marks")
        if all(cmap.get(k) and cmap[k] in raw_df.columns for k in needed) and len(raw_df) >= 10:
            sigs = _get_synthetic_signature_tuples()
            match_cnt = 0
            sample_n = min(len(raw_df), 120)
            for _, r in raw_df.head(sample_n).iterrows():
                try:
                    tup = (
                        round(float(r[cmap["attendance"]]), 1),
                        round(float(r[cmap["internal_1"]]), 1),
                        round(float(r[cmap["internal_2"]]), 1),
                        round(float(r[cmap["assignment_marks"]]), 1),
                        round(float(r[cmap["practical_marks"]]), 1),
                        round(float(r[cmap["final_marks"]]), 1),
                    )
                    if tup in sigs:
                        match_cnt += 1
                except Exception:
                    continue
            if match_cnt >= 5 and (match_cnt / max(1, sample_n)) >= 0.30:
                content_reasons.append(
                    f"Content fingerprint matches synthetic demo generator ({match_cnt}/{sample_n} sampled rows)"
                )

    fname_l = str(file_name or "").strip().lower()
    if any(tok in fname_l for tok in ("synthetic", "demo_hist", "demo-hist", "mock_data", "_demo_", "demo_90")):
        filename_reasons.append(f"Filename '{file_name}' contains demonstration/synthetic token")

    reasons = content_reasons + filename_reasons
    return {
        "is_synthetic": bool(reasons),
        "content_detected": bool(content_reasons),
        "filename_detected": bool(filename_reasons),
        "reasons": reasons,
    }

HISTORICAL_TEMPLATE_COLUMNS: list[str] = [
    "Student_ID",
    "Academic_Year",
    "Academic_Session",
    "Department",
    "Semester",
    "Subject",
    "Attendance",
    "Internal_1",
    "Internal_2",
    "Assignment",
    "Quiz_Marks",
    "Practical",
    "Previous_Performance",
    "Previous_Backlogs",
    "Final_Marks",
    "Performance_Label",
]

CURRENT_PREDICTION_TEMPLATE_COLUMNS: list[str] = [
    "Student_ID",
    "Attendance",
    "Internal_1",
    "Internal_2",
    "Assignment",
    "Quiz_Marks",
    "Practical",
    "Previous_Performance",
    "Previous_Backlogs",
]


def _is_blank(val: Any) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except TypeError:
        pass
    return str(val).strip() == ""


def _parse_float(val: Any, strip_percent: bool = False) -> tuple[Optional[float], Optional[str]]:
    if _is_blank(val):
        return None, "Missing value"
    if isinstance(val, bool):
        return None, f"Boolean value '{val}' provided instead of number"
    s = str(val).strip()
    if strip_percent and s.endswith("%"):
        s = s[:-1].strip()
    try:
        num = float(s)
    except (TypeError, ValueError):
        return None, f"Non-numeric value '{val}'"
    if not math.isfinite(num):
        return None, f"Non-finite value '{val}'"
    return num, None


def _parse_int(val: Any) -> tuple[Optional[int], Optional[str]]:
    num, err = _parse_float(val, strip_percent=False)
    if err:
        return None, err
    if abs(num - round(num)) > 1e-6:
        return None, f"Expected whole integer, got '{val}'"
    return int(round(num)), None


def normalize_performance_label(raw: Any) -> Optional[str]:
    if _is_blank(raw):
        return None
    s = re.sub(r"[-_]+", " ", str(raw).strip().lower())
    s = re.sub(r"\s+", " ", s)
    if s in ("good", "high", "strong"):
        return "Good"
    if s in ("average", "avg", "moderate", "medium"):
        return "Average"
    if s in ("at risk", "atrisk", "risk", "weak", "low"):
        return "At Risk"
    return None


def derive_performance_label_from_policy(
    final_marks: float,
    attendance: float,
    thresholds: Optional[dict] = None,
    final_max: float = 100.0,
) -> str:
    """Derive canonical label from institutional thresholds without fabricating marks."""
    t = thresholds or {}
    good_att = float(t.get("good_att", 75.0))
    good_score = float(t.get("good_score", 75.0))
    risk_att = float(t.get("risk_att", 60.0))
    risk_score = float(t.get("risk_score", 50.0))

    denom = float(final_max) if float(final_max) > 0 else 100.0
    final_pct = (float(final_marks) / denom) * 100.0
    att = float(attendance)

    if final_pct < risk_score or att < risk_att:
        return "At Risk"
    if final_pct >= good_score and att >= good_att:
        return "Good"
    return "Average"


def normalize_scale_config(scale_config: Optional[dict] = None) -> dict[str, float]:
    out = dict(DEFAULT_MARK_SCALES)
    if scale_config:
        for k in DEFAULT_MARK_SCALES:
            if k in scale_config and scale_config[k] is not None:
                val = float(scale_config[k])
                if not math.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Mark scale '{k}' must be > 0 (got {val}).")
                out[k] = round(val, 2)
    return out


def read_uploaded_tabular_file(
    file_name: str,
    file_bytes: bytes,
    max_mb: float = 15.0,
) -> pd.DataFrame:
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    size_mb = len(file_bytes) / (1024.0 * 1024.0)
    if size_mb > max_mb:
        raise ValueError(f"Uploaded file size ({size_mb:.1f} MB) exceeds {max_mb:.0f} MB limit.")
    lower = str(file_name or "").strip().lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_bytes))
    elif lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")
    if df.empty or len(df.columns) == 0:
        raise ValueError("Uploaded dataset contains no tabular rows or columns.")
    return df


def compute_file_hash(file_bytes: Optional[bytes] = None, df: Optional[pd.DataFrame] = None) -> str:
    if file_bytes:
        return hashlib.sha256(file_bytes).hexdigest()
    if df is not None:
        payload = df.fillna("__NA__").to_csv(index=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    return hashlib.sha256(b"").hexdigest()


def compute_record_row_hash(
    anon_sid: str,
    department_name: str,
    semester: str,
    subject_name: str,
    attendance: float,
    internal_1: float,
    internal_2: float,
    assignment_marks: float,
    quiz_marks: Optional[float],
    practical_marks: float,
    final_marks: Optional[float],
    performance_label: str,
) -> str:
    key = "|".join([
        str(anon_sid or "").strip().upper(),
        str(department_name or "").strip().upper(),
        str(semester or "").strip().upper(),
        str(subject_name or "").strip().upper(),
        f"{float(attendance):.2f}",
        f"{float(internal_1):.2f}",
        f"{float(internal_2):.2f}",
        f"{float(assignment_marks):.2f}",
        "" if quiz_marks is None else f"{float(quiz_marks):.2f}",
        f"{float(practical_marks):.2f}",
        "" if final_marks is None else f"{float(final_marks):.2f}",
        str(performance_label or "").strip(),
    ])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def detect_historical_column_mapping(columns: list) -> dict[str, Optional[str]]:
    """Map uploaded CSV/XLSX headers cleanly without folding quiz into assignment."""
    cols_lower = {str(c).strip().lower(): str(c) for c in columns}

    def match_any(patterns: list[str], exclude: tuple[str, ...] = ()) -> Optional[str]:
        for p in patterns:
            for cl, orig in cols_lower.items():
                if p in cl and not any(ex in cl for ex in exclude):
                    return orig
        return None

    return {
        "student_id": match_any(
            ["student_id", "student id", "student_code", "enrollment", "roll", "reg", "id"],
            exclude=("college_id", "class_id", "subject_id", "session_id", "department_id", "dataset_id"),
        ),
        "academic_year": match_any(["academic_year", "academic year", "batch_year", "year"]),
        "academic_session": match_any(["academic_session", "academic session", "session"]),
        "department": match_any(["department_name", "department", "dept"]),
        "semester": match_any(["semester", "sem"]),
        "subject": match_any(["subject_name", "subject_code", "subject"]),
        "attendance": match_any(
            ["attendance %", "attendance", "overall att", "att %"],
            exclude=("viva", "based on", "marks", "score", "bonus"),
        ),
        "internal_1": match_any(["internal_1", "internal 1", "internal test 1", "mst-i", "mst 1", "mid sem 1"]),
        "internal_2": match_any(["internal_2", "internal 2", "internal test 2", "mst-ii", "mst 2", "mid sem 2"]),
        "assignment_marks": match_any(["assignment_marks", "assignment marks", "assignment", "assn"], exclude=("term work", "quiz")),
        "quiz_marks": match_any(["quiz_marks", "quiz marks", "quiz", "mcq"]),
        "practical_marks": match_any(["practical_marks", "practical marks", "practical", "termwork", "term work", "viva"]),
        "previous_performance": match_any(["previous_performance", "previous performance", "prev_cgpa", "prev_marks", "previous exam"]),
        "previous_backlogs": match_any(["previous_backlogs", "previous backlogs", "backlogs", "backlog"]),
        "final_marks": match_any(
            ["final_marks", "final marks", "final_exam_marks", "final_exam", "final exam", "exam_marks", "end_sem_marks"],
            exclude=("previous", "attendance", "internal", "practical", "assignment", "quiz", "predicted"),
        ),
        "performance_label": match_any(
            ["performance_label", "performance label", "final_label", "actual_label", "target_label", "label", "category"],
            exclude=("predicted", "ml_category"),
        ),
    }


def detect_leakage_columns(columns: list, col_map: Optional[dict] = None) -> list[str]:
    """Identify post-exam or prediction-output leakage columns inside training files."""
    mapped_targets = set()
    if col_map:
        for k in ("final_marks", "performance_label"):
            if col_map.get(k):
                mapped_targets.add(str(col_map[k]).strip().lower())

    leakage_cols = []
    for raw_c in columns:
        cname = str(raw_c).strip()
        cl = cname.lower()
        if cl in mapped_targets:
            continue
        if any(kw in cl for kw in LEAKAGE_COLUMN_KEYWORDS):
            leakage_cols.append(cname)
        elif ("exam_marks" in cl or "end_sem" in cl) and cl not in mapped_targets:
            leakage_cols.append(cname)
    return leakage_cols


def compute_historical_eda(
    valid_df: pd.DataFrame,
    raw_df: Optional[pd.DataFrame] = None,
    duplicate_count: int = 0,
    failed_count: int = 0,
    col_map: Optional[dict] = None,
) -> dict[str, Any]:
    """Compute structured EDA statistics, missingness, class balance, outliers & correlations."""
    total_rows = int(len(raw_df)) if raw_df is not None else int(len(valid_df))
    if valid_df.empty:
        return {
            "total_rows": total_rows,
            "valid_rows": 0,
            "failed_rows": int(failed_count),
            "duplicate_rows": int(duplicate_count),
            "class_counts": {},
            "class_percentages": {},
            "imbalance_ratio": None,
            "is_imbalanced": False,
            "missing_summary": {},
            "numeric_summary": [],
            "correlation_columns": [],
            "correlation_matrix": [],
            "feature_completeness_pct": 0.0,
        }

    # Missingness on raw source columns if available, else valid_df predictive features
    missing_summary: dict[str, dict[str, Any]] = {}
    if raw_df is not None and not raw_df.empty:
        for c in raw_df.columns:
            miss_cnt = int(raw_df[c].isna().sum() + (raw_df[c].astype(str).str.strip() == "").sum())
            # Subtract pure NaNs double-counted via astype(str)=="nan"
            pure_na = int(raw_df[c].isna().sum())
            blank_str = int((~raw_df[c].isna() & (raw_df[c].astype(str).str.strip() == "")).sum())
            miss_cnt = pure_na + blank_str
            missing_summary[str(c)] = {
                "missing_count": miss_cnt,
                "missing_pct": round((miss_cnt / max(len(raw_df), 1)) * 100.0, 2),
            }
    else:
        for c in HISTORICAL_PREDICTIVE_FEATURES:
            if c in valid_df.columns:
                miss_cnt = int(valid_df[c].isna().sum())
                missing_summary[c] = {
                    "missing_count": miss_cnt,
                    "missing_pct": round((miss_cnt / max(len(valid_df), 1)) * 100.0, 2),
                }

    # Class distribution
    vc = valid_df["performance_label"].value_counts().to_dict()
    class_counts = {lbl: int(vc.get(lbl, 0)) for lbl in CLASS_LABELS}
    n_valid = len(valid_df)
    class_percentages = {lbl: round((cnt / max(n_valid, 1)) * 100.0, 2) for lbl, cnt in class_counts.items()}
    non_zero_counts = [cnt for cnt in class_counts.values() if cnt > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 2)
        if len(non_zero_counts) >= 2 and min(non_zero_counts) > 0
        else None
    )
    is_imbalanced = bool(
        len(non_zero_counts) < len(CLASS_LABELS)
        or (imbalance_ratio is not None and imbalance_ratio > 2.5)
        or any(0 < pct < 15.0 for pct in class_percentages.values())
    )

    # Numeric feature distributions & IQR outliers
    num_cols_present = [
        c for c in HISTORICAL_PREDICTIVE_FEATURES + ["final_marks"]
        if c in valid_df.columns and valid_df[c].notna().any()
    ]
    numeric_summary: list[dict[str, Any]] = []
    present_ratio_accum = 0.0
    for c in HISTORICAL_PREDICTIVE_FEATURES:
        if c in valid_df.columns:
            present_ratio_accum += float(valid_df[c].notna().mean())

    for c in num_cols_present:
        s = pd.to_numeric(valid_df[c], errors="coerce").dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_b = q1 - 1.5 * iqr
        upper_b = q3 + 1.5 * iqr
        outliers = int(((s < lower_b) | (s > upper_b)).sum()) if iqr > 0 else 0
        numeric_summary.append({
            "feature": c,
            "count": int(len(s)),
            "missing_count": int(len(valid_df) - len(s)),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 2),
            "min": round(float(s.min()), 2),
            "q1": round(q1, 2),
            "median": round(float(s.median()), 2),
            "q3": round(q3, 2),
            "max": round(float(s.max()), 2),
            "outliers_iqr": outliers,
        })

    # Correlation matrix on non-constant numerical columns
    corr_candidates = [
        c for c in num_cols_present
        if valid_df[c].dropna().nunique() > 1
    ]
    corr_cols: list[str] = []
    corr_matrix: list[list[float]] = []
    if len(corr_candidates) >= 2:
        corr_df = valid_df[corr_candidates].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
        corr_cols = list(corr_df.columns)
        corr_matrix = [[round(float(v), 3) for v in row] for row in corr_df.values]

    completeness = round((present_ratio_accum / len(HISTORICAL_PREDICTIVE_FEATURES)) * 100.0, 2)

    return {
        "total_rows": total_rows,
        "valid_rows": int(n_valid),
        "failed_rows": int(failed_count),
        "duplicate_rows": int(duplicate_count),
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "imbalance_ratio": imbalance_ratio,
        "is_imbalanced": is_imbalanced,
        "missing_summary": missing_summary,
        "numeric_summary": numeric_summary,
        "correlation_columns": corr_cols,
        "correlation_matrix": corr_matrix,
        "feature_completeness_pct": completeness,
    }


def validate_historical_dataset(
    raw_df: pd.DataFrame,
    col_map: Optional[dict[str, Optional[str]]] = None,
    thresholds: Optional[dict] = None,
    scale_config: Optional[dict] = None,
    expected_context: Optional[dict[str, str]] = None,
    existing_row_hashes: Optional[set[str]] = None,
    existing_file_hashes: Optional[set[str]] = None,
    file_hash: Optional[str] = None,
    file_name: str = "",
) -> dict[str, Any]:
    """
    Validate historical labelled dataset without synthesizing fake Final_Marks.
    Separates blocking validation errors from non-blocking warnings and computes EDA.
    """
    if raw_df is None or raw_df.empty:
        return {
            "is_valid": False,
            "validation_status": "failed",
            "ready_for_training": False,
            "blocking_errors": ["Uploaded historical dataset is empty."],
            "warnings": [],
            "leakage_columns": [],
            "errors_df": pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"]),
            "valid_df": pd.DataFrame(),
            "eda": compute_historical_eda(pd.DataFrame()),
            "scale_config": normalize_scale_config(scale_config),
            "col_map": col_map or {},
            "file_hash": file_hash or "",
            "is_synthetic_detected": False,
            "synthetic_content_detected": False,
            "synthetic_reasons": [],
        }

    scales = normalize_scale_config(scale_config)
    cmap = dict(col_map) if col_map is not None else detect_historical_column_mapping(list(raw_df.columns))
    synth_info = detect_synthetic_dataset(raw_df, file_name=file_name, col_map=cmap)
    blocking_errors: list[str] = []
    warnings: list[str] = []

    req_cols = [
        ("student_id", "Student ID"),
        ("attendance", "Attendance (%)"),
        ("internal_1", f"Internal 1 (0–{scales['internal_1_max']:g})"),
        ("internal_2", f"Internal 2 (0–{scales['internal_2_max']:g})"),
        ("assignment_marks", f"Assignment Marks (0–{scales['assignment_max']:g})"),
        ("practical_marks", f"Practical Marks (0–{scales['practical_max']:g})"),
    ]
    missing_req = [label for k, label in req_cols if not cmap.get(k)]
    if missing_req:
        blocking_errors.append("Missing required column mapping(s): " + ", ".join(missing_req))

    if not cmap.get("performance_label") and not cmap.get("final_marks"):
        blocking_errors.append("Historical training dataset requires 'Performance_Label' and/or genuine numerical 'Final_Marks'.")

    # Separate internal_1 & internal_2 check
    if cmap.get("internal_1") and cmap.get("internal_2") and cmap["internal_1"] == cmap["internal_2"]:
        blocking_errors.append("Internal 1 and Internal 2 must map to separate columns rather than the same column.")

    if cmap.get("assignment_marks") and cmap.get("quiz_marks") and cmap["assignment_marks"] == cmap["quiz_marks"]:
        blocking_errors.append("Assignment and Quiz_Marks must remain separate columns rather than merging into one.")

    leakage_cols = detect_leakage_columns(list(raw_df.columns), cmap)
    if leakage_cols:
        blocking_errors.append(
            "Target-leakage / post-prediction column(s) detected in training dataset: "
            + ", ".join(leakage_cols)
            + ". Remove predicted or post-exam outputs before uploading historical training data."
        )

    f_hash = file_hash or compute_file_hash(df=raw_df)
    if existing_file_hashes and f_hash in existing_file_hashes:
        warnings.append("Exact file content hash already exists in your training dataset registry (duplicate dataset upload).")

    if blocking_errors:
        return {
            "is_valid": False,
            "validation_status": "failed",
            "ready_for_training": False,
            "blocking_errors": blocking_errors,
            "warnings": warnings,
            "leakage_columns": leakage_cols,
            "errors_df": pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"]),
            "valid_df": pd.DataFrame(),
            "eda": compute_historical_eda(pd.DataFrame(), raw_df=raw_df),
            "scale_config": scales,
            "col_map": cmap,
            "file_hash": f_hash,
            "is_synthetic_detected": bool(synth_info["is_synthetic"]),
            "synthetic_content_detected": bool(synth_info["content_detected"]),
            "synthetic_reasons": list(synth_info["reasons"]),
        }

    exp_ctx = expected_context or {}
    exp_dept = str(exp_ctx.get("department_name") or "").strip()
    exp_dept_code = str(exp_ctx.get("department_code") or "").strip()
    exp_sess = str(exp_ctx.get("academic_session") or "").strip()
    exp_subj = str(exp_ctx.get("subject_name") or "").strip()
    exp_subj_code = str(exp_ctx.get("subject_code") or "").strip()
    exp_sem = str(exp_ctx.get("semester") or "").strip()
    exp_year = str(exp_ctx.get("academic_year") or "").strip()

    numeric_specs = [
        ("attendance", "Attendance (%)", 0.0, 100.0, True, True),
        ("internal_1", "Internal 1", 0.0, scales["internal_1_max"], True, False),
        ("internal_2", "Internal 2", 0.0, scales["internal_2_max"], True, False),
        ("assignment_marks", "Assignment", 0.0, scales["assignment_max"], True, False),
        ("quiz_marks", "Quiz Marks", 0.0, scales["quiz_max"], False, False),
        ("practical_marks", "Practical", 0.0, scales["practical_max"], True, False),
        ("previous_performance", "Previous Performance", 0.0, 100.0, False, True),
        ("final_marks", "Final Marks", 0.0, scales["final_max"], False, False),
    ]

    valid_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    seen_row_keys: dict[str, int] = {}
    seen_anon_to_raw: dict[str, str] = {}
    duplicate_count = 0
    collision_count = 0
    existing_overlap_count = 0
    missing_final_marks_count = 0
    defaulted_backlogs_count = 0

    for row_idx, (_, row) in enumerate(raw_df.iterrows(), start=2):
        row_errors: list[tuple[str, str]] = []
        raw_sid = "" if _is_blank(row.get(cmap["student_id"])) else str(row.get(cmap["student_id"])).strip()
        if not raw_sid or not STUDENT_ID_PATTERN.match(raw_sid) or not any(ch.isalnum() for ch in raw_sid):
            row_errors.append(("Invalid Student ID", f"'{raw_sid}' is missing or invalid"))
            anon_sid = ""
        elif is_legacy_16bit_student_code(raw_sid):
            row_errors.append((
                "Legacy 16-Bit ID Rejected",
                f"Legacy collision-prone pseudonymous code '{raw_sid}' cannot be uploaded into new cohorts. "
                "Provide the original institutional Student ID or modern 128-bit pseudonymous code to prevent identity merges.",
            ))
            anon_sid = ""
        else:
            anon_sid = anonymize_student_code(raw_sid)
            if anon_sid in seen_anon_to_raw and seen_anon_to_raw[anon_sid] != raw_sid:
                collision_count += 1
                row_errors.append((
                    "Anonymization Collision",
                    f"Pseudonymous code '{anon_sid}' collided between distinct Student IDs "
                    f"'{seen_anon_to_raw[anon_sid]}' and '{raw_sid}'. Refusing to merge different students.",
                ))
            else:
                seen_anon_to_raw[anon_sid] = raw_sid

        # Context columns (for organization/verification, never forced as model features blindly)
        r_year = str(row.get(cmap["academic_year"])).strip() if cmap.get("academic_year") and not _is_blank(row.get(cmap["academic_year"])) else exp_year
        r_sess = str(row.get(cmap["academic_session"])).strip() if cmap.get("academic_session") and not _is_blank(row.get(cmap["academic_session"])) else exp_sess
        r_dept = str(row.get(cmap["department"])).strip() if cmap.get("department") and not _is_blank(row.get(cmap["department"])) else exp_dept
        r_sem = str(row.get(cmap["semester"])).strip() if cmap.get("semester") and not _is_blank(row.get(cmap["semester"])) else exp_sem
        r_subj = str(row.get(cmap["subject"])).strip() if cmap.get(cmap["subject"]) and not _is_blank(row.get(cmap["subject"])) else exp_subj

        if exp_dept and r_dept:
            match_dept = (exp_dept.lower() in r_dept.lower()) or (r_dept.lower() in exp_dept.lower())
            match_dcode = bool(exp_dept_code) and (exp_dept_code.lower() in r_dept.lower() or r_dept.lower() in exp_dept_code.lower())
            if not (match_dept or match_dcode):
                row_errors.append(("Scope Mismatch", f"Row department '{r_dept}' conflicts with assigned scope '{exp_dept}'"))
        if exp_subj and r_subj:
            match_sub = (exp_subj.lower() in r_subj.lower()) or (r_subj.lower() in exp_subj.lower())
            match_code = bool(exp_subj_code) and (exp_subj_code.lower() in r_subj.lower() or r_subj.lower() in exp_subj_code.lower())
            if not (match_sub or match_code):
                row_errors.append(("Scope Mismatch", f"Row subject '{r_subj}' conflicts with selected scope '{exp_subj}'"))

        # Deduplication key: student + semester + subject + session inside file
        dedup_key = f"{anon_sid}|{r_sess.upper()}|{r_sem.upper()}|{r_subj.upper()}"
        if anon_sid:
            if dedup_key in seen_row_keys:
                duplicate_count += 1
                row_errors.append(("Duplicate Record", f"Duplicate record for student '{raw_sid}' in same session/semester/subject (first row {seen_row_keys[dedup_key]})"))
            else:
                seen_row_keys[dedup_key] = row_idx

        parsed: dict[str, Optional[float]] = {}
        for key, label, min_v, max_v, required, pct_flag in numeric_specs:
            src_col = cmap.get(key)
            if not src_col:
                parsed[key] = None
                continue
            raw_val = row.get(src_col)
            if _is_blank(raw_val):
                if required:
                    row_errors.append(("Missing Value", f"Missing required value in '{label}'"))
                parsed[key] = None
                continue
            num, parse_err = _parse_float(raw_val, strip_percent=pct_flag)
            if parse_err:
                row_errors.append(("Incorrect Data Type", f"{label}: {parse_err}"))
                parsed[key] = None
            elif num < min_v or num > max_v:
                cat = "Attendance Out of Range" if key == "attendance" else "Invalid Marks"
                row_errors.append((cat, f"{label} ({num:g}) outside configured scale {min_v:g}–{max_v:g}"))
                parsed[key] = None
            else:
                parsed[key] = round(float(num), 2)

        prev_backlogs = 0
        if cmap.get("previous_backlogs") and not _is_blank(row.get(cmap["previous_backlogs"])):
            bk_val, bk_err = _parse_int(row.get(cmap["previous_backlogs"]))
            if bk_err:
                row_errors.append(("Incorrect Data Type", f"Previous Backlogs: {bk_err}"))
            elif bk_val < 0 or bk_val > 20:
                row_errors.append(("Invalid Marks", f"Previous Backlogs ({bk_val}) outside valid range 0–20"))
            else:
                prev_backlogs = bk_val
        else:
            defaulted_backlogs_count += 1

        # Target verification without fabricating Final_Marks
        fin_val = parsed.get("final_marks")
        provided_label_raw = row.get(cmap["performance_label"]) if cmap.get("performance_label") else None
        provided_label = normalize_performance_label(provided_label_raw) if not _is_blank(provided_label_raw) else None
        if not _is_blank(provided_label_raw) and provided_label is None:
            row_errors.append(("Invalid Target Label", f"Invalid Performance_Label '{provided_label_raw}' (expected Good, Average, or At Risk)"))

        resolved_label: Optional[str] = None
        if fin_val is not None and parsed.get("attendance") is not None:
            policy_label = derive_performance_label_from_policy(
                fin_val, float(parsed["attendance"]), thresholds=thresholds, final_max=scales["final_max"]
            )
            if provided_label is not None and provided_label != policy_label:
                row_errors.append((
                    "Conflicting Target Label",
                    f"Provided label '{provided_label}' conflicts with threshold rule outcome '{policy_label}' "
                    f"(Final_Marks={fin_val:g}/{scales['final_max']:g}, Attendance={parsed['attendance']:g}%)."
                ))
            else:
                resolved_label = provided_label or policy_label
        elif provided_label is not None:
            resolved_label = provided_label
            missing_final_marks_count += 1
        elif fin_val is None and not row_errors:
            row_errors.append(("Missing Target", "Both Final_Marks and Performance_Label are blank for this row."))

        if row_errors:
            for issue_cat, msg in row_errors:
                error_rows.append({
                    "row_number": row_idx,
                    "student_id": raw_sid or "(Blank)",
                    "issue_category": issue_cat,
                    "error_details": msg,
                })
            continue

        r_hash = compute_record_row_hash(
            anon_sid=anon_sid,
            department_name=r_dept,
            semester=r_sem,
            subject_name=r_subj,
            attendance=float(parsed["attendance"]),
            internal_1=float(parsed["internal_1"]),
            internal_2=float(parsed["internal_2"]),
            assignment_marks=float(parsed["assignment_marks"]),
            quiz_marks=parsed.get("quiz_marks"),
            practical_marks=float(parsed["practical_marks"]),
            final_marks=fin_val,
            performance_label=str(resolved_label),
        )
        if existing_row_hashes and r_hash in existing_row_hashes:
            existing_overlap_count += 1

        valid_rows.append({
            "student_identifier_hash": anon_sid,
            "academic_year": r_year,
            "academic_session": r_sess,
            "department_name": r_dept,
            "semester": r_sem,
            "subject_name": r_subj,
            "attendance": float(parsed["attendance"]),
            "internal_1": float(parsed["internal_1"]),
            "internal_2": float(parsed["internal_2"]),
            "assignment_marks": float(parsed["assignment_marks"]),
            "quiz_marks": parsed.get("quiz_marks"),
            "practical_marks": float(parsed["practical_marks"]),
            "previous_performance": parsed.get("previous_performance"),
            "previous_backlogs": int(prev_backlogs),
            "final_marks": fin_val,
            "performance_label": str(resolved_label),
            "row_hash": r_hash,
        })

    errors_df = pd.DataFrame(error_rows) if error_rows else pd.DataFrame(
        columns=["row_number", "student_id", "issue_category", "error_details"]
    )
    valid_df = pd.DataFrame(valid_rows)
    failed_row_count = int(errors_df["row_number"].nunique()) if not errors_df.empty else 0

    if not errors_df.empty:
        blocking_errors.append(f"{failed_row_count} row(s) failed schema/range/target-consistency validation.")

    eda = compute_historical_eda(
        valid_df,
        raw_df=raw_df,
        duplicate_count=duplicate_count,
        failed_count=failed_row_count,
        col_map=cmap,
    )

    ready_for_training = False
    if valid_df.empty:
        blocking_errors.append("Zero valid rows remain after validation.")
    else:
        non_zero_classes = [c for c in eda["class_counts"].values() if c > 0]
        if len(non_zero_classes) < 2:
            blocking_errors.append("Dataset must contain at least 2 distinct performance classes before training.")
        elif min(non_zero_classes) < 3:
            blocking_errors.append(f"Minimum class count is {min(non_zero_classes)} (< 3 required for stratified cross-validation).")
        elif len(valid_df) < 15:
            blocking_errors.append(f"Only {len(valid_df)} valid rows found (minimum 15 required to initiate training).")
        else:
            ready_for_training = len(blocking_errors) == 0

        if len(valid_df) < 60:
            warnings.append(
                f"Sample sufficiency notice: {len(valid_df)} valid rows (< 60 recommended). "
                "Smaller datasets increase overfitting risk and cross-validation variance."
            )
        if eda["is_imbalanced"]:
            warnings.append(
                f"Class imbalance detected (distribution={eda['class_counts']}, ratio={eda['imbalance_ratio']}). "
                "Stratified CV and balanced class weights / sampling strategies are recommended in Phase G3."
            )
        if not cmap.get("quiz_marks"):
            warnings.append("Optional 'Quiz_Marks' column absent; kept distinct from Assignment (imputed/masked during preprocessing).")
        if not cmap.get("previous_performance") or valid_df["previous_performance"].isna().mean() > 0:
            miss_pp = round(float(valid_df["previous_performance"].isna().mean() * 100.0), 1)
            if miss_pp > 0:
                warnings.append(f"'Previous_Performance' missing in {miss_pp}% of rows (median imputation will be applied inside CV folds).")
        if defaulted_backlogs_count > 0:
            warnings.append(f"'Previous_Backlogs' blank/absent in {defaulted_backlogs_count} row(s); defaulted cleanly to 0.")
        if missing_final_marks_count > 0:
            warnings.append(
                f"{missing_final_marks_count} classification row(s) have Performance_Label without numerical Final_Marks "
                "(preserved as NULL; regression training skipped when numeric Final_Marks are insufficient)."
            )
        if existing_overlap_count > 0:
            warnings.append(f"{existing_overlap_count} row(s) match previously stored historical record hashes for your institution.")
        if synth_info["is_synthetic"]:
            warnings.append(
                "Synthetic/Demonstration dataset markers detected ("
                + "; ".join(synth_info["reasons"])
                + "). Models trained on this dataset are blocked from production activation."
            )

    status = "failed" if blocking_errors else ("passed_with_warnings" if warnings else "passed")
    return {
        "is_valid": len(blocking_errors) == 0 and not valid_df.empty,
        "validation_status": status,
        "ready_for_training": ready_for_training,
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "leakage_columns": leakage_cols,
        "errors_df": errors_df,
        "valid_df": valid_df,
        "eda": eda,
        "scale_config": scales,
        "col_map": cmap,
        "file_hash": f_hash,
        "is_synthetic_detected": bool(synth_info["is_synthetic"]),
        "synthetic_content_detected": bool(synth_info["content_detected"]),
        "synthetic_reasons": list(synth_info["reasons"]),
    }


def generate_historical_template_df() -> pd.DataFrame:
    """Clean downloadable template showing exact column contract for historical labelled uploads."""
    return pd.DataFrame([
        {
            "Student_ID": "HIST-2025-001",
            "Academic_Year": "2024-25",
            "Academic_Session": "2024-2025",
            "Department": "CSE",
            "Semester": "5th",
            "Subject": "Machine Learning",
            "Attendance": 90.0,
            "Internal_1": 24.0,
            "Internal_2": 36.0,
            "Assignment": 9.0,
            "Quiz_Marks": 8.5,
            "Practical": 45.0,
            "Previous_Performance": 82.0,
            "Previous_Backlogs": 0,
            "Final_Marks": 85.0,
            "Performance_Label": "Good",
        },
        {
            "Student_ID": "HIST-2025-002",
            "Academic_Year": "2024-25",
            "Academic_Session": "2024-2025",
            "Department": "CSE",
            "Semester": "5th",
            "Subject": "Machine Learning",
            "Attendance": 74.0,
            "Internal_1": 17.0,
            "Internal_2": 26.0,
            "Assignment": 7.0,
            "Quiz_Marks": 6.5,
            "Practical": 34.0,
            "Previous_Performance": 64.0,
            "Previous_Backlogs": 1,
            "Final_Marks": 64.0,
            "Performance_Label": "Average",
        },
        {
            "Student_ID": "HIST-2025-003",
            "Academic_Year": "2024-25",
            "Academic_Session": "2024-2025",
            "Department": "CSE",
            "Semester": "5th",
            "Subject": "Machine Learning",
            "Attendance": 50.0,
            "Internal_1": 9.0,
            "Internal_2": 14.0,
            "Assignment": 4.0,
            "Quiz_Marks": 3.5,
            "Practical": 20.0,
            "Previous_Performance": 44.0,
            "Previous_Backlogs": 2,
            "Final_Marks": 39.0,
            "Performance_Label": "At Risk",
        },
        {
            "Student_ID": "HIST-2025-004",
            "Academic_Year": "2024-25",
            "Academic_Session": "2024-2025",
            "Department": "CSE",
            "Semester": "5th",
            "Subject": "Machine Learning",
            "Attendance": 84.0,
            "Internal_1": 21.0,
            "Internal_2": 32.0,
            "Assignment": 8.0,
            "Quiz_Marks": 8.0,
            "Practical": 41.0,
            "Previous_Performance": 76.0,
            "Previous_Backlogs": 0,
            "Final_Marks": 78.0,
            "Performance_Label": "Good",
        },
    ])


def generate_current_prediction_template_df() -> pd.DataFrame:
    """Clean template for unlabelled pre-exam class prediction uploads (no Final_Marks/Performance_Label)."""
    return pd.DataFrame([
        {
            "Student_ID": "CUR-2026-001",
            "Attendance": 88.0,
            "Internal_1": 23.0,
            "Internal_2": 35.0,
            "Assignment": 8.5,
            "Quiz_Marks": 8.0,
            "Practical": 43.0,
            "Previous_Performance": 79.0,
            "Previous_Backlogs": 0,
        },
        {
            "Student_ID": "CUR-2026-002",
            "Attendance": 54.0,
            "Internal_1": 10.0,
            "Internal_2": 15.0,
            "Assignment": 4.5,
            "Quiz_Marks": 4.0,
            "Practical": 21.0,
            "Previous_Performance": 46.0,
            "Previous_Backlogs": 2,
        },
    ])


def generate_synthetic_demo_historical_df(
    n_per_class: int = 40,
    seed: int = 2026,
    department: str = "CSE",
    subject: str = "Machine Learning",
    semester: str = "5th",
    academic_year: str = "2024-25",
    academic_session: str = "2024-2025",
) -> pd.DataFrame:
    """
    Generate a clearly labelled SYNTHETIC DEMONSTRATION historical dataset.
    Must never be presented as real institutional accuracy or production ground truth.
    """
    rng = np.random.RandomState(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_per_class):
        att_g = round(float(np.clip(rng.normal(89.0, 4.0), 76.0, 99.0)), 1)
        i1_g = round(float(np.clip(rng.normal(24.0, 2.0), 18.0, 28.0)), 1)
        i2_g = round(float(np.clip(rng.normal(35.5, 2.8), 27.0, 42.0)), 1)
        as_g = round(float(np.clip(rng.normal(8.8, 0.7), 7.0, 10.0)), 1)
        qz_g = round(float(np.clip(rng.normal(8.5, 0.9), 6.5, 10.0)), 1)
        pr_g = round(float(np.clip(rng.normal(44.0, 3.0), 36.0, 50.0)), 1)
        pp_g = None if i % 6 == 0 else round(float(np.clip(rng.normal(82.0, 4.5), 70.0, 95.0)), 1)
        fin_g = round(float(np.clip(rng.normal(84.0, 4.5), 75.5, 96.0)), 1)
        rows.append({
            "Student_ID": f"DEMO-SYNTH-G-{i + 1:03d}",
            "Academic_Year": academic_year,
            "Academic_Session": academic_session,
            "Department": department,
            "Semester": semester,
            "Subject": subject,
            "Attendance": att_g,
            "Internal_1": i1_g,
            "Internal_2": i2_g,
            "Assignment": as_g,
            "Quiz_Marks": qz_g,
            "Practical": pr_g,
            "Previous_Performance": pp_g,
            "Previous_Backlogs": 0,
            "Final_Marks": fin_g,
            "Performance_Label": "Good",
        })

        att_a = round(float(np.clip(rng.normal(73.0, 4.5), 62.0, 86.0)), 1)
        i1_a = round(float(np.clip(rng.normal(16.5, 2.2), 11.0, 22.0)), 1)
        i2_a = round(float(np.clip(rng.normal(25.0, 3.0), 17.0, 32.0)), 1)
        as_a = round(float(np.clip(rng.normal(6.6, 0.9), 4.5, 8.5)), 1)
        qz_a = round(float(np.clip(rng.normal(6.3, 1.0), 4.0, 8.5)), 1)
        pr_a = round(float(np.clip(rng.normal(33.0, 3.5), 24.0, 42.0)), 1)
        pp_a = None if i % 5 == 0 else round(float(np.clip(rng.normal(63.0, 5.0), 52.0, 74.0)), 1)
        fin_a = round(float(np.clip(rng.normal(62.5, 4.8), 51.0, 74.0)), 1)
        rows.append({
            "Student_ID": f"DEMO-SYNTH-A-{i + 1:03d}",
            "Academic_Year": academic_year,
            "Academic_Session": academic_session,
            "Department": department,
            "Semester": semester,
            "Subject": subject,
            "Attendance": att_a,
            "Internal_1": i1_a,
            "Internal_2": i2_a,
            "Assignment": as_a,
            "Quiz_Marks": qz_a,
            "Practical": pr_a,
            "Previous_Performance": pp_a,
            "Previous_Backlogs": int(i % 2),
            "Final_Marks": fin_a,
            "Performance_Label": "Average",
        })

        att_r = round(float(np.clip(rng.normal(49.0, 6.0), 32.0, 59.0)), 1)
        i1_r = round(float(np.clip(rng.normal(8.5, 2.2), 3.0, 14.0)), 1)
        i2_r = round(float(np.clip(rng.normal(13.0, 3.0), 5.0, 20.0)), 1)
        as_r = round(float(np.clip(rng.normal(4.0, 1.0), 1.0, 6.5)), 1)
        qz_r = round(float(np.clip(rng.normal(3.5, 1.0), 1.0, 6.0)), 1)
        pr_r = round(float(np.clip(rng.normal(18.5, 4.0), 8.0, 28.0)), 1)
        pp_r = None if i % 4 == 0 else round(float(np.clip(rng.normal(42.0, 5.0), 28.0, 52.0)), 1)
        fin_r = round(float(np.clip(rng.normal(37.0, 5.0), 20.0, 48.0)), 1)
        rows.append({
            "Student_ID": f"DEMO-SYNTH-R-{i + 1:03d}",
            "Academic_Year": academic_year,
            "Academic_Session": academic_session,
            "Department": department,
            "Semester": semester,
            "Subject": subject,
            "Attendance": att_r,
            "Internal_1": i1_r,
            "Internal_2": i2_r,
            "Assignment": as_r,
            "Quiz_Marks": qz_r,
            "Practical": pr_r,
            "Previous_Performance": pp_r,
            "Previous_Backlogs": int(1 + (i % 3)),
            "Final_Marks": fin_r,
            "Performance_Label": "At Risk",
        })
    return pd.DataFrame(rows)


def _df_to_export_bytes(df: pd.DataFrame, fmt: str = "csv", sheet_name: str = "Template") -> bytes:
    if str(fmt).strip().lower() == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def get_historical_training_template_bytes(fmt: str = "csv") -> bytes:
    return _df_to_export_bytes(generate_historical_template_df(), fmt=fmt, sheet_name="Historical_Training")


def get_current_prediction_template_bytes(fmt: str = "csv") -> bytes:
    return _df_to_export_bytes(generate_current_prediction_template_df(), fmt=fmt, sheet_name="Current_Prediction")


def get_synthetic_demo_historical_bytes(fmt: str = "csv", n_per_class: int = 40) -> bytes:
    df = generate_synthetic_demo_historical_df(n_per_class=n_per_class)
    return _df_to_export_bytes(df, fmt=fmt, sheet_name="Synthetic_Demo_Only")
