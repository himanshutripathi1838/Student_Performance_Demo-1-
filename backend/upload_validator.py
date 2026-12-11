import io
import math
import re
from typing import Optional
import pandas as pd
from sqlalchemy import select
from backend.db import get_session
from backend.models import ClassGroup, College, Student, Subject
from backend.security import (
    AuthContext,
    anonymize_student_code,
    enforce_college_scope,
    enforce_faculty_assignment,
    is_legacy_16bit_student_code,
    normalize_role,
    require_roles,
    verify_auth_context,
)

STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-/.]{1,63}$")

REQUIRED_FIELDS = [
    ("student_id", "Student ID / Enrollment"),
    ("attendance", "Attendance (%)"),
    ("internal_1", "Internal Test 1 (out of 28)"),
    ("internal_2", "Internal Test 2 (out of 42)"),
    ("assignment", "Assignment (out of 10)"),
    ("practical", "Practical / Viva (out of 50)"),
]

CANONICAL_SAMPLE_COLUMNS = [
    "Student_ID",
    "Attendance",
    "Internal_1",
    "Internal_2",
    "Assignment",
    "Practical",
    "Previous_Performance",
    "Previous_Backlogs",
]


def generate_sample_template_df() -> pd.DataFrame:
    """Create a clearly labelled illustrative sample template for faculty CSV/Excel uploads."""
    return pd.DataFrame([
        {
            "Student_ID": "SAMPLE-001",
            "Attendance": 86.0,
            "Internal_1": 24.0,
            "Internal_2": 36.0,
            "Assignment": 9.0,
            "Practical": 44.0,
            "Previous_Performance": 78.5,
            "Previous_Backlogs": 0,
        },
        {
            "Student_ID": "SAMPLE-002",
            "Attendance": 70.0,
            "Internal_1": 16.0,
            "Internal_2": 25.0,
            "Assignment": 7.0,
            "Practical": 34.0,
            "Previous_Performance": 61.0,
            "Previous_Backlogs": 0,
        },
        {
            "Student_ID": "SAMPLE-003",
            "Attendance": 52.0,
            "Internal_1": 9.0,
            "Internal_2": 15.0,
            "Assignment": 4.0,
            "Practical": 20.0,
            "Previous_Performance": 44.0,
            "Previous_Backlogs": 2,
        },
    ])


def get_sample_template_bytes(fmt: str = "csv") -> bytes:
    df = generate_sample_template_df()
    if fmt.lower() == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Class_Upload_Template")
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def get_attendance_template_bytes(fmt: str = "csv") -> bytes:
    df = pd.DataFrame([
        {"Student_ID": "SAMPLE-001", "Attendance": 88.5, "Status": "Present"},
        {"Student_ID": "SAMPLE-002", "Attendance": 72.0, "Status": "Present"},
        {"Student_ID": "SAMPLE-003", "Attendance": 54.0, "Status": "Absent"},
    ])
    if fmt.lower() == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance_Import_Template")
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def get_actual_outcome_template_bytes(fmt: str = "csv") -> bytes:
    """Downloadable template for recording verified post-examination final outcomes (Actual vs Predicted)."""
    df = pd.DataFrame([
        {"Student_ID": "SAMPLE-001", "Final_Marks": 84.0, "Performance_Label": "Good", "Target_Exam_Date": "2026-05-15"},
        {"Student_ID": "SAMPLE-002", "Final_Marks": 62.5, "Performance_Label": "Average", "Target_Exam_Date": "2026-05-15"},
        {"Student_ID": "SAMPLE-003", "Final_Marks": 36.0, "Performance_Label": "At Risk", "Target_Exam_Date": "2026-05-15"},
    ])
    if fmt.lower() == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Actual_Outcomes_Template")
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def get_student_enrollment_template_bytes(fmt: str = "csv") -> bytes:
    """Downloadable template for student roster / enrollment import."""
    df = pd.DataFrame([
        {"Student_ID": "0191CS260001", "Student_Name": "Sample Student A", "Email": "student.a@sistecr.ac.in", "Admission_Year": 2026},
        {"Student_ID": "0191CS260002", "Student_Name": "Sample Student B", "Email": "student.b@sistecr.ac.in", "Admission_Year": 2026},
    ])
    if fmt.lower() == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Enrollment_Template")
        return buf.getvalue()
    return df.to_csv(index=False).encode("utf-8")


def detect_column_mapping(columns: list) -> dict:
    """Heuristically map uploaded CSV/Excel columns to canonical platform fields."""
    cols_lower = {str(c).strip().lower(): c for c in columns}

    def match_any(patterns, exclude=()):
        for p in patterns:
            for cl, orig in cols_lower.items():
                if p in cl and not any(ex in cl for ex in exclude):
                    return orig
        return None

    return {
        "student_id": match_any(["student_id", "student id", "student_code", "enrollment", "roll", "reg", "id"], exclude=("college_id", "class_id", "subject_id")),
        "student_name": match_any(["student_name", "student name", "full name", "name"], exclude=("subject", "class", "college", "course", "department")),
        "attendance": match_any(["attendance %", "attendance", "normalise", "overall att", "att %"], exclude=("viva", "based on", "marks", "score", "bonus")),
        "internal_1": match_any(["internal_1", "internal 1", "internal test 1", "mst-i", "mst 1", "mid sem"]),
        "internal_2": match_any(["internal_2", "internal 2", "internal test 2", "mst-ii", "mst 2"]),
        "assignment": match_any(["assignment", "assn"], exclude=("term work",)),
        "quiz": match_any(["quiz_marks", "quiz marks", "quiz", "mcq"]),
        "practical": match_any(["practical", "termwork", "term work", "viva"]),
        "previous_performance": match_any(["previous_performance", "previous performance", "prev_cgpa", "prev_marks", "previous exam"]),
        "previous_backlogs": match_any(["previous_backlogs", "previous backlogs", "backlogs", "backlog"]),
        "exam_marks": match_any(["exam_marks", "final_exam", "final exam", "final_marks", "final marks", "exam marks"], exclude=("previous", "attendance", "internal", "practical", "assignment")),
        "sheet_class": match_any(["class_name", "class", "section"]),
        "sheet_subject": match_any(["subject_name", "subject_code", "subject"]),
        "sheet_college": match_any(["college_code", "college_name", "college"]),
    }


def _is_blank(val) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except TypeError:
        pass
    return str(val).strip() == ""


def _parse_strict_float(val, strip_percent: bool = False) -> tuple[Optional[float], Optional[str]]:
    if _is_blank(val):
        return None, "Missing value"
    if isinstance(val, bool):
        return None, f"Incorrect data type (boolean '{val}' instead of number)"
    s = str(val).strip()
    if strip_percent and s.endswith("%"):
        s = s[:-1].strip()
    try:
        num = float(s)
    except (TypeError, ValueError):
        return None, f"Incorrect data type (got '{val}')"
    if not math.isfinite(num):
        return None, f"Invalid numeric value ('{val}')"
    return num, None


def _parse_strict_int(val) -> tuple[Optional[int], Optional[str]]:
    num, err = _parse_strict_float(val, strip_percent=False)
    if err:
        return None, err
    if abs(num - round(num)) > 1e-6:
        return None, f"Expected whole integer, got '{val}'"
    return int(round(num)), None


def validate_and_prepare_records(
    raw_df: pd.DataFrame,
    col_map: dict,
    classify_fn,
    auth_ctx: Optional[AuthContext] = None,
    expected_college_id: Optional[int] = None,
    expected_class_id: Optional[int] = None,
    expected_subject_id: Optional[int] = None,
    expected_class_name: Optional[str] = None,
    expected_subject_name: Optional[str] = None,
    expected_subject_code: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict:
    """
    Strictly validate an uploaded CSV/Excel DataFrame without silently dropping or overwriting failed rows.
    """
    authorization_errors: list[str] = []
    inactive_student_codes: set[str] = set()
    target_college_code = ""
    target_college_name = ""

    # 1. Verify authentication, college scope, and faculty assignment when auth_ctx is supplied
    if auth_ctx is not None:
        try:
            with get_session(db_url) as session:
                actor = verify_auth_context(session, auth_ctx)
                require_roles(actor, ["college_admin", "faculty"])
                cid = int(actor.college_id)
                if expected_college_id is not None:
                    enforce_college_scope(actor, int(expected_college_id))
                col_obj = session.get(College, cid)
                if col_obj:
                    target_college_code = col_obj.college_code.strip().lower()
                    target_college_name = col_obj.college_name.strip().lower()

                if expected_class_id is not None and expected_subject_id is not None:
                    cg = session.get(ClassGroup, int(expected_class_id))
                    subj = session.get(Subject, int(expected_subject_id))
                    if not cg or not subj:
                        authorization_errors.append("Selected class or subject does not exist.")
                    else:
                        enforce_college_scope(actor, cg.college_id)
                        enforce_college_scope(actor, subj.college_id)
                        if normalize_role(actor.role) == "faculty":
                            enforce_faculty_assignment(session, actor, cg.class_id, subj.subject_id)
                        expected_class_name = expected_class_name or cg.class_name
                        expected_subject_name = expected_subject_name or subj.subject_name
                        expected_subject_code = expected_subject_code or subj.subject_code

                        inactive_rows = session.execute(
                            select(Student.student_code).where(
                                Student.college_id == cid,
                                Student.class_id == cg.class_id,
                                Student.status != "active",
                            )
                        ).scalars().all()
                        inactive_student_codes = {str(x) for x in inactive_rows}
        except PermissionError as exc:
            authorization_errors.append(str(exc))

    # 2. Check required columns
    missing_req = [label for key, label in REQUIRED_FIELDS if not col_map.get(key)]
    if raw_df is None or raw_df.empty:
        return {
            "is_valid": False,
            "missing_required_columns": missing_req or ["Uploaded sheet has 0 rows"],
            "authorization_errors": authorization_errors,
            "valid_df": pd.DataFrame(),
            "errors_df": pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"]),
            "editable_raw_df": pd.DataFrame(),
            "stats": {"total_rows": 0, "valid_rows": 0, "failed_rows": 0, "duplicate_rows": 0},
        }

    if missing_req or authorization_errors:
        return {
            "is_valid": False,
            "missing_required_columns": missing_req,
            "authorization_errors": authorization_errors,
            "valid_df": pd.DataFrame(),
            "errors_df": pd.DataFrame(columns=["row_number", "student_id", "issue_category", "error_details"]),
            "editable_raw_df": raw_df.copy(),
            "stats": {"total_rows": len(raw_df), "valid_rows": 0, "failed_rows": len(raw_df), "duplicate_rows": 0},
        }

    # 3. Build editable normalized view for inline user correction
    editable_rows = []
    valid_records = []
    error_rows = []
    seen_raw: dict[str, int] = {}
    seen_anon: dict[str, int] = {}
    seen_anon_raw: dict[str, str] = {}
    duplicate_count = 0

    numeric_specs = [
        ("attendance", "Attendance", 0.0, 100.0, True, True),
        ("internal_1", "Internal 1", 0.0, 28.0, True, False),
        ("internal_2", "Internal 2", 0.0, 42.0, True, False),
        ("assignment", "Assignment", 0.0, 10.0, True, False),
        ("quiz", "Quiz", 0.0, 20.0, False, False),
        ("practical", "Practical", 0.0, 50.0, True, False),
        ("previous_performance", "Previous Performance", 0.0, 100.0, False, True),
        ("exam_marks", "Exam Marks", 0.0, 100.0, False, True),
    ]

    for row_idx, (_, row) in enumerate(raw_df.iterrows(), start=2):
        row_errors: list[tuple[str, str]] = []
        raw_sid_val = row.get(col_map["student_id"])
        raw_sid_str = "" if _is_blank(raw_sid_val) else str(raw_sid_val).strip()

        editable_entry = {
            "Student_ID": raw_sid_str,
            "Attendance": row.get(col_map["attendance"]),
            "Internal_1": row.get(col_map["internal_1"]),
            "Internal_2": row.get(col_map["internal_2"]),
            "Assignment": row.get(col_map["assignment"]),
            "Practical": row.get(col_map["practical"]),
        }
        if col_map.get("previous_performance"):
            editable_entry["Previous_Performance"] = row.get(col_map["previous_performance"])
        if col_map.get("previous_backlogs"):
            editable_entry["Previous_Backlogs"] = row.get(col_map["previous_backlogs"])
        editable_rows.append(editable_entry)

        # Check Student ID validity & duplicates
        anon_id = None
        if not raw_sid_str or not STUDENT_ID_PATTERN.match(raw_sid_str) or not any(ch.isalnum() for ch in raw_sid_str):
            row_errors.append(("Invalid Student ID", f"'{raw_sid_str}' is missing or not a valid ID format"))
        elif is_legacy_16bit_student_code(raw_sid_str):
            row_errors.append((
                "Legacy 16-Bit ID Rejected",
                f"Legacy 16-bit code '{raw_sid_str}' cannot be imported into new cohorts without original institutional ID to prevent silent identity merging.",
            ))
        else:
            norm_raw = raw_sid_str.upper()
            anon_id = anonymize_student_code(raw_sid_str)
            if norm_raw in seen_raw:
                duplicate_count += 1
                row_errors.append(("Duplicate Record", f"Duplicate Student ID '{raw_sid_str}' (first seen at row {seen_raw[norm_raw]})"))
            elif anon_id in seen_anon:
                if seen_anon_raw.get(anon_id) and seen_anon_raw[anon_id] != raw_sid_str:
                    row_errors.append((
                        "Anonymization Collision",
                        f"Anonymised ID collision '{anon_id}' between '{seen_anon_raw[anon_id]}' and '{raw_sid_str}' "
                        f"(first seen at row {seen_anon[anon_id]}). Refusing to merge distinct students.",
                    ))
                else:
                    duplicate_count += 1
                    row_errors.append(("Duplicate Record", f"Anonymised ID collision '{anon_id}' (first seen at row {seen_anon[anon_id]})"))
            else:
                seen_raw[norm_raw] = row_idx
                seen_anon[anon_id] = row_idx
                seen_anon_raw[anon_id] = raw_sid_str

            if anon_id in inactive_student_codes:
                row_errors.append(("Unauthorized Record", f"Student '{raw_sid_str}' ({anon_id}) is inactive in this class"))

        # Check optional sheet-level College / Class / Subject columns against selected target
        if col_map.get("sheet_college") and (target_college_code or target_college_name):
            scol = row.get(col_map["sheet_college"])
            if not _is_blank(scol):
                sv = str(scol).strip().lower()
                if sv not in (target_college_code, target_college_name):
                    row_errors.append(("Unauthorized Record", f"College value '{scol}' does not belong to authenticated college"))

        if col_map.get("sheet_class") and expected_class_name:
            scls = row.get(col_map["sheet_class"])
            if not _is_blank(scls):
                sv = str(scls).strip().lower()
                exp_c = expected_class_name.strip().lower()
                if sv != exp_c and exp_c not in sv and sv not in exp_c:
                    row_errors.append(("Class Mapping Mismatch", f"Sheet class '{scls}' does not match selected class '{expected_class_name}'"))

        if col_map.get("sheet_subject") and (expected_subject_name or expected_subject_code):
            ssub = row.get(col_map["sheet_subject"])
            if not _is_blank(ssub):
                sv = str(ssub).strip().lower()
                exp_sn = (expected_subject_name or "").strip().lower()
                exp_sc = (expected_subject_code or "").strip().lower()
                if sv not in (exp_sn, exp_sc) and (not exp_sn or exp_sn not in sv) and (not exp_sc or exp_sc not in sv):
                    row_errors.append(("Subject Mapping Mismatch", f"Sheet subject '{ssub}' does not match '{expected_subject_name}'"))

        # Numeric parsing & strict range checks
        parsed: dict[str, Optional[float]] = {}
        for key, label, min_v, max_v, required, pct_flag in numeric_specs:
            mapped_col = col_map.get(key)
            if not mapped_col:
                parsed[key] = None
                continue
            raw_v = row.get(mapped_col)
            if not required and _is_blank(raw_v):
                parsed[key] = None
                continue
            if required and _is_blank(raw_v):
                row_errors.append(("Missing Value", f"Missing required value in '{label}'"))
                parsed[key] = None
                continue
            num, parse_err = _parse_strict_float(raw_v, strip_percent=pct_flag)
            if parse_err:
                row_errors.append(("Incorrect Data Type", f"{label}: {parse_err}"))
                parsed[key] = None
            elif num < min_v or num > max_v:
                cat_err = "Attendance Out of Range" if key == "attendance" else "Invalid Marks"
                row_errors.append((cat_err, f"{label} ({num:g}) outside valid range {min_v:g}–{max_v:g}"))
                parsed[key] = None
            else:
                parsed[key] = num

        # Previous Backlogs (optional integer 0..20)
        prev_backlogs = 0
        if col_map.get("previous_backlogs"):
            raw_bk = row.get(col_map["previous_backlogs"])
            if not _is_blank(raw_bk):
                bk_int, bk_err = _parse_strict_int(raw_bk)
                if bk_err:
                    row_errors.append(("Incorrect Data Type", f"Previous Backlogs: {bk_err}"))
                elif bk_int < 0 or bk_int > 20:
                    row_errors.append(("Invalid Marks", f"Previous Backlogs ({bk_int}) outside valid range 0–20"))
                else:
                    prev_backlogs = bk_int

        if row_errors:
            for issue_cat, msg in row_errors:
                error_rows.append({
                    "row_number": row_idx,
                    "student_id": raw_sid_str or "(Blank)",
                    "issue_category": issue_cat,
                    "error_details": msg,
                })
            continue

        att = float(parsed["attendance"])
        i1 = float(parsed["internal_1"])
        i2 = float(parsed["internal_2"])
        asn = float(parsed["assignment"])
        prac = float(parsed["practical"])
        prev_perf = float(parsed["previous_performance"]) if parsed["previous_performance"] is not None else None

        avg_mst_20 = ((i1 + i2) / 70.0) * 20.0
        cont_pct = ((avg_mst_20 + asn + prac) / 80.0) * 100.0
        exam = float(parsed["exam_marks"]) if parsed["exam_marks"] is not None else cont_pct

        cat, ovr, reason, recovery = classify_fn(att, i1, i2, asn, prac, exam, college_id=expected_college_id)
        valid_records.append({
            "student_id": anon_id,
            "attendance": round(att, 1),
            "internal_1": round(i1, 1),
            "internal_2": round(i2, 1),
            "assignment": round(asn, 1),
            "quiz": round(float(parsed["quiz"]), 1) if parsed.get("quiz") is not None else None,
            "practical": round(prac, 1),
            "previous_performance": round(prev_perf, 1) if prev_perf is not None else None,
            "previous_backlogs": prev_backlogs,
            "exam_marks": round(exam, 1),
            "overall_score": ovr,
            "category": cat,
            "main_reason": reason,
            "recovery_plan": recovery,
        })

    errors_df = pd.DataFrame(error_rows) if error_rows else pd.DataFrame(
        columns=["row_number", "student_id", "issue_category", "error_details"]
    )
    valid_df = pd.DataFrame(valid_records)
    editable_df = pd.DataFrame(editable_rows)
    total_rows = len(raw_df)
    failed_row_count = len(errors_df["row_number"].unique()) if not errors_df.empty else 0

    return {
        "is_valid": len(missing_req) == 0 and len(authorization_errors) == 0 and errors_df.empty and not valid_df.empty,
        "missing_required_columns": missing_req,
        "authorization_errors": authorization_errors,
        "valid_df": valid_df,
        "errors_df": errors_df,
        "editable_raw_df": editable_df,
        "stats": {
            "total_rows": total_rows,
            "valid_rows": len(valid_df),
            "failed_rows": failed_row_count,
            "duplicate_rows": duplicate_count,
        },
    }
