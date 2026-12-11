from dataclasses import dataclass
import hashlib
import hmac
import re
from typing import Any, Callable, Iterable, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session
from werkzeug.security import check_password_hash, generate_password_hash
from config import get_anonymization_secret
from backend.models import (
    AuditLog,
    ClassGroup,
    College,
    Course,
    Department,
    FacultyAssignment,
    Subject,
    User,
    utcnow_str,
)


SINGLE_COLLEGE_MODE = True
ACTIVE_COLLEGE_ROLES = ("college_admin", "hod", "faculty")
VALID_ROLES = ("college_admin", "hod", "faculty", "super_admin")
ADMIN_ROLES = ("college_admin", "admin", "principal")


@dataclass(frozen=True)
class AuthContext:
    user_id: int
    username: str
    role: str
    college_id: Optional[int]
    name: str = ""
    email: Optional[str] = None
    department_id: Optional[int] = None
    session_version: Optional[int] = None


def normalize_role(role: str) -> str:
    r = str(role or "").strip().lower()
    if r in ("admin", "principal"):
        return "college_admin"
    return r


def hash_password(raw_password: str) -> str:
    return generate_password_hash(raw_password)


def verify_password(password_hash: str, raw_password: str) -> bool:
    return check_password_hash(password_hash, raw_password)


ANON_RETAINED_HEX_CHARS = 32  # 128 bits = 32 hex chars -> total code length 34 (<= VARCHAR(64))
_NEW_ANON_CODE_RE = re.compile(r"^S-[0-9A-F]{32}$")
_LEGACY_ANON_CODE_RE = re.compile(r"^S-(?:[0-9A-F]{4}(?:-[A-Z0-9]+)?|\d{3,4})$")


class AnonymizationCollisionError(ValueError):
    """Raised when two distinct raw student identifiers map to the same pseudonymous code."""


def is_legacy_16bit_student_code(student_id: str) -> bool:
    """Return True if identifier matches collision-prone legacy 16-bit S-XXXX / S-XXXX-XXXX format."""
    clean = str(student_id or "").strip()
    if not clean or clean == "S-0000" or _NEW_ANON_CODE_RE.match(clean.upper()):
        return False
    return bool(_LEGACY_ANON_CODE_RE.match(clean))


def is_anonymized_student_code(student_id: str) -> bool:
    """Return True if value already conforms to 128-bit S-<32HEX> or legacy persisted S-XXXX/S-000 format."""
    clean = str(student_id or "").strip()
    if not clean:
        return False
    if clean == "S-0000" or _NEW_ANON_CODE_RE.match(clean.upper()):
        return True
    return bool(_LEGACY_ANON_CODE_RE.match(clean))


def anonymize_student_code(
    student_id: str,
    secret_key: Optional[bytes | str] = None,
    db_url: Optional[str] = None,
) -> str:
    """
    Deterministically anonymize raw student identifiers using keyed HMAC-SHA-256
    with 128 retained bits (`S-<32HEX>`). Preserves existing 128-bit and legacy persisted
    `S-XXXX` pseudonymous codes idempotently without exposing or altering raw IDs.
    """
    clean = str(student_id or "").strip()
    if not clean:
        return "S-0000"
    if clean == "S-0000" or _NEW_ANON_CODE_RE.match(clean.upper()):
        return clean.upper()
    if _LEGACY_ANON_CODE_RE.match(clean):
        return clean

    if secret_key is not None:
        key_bytes = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    else:
        key_bytes = get_anonymization_secret(db_url=db_url)

    digest = hmac.new(key_bytes, clean.encode("utf-8"), hashlib.sha256).hexdigest()[:ANON_RETAINED_HEX_CHARS].upper()
    return f"S-{digest}"


def detect_anonymization_collisions(
    raw_ids: Iterable[str],
    secret_key: Optional[bytes | str] = None,
    anonymizer: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """
    Verify whether any two distinct normalized raw student identifiers map to the same
    pseudonymous identifier, preventing silent student merging.
    """
    fn = anonymizer if anonymizer is not None else (lambda sid: anonymize_student_code(sid, secret_key=secret_key))
    anon_to_raws: dict[str, list[str]] = {}
    collisions: list[dict[str, Any]] = []
    seen_collisions: set[tuple[str, str, str]] = set()

    for raw in raw_ids:
        clean_raw = str(raw or "").strip()
        if not clean_raw:
            continue
        anon = fn(clean_raw)
        prior = anon_to_raws.get(anon)
        if prior is None:
            anon_to_raws[anon] = [clean_raw]
        elif clean_raw not in prior:
            first_raw = prior[0]
            prior.append(clean_raw)
            ckey = (anon, first_raw, clean_raw)
            if ckey not in seen_collisions:
                seen_collisions.add(ckey)
                collisions.append({
                    "anonymized_code": anon,
                    "first_raw_id": first_raw,
                    "colliding_raw_id": clean_raw,
                })

    return {
        "has_collisions": len(collisions) > 0,
        "collision_count": len(collisions),
        "collisions": collisions,
        "anon_to_raws": anon_to_raws,
    }


def ensure_no_anonymization_collisions(
    raw_ids: Iterable[str],
    secret_key: Optional[bytes | str] = None,
    anonymizer: Optional[Callable[[str], str]] = None,
) -> dict[str, Any]:
    """Raise AnonymizationCollisionError if distinct student identifiers share an anonymized ID."""
    res = detect_anonymization_collisions(raw_ids, secret_key=secret_key, anonymizer=anonymizer)
    if res["has_collisions"]:
        first = res["collisions"][0]
        raise AnonymizationCollisionError(
            f"Anonymization collision detected for code '{first['anonymized_code']}': "
            f"distinct identifiers '{first['first_raw_id']}' and '{first['colliding_raw_id']}' resolved identically. "
            "Refusing to merge different students."
        )
    return res


def verify_auth_context(session: Session, auth_ctx: AuthContext) -> User:
    """
    Never trust caller-supplied college_id, user_id, or role blindly.
    Always verify against the live User and College records in the database.
    """
    if auth_ctx is None or not auth_ctx.user_id:
        raise PermissionError("Authentication required.")

    db_user = session.get(User, int(auth_ctx.user_id))
    if db_user is None:
        raise PermissionError("Authenticated user account no longer exists.")
    if db_user.status != "active":
        raise PermissionError("This user account is deactivated.")
    if auth_ctx.session_version is not None and int(getattr(db_user, "session_version", 1) or 1) != int(auth_ctx.session_version):
        raise PermissionError("Session invalidated after password reset or account update. Please sign in again.")

    expected_role = normalize_role(db_user.role)
    claimed_role = normalize_role(auth_ctx.role)
    if expected_role != claimed_role:
        raise PermissionError("Role mismatch detected against authenticated account.")

    if expected_role != "super_admin":
        if db_user.college_id is None:
            raise PermissionError("Account is not linked to any college.")
        if auth_ctx.college_id is not None and int(auth_ctx.college_id) != int(db_user.college_id):
            raise PermissionError("Cross-college tenant spoofing blocked.")
        college = session.get(College, int(db_user.college_id))
        if college is None or college.status != "active":
            raise PermissionError("Associated college is inactive or not approved.")

    if expected_role == "hod":
        if db_user.department_id is None:
            raise PermissionError("HOD account is not assigned to any department.")
        if auth_ctx.department_id is not None and int(auth_ctx.department_id) != int(db_user.department_id):
            raise PermissionError("Cross-department spoofing blocked.")
        dept = session.get(Department, int(db_user.department_id))
        if dept is None or int(dept.college_id) != int(db_user.college_id) or getattr(dept, "status", "active") != "active":
            raise PermissionError("Assigned HOD department is inactive or missing.")

    return db_user


def require_roles(db_user: User, allowed_roles: Iterable[str]):
    user_role = normalize_role(db_user.role)
    allowed_norm = {normalize_role(r) for r in allowed_roles}
    if user_role not in allowed_norm:
        raise PermissionError(f"Access denied for role '{user_role}'.")


def enforce_college_scope(db_user: User, target_college_id: int) -> int:
    user_role = normalize_role(db_user.role)
    if user_role == "super_admin":
        return int(target_college_id)
    if db_user.college_id is None or int(db_user.college_id) != int(target_college_id):
        raise PermissionError("Access denied: record belongs to a different college.")
    return int(db_user.college_id)


def enforce_department_scope(session: Session, db_user: User, target_department_id: int) -> int:
    role = normalize_role(db_user.role)
    if role == "college_admin":
        dept = session.get(Department, int(target_department_id))
        if dept is None or int(dept.college_id) != int(db_user.college_id):
            raise PermissionError("Target department does not belong to your college.")
        return int(target_department_id)
    if role == "hod":
        if db_user.department_id is None or int(db_user.department_id) != int(target_department_id):
            raise PermissionError("Access denied: record belongs to a different department.")
        return int(db_user.department_id)
    raise PermissionError("Department-level access requires Principal or HOD role.")


def enforce_faculty_assignment(
    session: Session,
    db_user: User,
    class_id: int,
    subject_id: int,
):
    """
    - Principal (college_admin): college-wide access.
    - HOD: access limited to classes & subjects belonging to their assigned department_id.
    - Faculty: explicit FacultyAssignment required for (class_id, subject_id).
    """
    role = normalize_role(db_user.role)
    if role == "college_admin":
        return
    if role == "hod":
        if db_user.department_id is None:
            raise PermissionError("HOD account is not assigned to a department.")
        cls = session.get(ClassGroup, int(class_id))
        subj = session.get(Subject, int(subject_id))
        if cls is None or subj is None:
            raise PermissionError("Class or Subject not found.")
        cls_course = session.get(Course, int(cls.course_id))
        subj_course = session.get(Course, int(subj.course_id))
        if (
            int(cls.college_id) != int(db_user.college_id)
            or int(subj.college_id) != int(db_user.college_id)
            or cls_course is None
            or subj_course is None
            or int(cls_course.department_id) != int(db_user.department_id)
            or int(subj_course.department_id) != int(db_user.department_id)
        ):
            raise PermissionError("Access denied: class/subject belongs to a different department.")
        return
    if role != "faculty":
        raise PermissionError("Only Principal, assigned HOD, or assigned Faculty can access class records.")

    stmt = select(FacultyAssignment).where(
        FacultyAssignment.college_id == int(db_user.college_id),
        FacultyAssignment.faculty_id == int(db_user.user_id),
        FacultyAssignment.class_id == int(class_id),
        FacultyAssignment.subject_id == int(subject_id),
    )
    if session.execute(stmt).scalar_one_or_none() is None:
        raise PermissionError("Access denied: you are not assigned to this class and subject.")


def log_audit(
    session: Session,
    user_id: Optional[int],
    college_id: Optional[int],
    action: str,
    details: str = "",
):
    session.add(
        AuditLog(
            user_id=user_id,
            college_id=college_id,
            action=action[:120],
            details=details,
            timestamp=utcnow_str(),
        )
    )
