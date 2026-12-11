import base64
from datetime import datetime
import hashlib
import hmac
import json
import re
import secrets
import string
import time
from typing import Optional
import config
import pandas as pd
from sqlalchemy import case, func, select
from backend.db import get_engine, get_session
from backend.migrations import ensure_default_college_settings
from backend.models import (
    AcademicCalendarEvent,
    AcademicRecord,
    AcademicSession,
    AttendanceLog,
    AuditLog,
    ClassGroup,
    College,
    CollegeSetting,
    Course,
    Department,
    ExamPolicy,
    FacultyAssignment,
    Intervention,
    MLModelRegistry,
    MarksLog,
    Prediction,
    SemesterConfig,
    Student,
    Subject,
    Upload,
    User,
    utcnow_str,
)
from backend.security import (
    AuthContext,
    SINGLE_COLLEGE_MODE,
    anonymize_student_code,
    enforce_college_scope,
    enforce_department_scope,
    enforce_faculty_assignment,
    hash_password,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
    verify_password,
)


def generate_temporary_password(length: int = 12) -> str:
    """Generate a cryptographically random temporary credential string without logging it."""
    upper = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    lower = "abcdefghijkmnopqrstuvwxyz"
    digits = "23456789"
    special = "@#%!=+?"
    pool = upper + lower + digits + special
    chars = [
        secrets.choice(upper),
        secrets.choice(lower),
        secrets.choice(digits),
        secrets.choice(special),
    ]
    for _ in range(max(8, int(length)) - 4):
        chars.append(secrets.choice(pool))
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def _user_to_dict(
    u: User,
    college_name: str | None = None,
    department_name: str | None = None,
) -> dict:
    db_role = normalize_role(u.role)
    # Preserve 'admin' UI role alias for Principal / College Admin backwards compatibility
    ui_role = "admin" if db_role == "college_admin" else db_role
    return {
        "id": u.user_id,
        "user_id": u.user_id,
        "college_id": u.college_id,
        "college_name": college_name,
        "department_id": u.department_id,
        "department_name": department_name,
        "username": u.username,
        "full_name": u.name,
        "name": u.name,
        "email": u.email,
        "employee_id": getattr(u, "employee_id", None) or "",
        "designation": getattr(u, "designation", None) or "",
        "must_change_password": bool(getattr(u, "must_change_password", False)),
        "session_version": int(getattr(u, "session_version", 1) or 1),
        "created_at": getattr(u, "created_at", "") or "",
        "role": ui_role,
        "db_role": db_role,
        "status": u.status,
    }


def auth_context_from_user_dict(user_dict: dict | None) -> AuthContext | None:
    if not user_dict:
        return None
    uid = user_dict.get("user_id") or user_dict.get("id")
    if not uid:
        return None
    role = user_dict.get("db_role") or user_dict.get("role", "")
    dept_raw = user_dict.get("department_id")
    sv_raw = user_dict.get("session_version")
    return AuthContext(
        user_id=int(uid),
        username=str(user_dict.get("username", "")),
        role=normalize_role(role),
        college_id=int(user_dict["college_id"]) if user_dict.get("college_id") is not None else None,
        name=str(user_dict.get("full_name") or user_dict.get("name") or ""),
        email=user_dict.get("email"),
        department_id=int(dept_raw) if dept_raw is not None else None,
        session_version=int(sv_raw) if sv_raw is not None else None,
    )


def is_session_still_valid(auth_ctx: AuthContext | None, db_url: str | None = None) -> tuple[bool, str | None]:
    """Validate that the active UI session has not been invalidated by password reset or deactivation."""
    if auth_ctx is None:
        return False, "Authentication required."
    try:
        with get_session(db_url) as session:
            verify_auth_context(session, auth_ctx)
        return True, None
    except Exception as exc:
        return False, str(exc)


def create_signed_session_token(user_dict: dict, ttl_seconds: int = 43200) -> str:
    """Create a short-lived HMAC-SHA256 signed session token bound to user_id and session_version."""
    uid = int(user_dict.get("user_id") or user_dict.get("id") or 0)
    sv = int(user_dict.get("session_version", 1) or 1)
    payload_obj = {"uid": uid, "sv": sv, "exp": int(time.time()) + max(60, int(ttl_seconds))}
    payload_b = base64.urlsafe_b64encode(json.dumps(payload_obj, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(config.get_auth_secret().encode("utf-8"), payload_b, hashlib.sha256).hexdigest()
    return f"{payload_b.decode('ascii')}.{sig}"


def verify_signed_session_token(token: str | None, db_url: str | None = None) -> dict | None:
    """Verify HMAC signature, expiry, active user status, and DB session_version before restoring UI user."""
    raw = str(token or "").strip()
    if not raw or "." not in raw:
        return None
    try:
        payload_part, sig_part = raw.split(".", 1)
        payload_b = payload_part.encode("ascii")
        expected_sig = hmac.new(config.get_auth_secret().encode("utf-8"), payload_b, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig_part, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(payload_b).decode("utf-8"))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        uid = int(payload.get("uid", 0))
        sv = int(payload.get("sv", 0))
        if uid <= 0 or sv <= 0:
            return None
    except Exception:
        return None

    with get_session(db_url) as session:
        user = session.get(User, uid)
        if user is None or user.status != "active":
            return None
        if int(getattr(user, "session_version", 1) or 1) != sv:
            return None
        db_role = normalize_role(user.role)
        if SINGLE_COLLEGE_MODE and db_role == "super_admin":
            return None
        college_name = None
        department_name = None
        if db_role != "super_admin":
            if user.college_id is None:
                return None
            college = session.get(College, int(user.college_id))
            if college is None or college.status != "active":
                return None
            college_name = college.college_name
        if user.department_id is not None:
            dept = session.get(Department, int(user.department_id))
            if dept is not None:
                department_name = dept.department_name
        if db_role == "hod":
            if user.department_id is None:
                return None
            dept = session.get(Department, int(user.department_id))
            if dept is None or int(dept.college_id) != int(user.college_id) or getattr(dept, "status", "active") != "active":
                return None
        return _user_to_dict(user, college_name=college_name, department_name=department_name)


def authenticate_user(
    username_or_email: str,
    password: str,
    expected_role: str | None = None,
    db_url: str | None = None,
):
    ident = str(username_or_email or "").strip()
    if not ident or not password:
        return None, "Username/email and password are required."

    with get_session(db_url) as session:
        user = session.execute(
            select(User).where((User.username == ident) | (func.lower(User.email) == ident.lower()))
        ).scalar_one_or_none()

        if user is None or not verify_password(user.password_hash, password):
            log_audit(session, user.user_id if user else None, user.college_id if user else None, "LOGIN_FAILED", f"Identifier={ident}")
            return None, "Invalid username or password."

        if user.status != "active":
            log_audit(session, user.user_id, user.college_id, "LOGIN_BLOCKED_INACTIVE", f"username={user.username}")
            return None, "This account is deactivated. Contact your administrator."

        db_role = normalize_role(user.role)
        if SINGLE_COLLEGE_MODE and db_role == "super_admin":
            log_audit(session, user.user_id, user.college_id, "LOGIN_BLOCKED_SUPER_ADMIN", f"username={user.username}")
            return None, "Super Admin login is disabled in single-college SISTec-R mode."

        college_name = None
        department_name = None
        if db_role != "super_admin":
            if user.college_id is None:
                return None, "Account is not linked to any college."
            college = session.get(College, int(user.college_id))
            if college is None:
                return None, "Associated college does not exist."
            if college.status != "active":
                log_audit(session, user.user_id, user.college_id, "LOGIN_BLOCKED_COLLEGE_INACTIVE", f"college_id={college.college_id}")
                return None, f"College '{college.college_name}' is currently {college.status}."
            college_name = college.college_name

        if user.department_id is not None:
            dept = session.get(Department, int(user.department_id))
            if dept is not None:
                department_name = dept.department_name
        if db_role == "hod":
            if user.department_id is None:
                return None, "HOD account is not assigned to a department. Contact the Principal."
            dept = session.get(Department, int(user.department_id))
            if dept is None or int(dept.college_id) != int(user.college_id) or getattr(dept, "status", "active") != "active":
                return None, "Assigned HOD department is inactive or missing."

        if expected_role:
            exp_norm = normalize_role(expected_role)
            if db_role != exp_norm:
                role_labels = {"college_admin": "Principal", "hod": "HOD", "faculty": "Faculty"}
                label = role_labels.get(db_role, db_role.replace("_", " ").title())
                return None, f"This account belongs to the {label} role, not the requested portal."

        log_audit(session, user.user_id, user.college_id, "LOGIN_SUCCESS", f"role={db_role}")
        return _user_to_dict(user, college_name=college_name, department_name=department_name), None


def record_logout_event(auth_ctx: AuthContext | None, db_url: str | None = None):
    """Best-effort audit logging when an authenticated user clicks Sign out."""
    if auth_ctx is None or not auth_ctx.user_id:
        return
    try:
        with get_session(db_url) as session:
            db_user = session.get(User, int(auth_ctx.user_id))
            if db_user is not None:
                log_audit(
                    session,
                    db_user.user_id,
                    db_user.college_id,
                    "LOGOUT",
                    f"role={normalize_role(db_user.role)}, username={db_user.username}",
                )
    except Exception:
        pass


# ---------------------------------------------------------
# PLATFORM SUPER ADMIN OPERATIONS
# ---------------------------------------------------------
def create_college(
    auth_ctx: AuthContext,
    college_name: str,
    college_code: str,
    email: str | None = None,
    address: str | None = None,
    status: str = "active",
    db_url: str | None = None,
) -> dict:
    clean_name = str(college_name or "").strip()
    clean_code = str(college_code or "").strip().upper()
    if len(clean_name) < 3:
        raise ValueError("College name must be at least 3 characters.")
    if len(clean_code) < 2:
        raise ValueError("College code must be at least 2 characters.")
    if status not in ("active", "inactive", "pending"):
        raise ValueError("Invalid college status.")

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])

        dup = session.execute(select(College).where(College.college_code == clean_code)).scalar_one_or_none()
        if dup:
            raise ValueError(f"College code '{clean_code}' already exists.")

        college = College(
            college_name=clean_name,
            college_code=clean_code,
            email=email.strip() if email else None,
            address=address.strip() if address else None,
            status=status,
            created_at=utcnow_str(),
        )
        session.add(college)
        session.flush()
        ensure_default_college_settings(session, college.college_id)
        log_audit(session, actor.user_id, college.college_id, "CREATE_COLLEGE", f"{clean_code} ({status})")
        return {
            "college_id": college.college_id,
            "college_name": college.college_name,
            "college_code": college.college_code,
            "status": college.status,
            "created_at": college.created_at,
        }


def list_colleges(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        rows = session.execute(select(College).order_by(College.college_id)).scalars().all()
        data = [
            {
                "college_id": c.college_id,
                "college_name": c.college_name,
                "college_code": c.college_code,
                "email": c.email or "",
                "address": c.address or "",
                "status": c.status,
                "created_at": c.created_at,
            }
            for c in rows
        ]
        return pd.DataFrame(data)


def update_college_status(
    auth_ctx: AuthContext,
    target_college_id: int,
    new_status: str,
    db_url: str | None = None,
):
    if new_status not in ("active", "inactive", "pending"):
        raise ValueError("Status must be active, inactive, or pending.")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        college = session.get(College, int(target_college_id))
        if not college:
            raise ValueError("College not found.")
        college.status = new_status
        log_audit(session, actor.user_id, college.college_id, "UPDATE_COLLEGE_STATUS", f"status={new_status}")


def create_college_admin(
    auth_ctx: AuthContext,
    target_college_id: int,
    username: str,
    password: str,
    full_name: str,
    email: str | None = None,
    db_url: str | None = None,
) -> dict:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        college = session.get(College, int(target_college_id))
        if not college:
            raise ValueError("Target college does not exist.")
        u = _create_user_in_session(
            session=session,
            college_id=college.college_id,
            username=username,
            password=password,
            role="college_admin",
            full_name=full_name,
            email=email,
            actor_id=actor.user_id,
        )
        return _user_to_dict(u, college_name=college.college_name)


def has_college_admin(db_url: str | None = None) -> bool:
    """Return True when at least one Principal (college_admin) account already exists."""
    with get_session(db_url) as session:
        cnt = session.scalar(
            select(func.count(User.user_id)).where(User.role.in_(("college_admin", "admin", "principal")))
        ) or 0
        return cnt > 0


def register_principal_account(
    username: str,
    password: str,
    full_name: str,
    email: str | None = None,
    db_url: str | None = None,
) -> tuple[dict | None, str | None]:
    """
    One-time initial Principal (college_admin) setup for SISTec-R.
    Disabled automatically as soon as the first Principal account exists.
    """
    try:
        with get_session(db_url) as session:
            existing_principals = session.scalar(
                select(func.count(User.user_id)).where(User.role.in_(("college_admin", "admin", "principal")))
            ) or 0
            if existing_principals > 0:
                return None, "Initial Principal setup is already complete. Sign in or contact the Principal."

            college = session.execute(
                select(College).where(College.status == "active").order_by(College.college_id)
            ).scalar_one_or_none()
            if college is None:
                college = College(
                    college_name="SISTec-R",
                    college_code="01",
                    status="active",
                    created_at=utcnow_str(),
                )
                session.add(college)
                session.flush()
                ensure_default_college_settings(session, college.college_id)
            u = _create_user_in_session(
                session=session,
                college_id=college.college_id,
                username=username,
                password=password,
                role="college_admin",
                full_name=full_name,
                email=email,
                actor_id=None,
            )
            return _user_to_dict(u, college_name=college.college_name), None
    except Exception as exc:
        return None, str(exc)


def get_platform_summary(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    """Super Admin aggregate metrics across colleges — zero student-level PII exposed."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        total_colleges = session.scalar(select(func.count(College.college_id))) or 0
        active_colleges = session.scalar(select(func.count(College.college_id)).where(College.status == "active")) or 0
        total_faculty = session.scalar(select(func.count(User.user_id)).where(User.role == "faculty")) or 0
        total_students = session.scalar(select(func.count(Student.student_id))) or 0
        total_uploads = session.scalar(select(func.count(Upload.upload_id))) or 0
        total_predictions = session.scalar(select(func.count(Prediction.prediction_id))) or 0
        return {
            "total_colleges": int(total_colleges),
            "active_colleges": int(active_colleges),
            "total_faculty": int(total_faculty),
            "total_students": int(total_students),
            "total_uploads": int(total_uploads),
            "total_predictions": int(total_predictions),
        }


def has_super_admin(db_url: str | None = None) -> bool:
    with get_session(db_url) as session:
        cnt = session.scalar(select(func.count(User.user_id)).where(User.role == "super_admin")) or 0
        return cnt > 0


def bootstrap_first_super_admin(
    username: str,
    password: str,
    full_name: str,
    email: str | None = None,
    db_url: str | None = None,
) -> tuple[dict | None, str | None]:
    """One-time initial Super Admin creation when zero super_admin users exist in DB."""
    clean_user = str(username or "").strip()
    clean_name = str(full_name or "").strip() or clean_user
    clean_email = str(email).strip().lower() if email and str(email).strip() else None

    if len(clean_user) < 3 or " " in clean_user:
        return None, "Username must be at least 3 characters without spaces."
    if len(password or "") < 6:
        return None, "Password must be at least 6 characters."

    with get_session(db_url) as session:
        existing_cnt = session.scalar(select(func.count(User.user_id)).where(User.role == "super_admin")) or 0
        if existing_cnt > 0:
            return None, "Platform Super Admin already exists. Please use standard login."

        dup_u = session.execute(select(User).where(User.username == clean_user)).scalar_one_or_none()
        if dup_u:
            return None, "This username is already taken. Choose a distinct Super Admin username."
        if clean_email:
            dup_em = session.execute(select(User).where(func.lower(User.email) == clean_email)).scalar_one_or_none()
            if dup_em:
                return None, "This email already belongs to another user."

        sa = User(
            college_id=None,
            username=clean_user,
            name=clean_name,
            email=clean_email,
            password_hash=hash_password(password),
            role="super_admin",
            status="active",
            created_at=utcnow_str(),
        )
        session.add(sa)
        session.flush()
        log_audit(session, sa.user_id, None, "BOOTSTRAP_SUPER_ADMIN", f"username={clean_user}")
        return _user_to_dict(sa, college_name=None), None


def get_platform_college_aggregates_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    """Super Admin college-wise aggregate analytics (zero student-level PII)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])

        colleges = session.execute(select(College).order_by(College.college_id)).scalars().all()
        user_counts = {
            (int(r[0]), str(r[1])): int(r[2])
            for r in session.execute(
                select(User.college_id, User.role, func.count(User.user_id))
                .where(User.college_id.isnot(None))
                .group_by(User.college_id, User.role)
            ).all()
        }
        stu_counts = {
            int(r[0]): int(r[1])
            for r in session.execute(select(Student.college_id, func.count(Student.student_id)).group_by(Student.college_id)).all()
        }
        up_counts = {
            int(r[0]): int(r[1])
            for r in session.execute(select(Upload.college_id, func.count(Upload.upload_id)).group_by(Upload.college_id)).all()
        }
        pred_counts = {
            int(r[0]): int(r[1])
            for r in session.execute(select(Prediction.college_id, func.count(Prediction.prediction_id)).group_by(Prediction.college_id)).all()
        }

        rows = []
        for c in colleges:
            cid = int(c.college_id)
            rows.append(
                {
                    "college_id": cid,
                    "college_name": c.college_name,
                    "college_code": c.college_code,
                    "email": c.email or "",
                    "address": c.address or "",
                    "status": c.status,
                    "admin_count": user_counts.get((cid, "college_admin"), 0),
                    "faculty_count": user_counts.get((cid, "faculty"), 0),
                    "student_count": stu_counts.get(cid, 0),
                    "upload_count": up_counts.get(cid, 0),
                    "prediction_count": pred_counts.get(cid, 0),
                    "created_at": c.created_at,
                }
            )
        return pd.DataFrame(rows)


def list_college_admins_df(
    auth_ctx: AuthContext,
    target_college_id: int | None = None,
    db_url: str | None = None,
) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        stmt = (
            select(
                User.user_id,
                User.college_id,
                College.college_name,
                College.college_code,
                User.username,
                User.name.label("full_name"),
                User.email,
                User.status,
                User.created_at,
            )
            .join(College, College.college_id == User.college_id)
            .where(User.role == "college_admin")
            .order_by(College.college_name, User.username)
        )
        if target_college_id is not None:
            stmt = stmt.where(User.college_id == int(target_college_id))
        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def update_college_details(
    auth_ctx: AuthContext,
    target_college_id: int,
    college_name: str,
    email: str | None,
    address: str | None,
    db_url: str | None = None,
):
    clean_name = str(college_name or "").strip()
    if len(clean_name) < 3:
        raise ValueError("College name must be at least 3 characters.")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        college = session.get(College, int(target_college_id))
        if not college:
            raise ValueError("College not found.")
        college.college_name = clean_name
        college.email = email.strip() if email and str(email).strip() else None
        college.address = address.strip() if address and str(address).strip() else None
        log_audit(session, actor.user_id, college.college_id, "UPDATE_COLLEGE_DETAILS", f"name={clean_name}")


def get_college_profile(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        college = session.get(College, int(actor.college_id))
        if not college:
            raise ValueError("College not found.")
        return {
            "college_id": college.college_id,
            "college_name": college.college_name,
            "college_code": college.college_code,
            "email": college.email or "",
            "address": college.address or "",
            "status": college.status,
            "created_at": college.created_at,
        }


def update_own_college_profile(
    auth_ctx: AuthContext,
    college_name: str,
    email: str | None,
    address: str | None,
    db_url: str | None = None,
) -> dict:
    clean_name = str(college_name or "").strip()
    if len(clean_name) < 3:
        raise ValueError("College name must be at least 3 characters.")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        college = session.get(College, int(actor.college_id))
        if not college:
            raise ValueError("College not found.")
        college.college_name = clean_name
        college.email = email.strip() if email and str(email).strip() else None
        college.address = address.strip() if address and str(address).strip() else None
        log_audit(session, actor.user_id, college.college_id, "UPDATE_OWN_COLLEGE_PROFILE", f"name={clean_name}")
        return {
            "college_id": college.college_id,
            "college_name": college.college_name,
            "college_code": college.college_code,
            "email": college.email or "",
            "address": college.address or "",
            "status": college.status,
        }


def _assert_user_management_permission(session, actor: User, target: User):
    """Ensure actor may manage target without privilege escalation or cross-department overreach."""
    actor_role = normalize_role(actor.role)
    if actor_role == "super_admin":
        return
    enforce_college_scope(actor, int(target.college_id or -1))
    if actor_role == "college_admin":
        if normalize_role(target.role) != "hod":
            raise PermissionError("Principal manages HOD accounts only; Faculty accounts are managed by Department HODs.")
        return
    if actor_role == "hod":
        if normalize_role(target.role) != "faculty":
            raise PermissionError("HOD can manage Faculty accounts only.")
        enforce_department_scope(session, actor, int(target.department_id or -1))
        return
    raise PermissionError("Insufficient permissions to manage accounts.")


def update_college_user_profile(
    auth_ctx: AuthContext,
    target_user_id: int,
    full_name: str,
    email: str | None,
    employee_id: str | None = None,
    designation: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_name = str(full_name or "").strip()
    if len(clean_name) < 2:
        return False, "Full name must be at least 2 characters."
    clean_email = str(email).strip().lower() if email and str(email).strip() else None
    clean_emp_id = str(employee_id).strip().upper() if employee_id and str(employee_id).strip() else None
    clean_desig = str(designation).strip() if designation and str(designation).strip() else None
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["super_admin", "college_admin", "hod"])
            target = session.get(User, int(target_user_id))
            if not target:
                return False, "User not found."
            _assert_user_management_permission(session, actor, target)
            if clean_email:
                dup = session.execute(
                    select(User).where(func.lower(User.email) == clean_email, User.user_id != target.user_id)
                ).scalar_one_or_none()
                if dup:
                    return False, "Email already belongs to another user."
            if employee_id is not None:
                if clean_emp_id:
                    dup_emp = session.execute(
                        select(User).where(
                            User.college_id == target.college_id,
                            func.upper(User.employee_id) == clean_emp_id,
                            User.user_id != target.user_id,
                        )
                    ).scalar_one_or_none()
                    if dup_emp:
                        return False, f"Employee ID '{clean_emp_id}' is already assigned to '{dup_emp.username}'."
                target.employee_id = clean_emp_id
            if designation is not None:
                target.designation = clean_desig
            target.name = clean_name
            target.email = clean_email
            log_audit(session, actor.user_id, target.college_id, "UPDATE_USER_PROFILE", f"target={target.username}")
            return True, "Account profile updated."
    except PermissionError as exc:
        return False, str(exc)


def get_platform_health_info(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin"])
        eng = get_engine(db_url)
        rec_cnt = session.scalar(select(func.count(AcademicRecord.record_id))) or 0
        mod_cnt = session.scalar(select(func.count(MLModelRegistry.model_id))) or 0
        return {
            "db_dialect": eng.dialect.name.upper(),
            "academic_records": int(rec_cnt),
            "registered_models": int(mod_cnt),
        }


# ---------------------------------------------------------
# USER MANAGEMENT (STRICTLY COLLEGE-SCOPED)
# ---------------------------------------------------------
def _assert_no_active_hod_conflict(session, college_id: int, department_id: int, exclude_user_id: int | None = None):
    """Ensure at most one active HOD holds a department at a time unless explicitly replaced."""
    stmt = select(User).where(
        User.college_id == int(college_id),
        User.department_id == int(department_id),
        User.role == "hod",
        User.status == "active",
    )
    if exclude_user_id is not None:
        stmt = stmt.where(User.user_id != int(exclude_user_id))
    conflict = session.execute(stmt).scalar_one_or_none()
    if conflict is not None:
        raise ValueError(
            f"Department already has active HOD '{conflict.name}' (`{conflict.username}`). "
            "Use 'Replace HOD' to assign a new HOD while preserving history."
        )


def _create_user_in_session(
    session,
    college_id: int,
    username: str,
    password: str,
    role: str,
    full_name: str,
    email: str | None,
    actor_id: int | None,
    department_id: int | None = None,
    employee_id: str | None = None,
    designation: str | None = None,
    must_change_password: bool = False,
) -> User:
    clean_user = str(username or "").strip()
    clean_name = str(full_name or "").strip() or clean_user
    clean_email = str(email).strip().lower() if email and str(email).strip() else None
    clean_emp_id = str(employee_id).strip().upper() if employee_id and str(employee_id).strip() else None
    clean_desig = str(designation).strip() if designation and str(designation).strip() else None
    norm_role = normalize_role(role)

    if len(clean_user) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if " " in clean_user:
        raise ValueError("Username cannot contain spaces.")
    if len(password or "") < 6:
        raise ValueError("Password must be at least 6 characters.")
    if norm_role not in ("college_admin", "hod", "faculty"):
        raise ValueError("College accounts can only have Principal, HOD, or Faculty role.")

    clean_dept_id = int(department_id) if department_id is not None else None
    if norm_role == "hod" and clean_dept_id is None:
        raise ValueError("HOD account must be assigned to a Department.")
    if clean_dept_id is not None:
        dept = session.get(Department, clean_dept_id)
        if dept is None or int(dept.college_id) != int(college_id):
            raise ValueError("Assigned department does not belong to this college.")
        if norm_role == "hod" and getattr(dept, "status", "active") != "active":
            raise ValueError("Cannot assign an HOD to an inactive department.")
        if norm_role == "hod":
            _assert_no_active_hod_conflict(session, int(college_id), clean_dept_id)

    dup = session.execute(select(User).where(User.username == clean_user)).scalar_one_or_none()
    if dup:
        raise ValueError("This username already exists. Please choose another.")
    if clean_email:
        dup_em = session.execute(select(User).where(func.lower(User.email) == clean_email)).scalar_one_or_none()
        if dup_em:
            raise ValueError("This email already belongs to another user.")
    if clean_emp_id:
        dup_emp = session.execute(
            select(User).where(User.college_id == int(college_id), func.upper(User.employee_id) == clean_emp_id)
        ).scalar_one_or_none()
        if dup_emp:
            raise ValueError(f"Employee ID '{clean_emp_id}' is already assigned to '{dup_emp.username}'.")

    user = User(
        college_id=int(college_id),
        department_id=clean_dept_id,
        username=clean_user,
        name=clean_name,
        email=clean_email,
        employee_id=clean_emp_id,
        designation=clean_desig,
        must_change_password=bool(must_change_password),
        session_version=1,
        password_hash=hash_password(password),
        role=norm_role,
        status="active",
        created_at=utcnow_str(),
    )
    session.add(user)
    session.flush()
    log_audit(
        session,
        actor_id,
        int(college_id),
        "CREATE_USER",
        f"username={clean_user}, role={norm_role}, department_id={clean_dept_id}, employee_id={clean_emp_id or '-'}",
    )
    return user


def create_college_user(
    auth_ctx: AuthContext,
    username: str,
    password: str,
    role: str,
    full_name: str,
    email: str | None = None,
    requested_college_id: int | None = None,
    db_url: str | None = None,
    department_id: int | None = None,
    employee_id: str | None = None,
    designation: str | None = None,
    must_change_password: bool = False,
) -> tuple[dict | None, str | None]:
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin", "hod"])
            if requested_college_id is not None:
                enforce_college_scope(actor, requested_college_id)

            actor_role = normalize_role(actor.role)
            target_role = normalize_role(role)
            effective_dept_id = int(department_id) if department_id is not None else None
            if actor_role == "college_admin" and target_role != "hod":
                raise PermissionError("Principal can only provision HOD accounts; Faculty accounts are managed by Department HODs.")
            if actor_role == "hod":
                if target_role != "faculty":
                    raise PermissionError("HOD can only create Faculty accounts within their assigned department.")
                if actor.department_id is None:
                    raise PermissionError("HOD account is not assigned to a department.")
                if effective_dept_id is not None and int(effective_dept_id) != int(actor.department_id):
                    raise PermissionError("HOD cannot create Faculty accounts outside their assigned department.")
                effective_dept_id = int(actor.department_id)

            college = session.get(College, int(actor.college_id))
            u = _create_user_in_session(
                session=session,
                college_id=int(actor.college_id),
                username=username,
                password=password,
                role=target_role,
                full_name=full_name,
                email=email,
                actor_id=actor.user_id,
                department_id=effective_dept_id,
                employee_id=employee_id,
                designation=designation,
                must_change_password=must_change_password,
            )
            dept_name = None
            if u.department_id is not None:
                dept = session.get(Department, int(u.department_id))
                dept_name = dept.department_name if dept else None
            return _user_to_dict(u, college_name=college.college_name if college else None, department_name=dept_name), None
    except Exception as exc:
        return None, str(exc)


def update_user_department(
    auth_ctx: AuthContext,
    target_user_id: int,
    department_id: int | None,
    replace_existing: bool = False,
    db_url: str | None = None,
) -> tuple[bool, str]:
    """Principal-only assignment or atomic HOD replacement on a department within the college."""
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            target = session.get(User, int(target_user_id))
            if not target:
                return False, "User not found."
            enforce_college_scope(actor, int(target.college_id or -1))
            t_role = normalize_role(target.role)
            if t_role != "hod":
                return False, "Principal can only assign departments for HOD accounts."
            if department_id is None:
                return False, "HOD account must remain assigned to a department."
            clean_dept_id = int(department_id)
            dept = session.get(Department, clean_dept_id)
            if dept is None or int(dept.college_id) != int(actor.college_id):
                return False, "Target department not found in college."
            if getattr(dept, "status", "active") != "active":
                return False, f"Department '{dept.department_name}' is inactive."

            replaced_msg = ""
            if target.status == "active":
                existing_hod = session.execute(
                    select(User).where(
                        User.college_id == int(actor.college_id),
                        User.department_id == clean_dept_id,
                        User.role == "hod",
                        User.status == "active",
                        User.user_id != target.user_id,
                    )
                ).scalar_one_or_none()
                if existing_hod is not None:
                    if not replace_existing:
                        return (
                            False,
                            f"Department '{dept.department_name}' already has active HOD '{existing_hod.name}' (`{existing_hod.username}`). "
                            "Use Replace HOD to transition cleanly without losing historical records.",
                        )
                    existing_hod.status = "inactive"
                    existing_hod.session_version = int(getattr(existing_hod, "session_version", 1) or 1) + 1
                    log_audit(
                        session,
                        actor.user_id,
                        actor.college_id,
                        "REPLACE_DEPARTMENT_HOD",
                        f"dept={dept.department_name}, outgoing={existing_hod.username}, incoming={target.username}",
                    )
                    replaced_msg = f" Replaced prior HOD '{existing_hod.username}' (archived safely)."

            target.department_id = clean_dept_id
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_USER_DEPARTMENT", f"target={target.username}, department={dept.department_name}")
            return True, f"Assigned '{target.username}' to {dept.department_name}.{replaced_msg}"
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def assign_or_replace_department_hod(
    auth_ctx: AuthContext,
    department_id: int,
    new_hod_user_id: int,
    replace_existing: bool = True,
    db_url: str | None = None,
) -> tuple[bool, str]:
    """Direct department-level HOD assignment/replacement preserving historical records."""
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            target = session.get(User, int(new_hod_user_id))
            if not target:
                return False, "HOD account not found."
            enforce_college_scope(actor, int(target.college_id or -1))
            if normalize_role(target.role) != "hod":
                return False, "Only HOD accounts can be assigned as Department Head."
            if target.status != "active":
                return False, f"Cannot assign inactive HOD '{target.username}'. Activate the account first."
        return update_user_department(
            auth_ctx,
            int(new_hod_user_id),
            int(department_id),
            replace_existing=replace_existing,
            db_url=db_url,
        )
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def update_user_password(
    auth_ctx: AuthContext,
    target_user_id: int,
    new_password: str,
    force_change_on_login: bool = False,
    db_url: str | None = None,
) -> tuple[bool, str]:
    if len(new_password or "") < 6:
        return False, "New password must be at least 6 characters."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["super_admin", "college_admin", "hod"])
            target = session.get(User, int(target_user_id))
            if not target:
                return False, "User not found."
            _assert_user_management_permission(session, actor, target)
            target.password_hash = hash_password(new_password)
            target.must_change_password = bool(force_change_on_login)
            target.session_version = int(getattr(target, "session_version", 1) or 1) + 1
            log_audit(
                session,
                actor.user_id,
                target.college_id,
                "UPDATE_USER_PASSWORD",
                f"target={target.username}, force_change={bool(force_change_on_login)}",
            )
            return True, "Password updated and active sessions invalidated."
    except PermissionError as exc:
        return False, str(exc)


def reset_user_temporary_password(
    auth_ctx: AuthContext,
    target_user_id: int,
    db_url: str | None = None,
) -> tuple[bool, str, str | None]:
    """Generate a temporary password, force change on next login, invalidate active sessions, and never log plaintext."""
    temp_pwd = generate_temporary_password(12)
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["super_admin", "college_admin", "hod"])
            target = session.get(User, int(target_user_id))
            if not target:
                return False, "User not found.", None
            _assert_user_management_permission(session, actor, target)
            target.password_hash = hash_password(temp_pwd)
            target.must_change_password = True
            target.session_version = int(getattr(target, "session_version", 1) or 1) + 1
            log_audit(
                session,
                actor.user_id,
                target.college_id,
                "RESET_TEMP_PASSWORD",
                f"target={target.username}, sessions_invalidated=True",
            )
            return (
                True,
                f"Temporary password generated for '{target.username}'. Active sessions invalidated; user must change password at next login.",
                temp_pwd,
            )
    except PermissionError as exc:
        return False, str(exc), None


def update_user_status(
    auth_ctx: AuthContext,
    target_user_id: int,
    new_status: str,
    db_url: str | None = None,
) -> tuple[bool, str]:
    if new_status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["super_admin", "college_admin", "hod"])
            target = session.get(User, int(target_user_id))
            if not target:
                return False, "User not found."
            if target.user_id == actor.user_id:
                return False, "Cannot deactivate your own account."
            _assert_user_management_permission(session, actor, target)
            if new_status == "active" and normalize_role(target.role) == "hod" and target.department_id is not None:
                dept = session.get(Department, int(target.department_id))
                if dept is None or getattr(dept, "status", "active") != "active":
                    return False, "Cannot activate HOD while assigned department is inactive."
                _assert_no_active_hod_conflict(session, int(target.college_id), int(target.department_id), exclude_user_id=target.user_id)
            target.status = new_status
            if new_status == "inactive":
                target.session_version = int(getattr(target, "session_version", 1) or 1) + 1
            log_audit(session, actor.user_id, target.college_id, "UPDATE_USER_STATUS", f"target={target.username}, status={new_status}")
            return True, f"User status updated to {new_status}."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def get_college_users_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod"])
        actor_role = normalize_role(actor.role)
        stmt = (
            select(
                User.user_id.label("id"),
                User.user_id,
                User.college_id,
                User.department_id,
                func.coalesce(Department.department_name, "—").label("department_name"),
                User.username,
                User.role,
                User.name.label("full_name"),
                User.email,
                func.coalesce(User.employee_id, "").label("employee_id"),
                func.coalesce(User.designation, "").label("designation"),
                User.must_change_password,
                User.created_at,
                User.status,
                func.count(Upload.upload_id).label("uploaded_classes"),
            )
            .outerjoin(Department, Department.department_id == User.department_id)
            .outerjoin(Upload, Upload.faculty_id == User.user_id)
            .where(User.college_id == int(actor.college_id))
        )
        if actor_role == "hod":
            stmt = stmt.where(User.role == "faculty", User.department_id == int(actor.department_id))
        stmt = stmt.group_by(
            User.user_id,
            User.college_id,
            User.department_id,
            Department.department_name,
            User.username,
            User.role,
            User.name,
            User.email,
            User.employee_id,
            User.designation,
            User.must_change_password,
            User.created_at,
            User.status,
        ).order_by(User.role, User.username)
        rows = session.execute(stmt).mappings().all()
        df = pd.DataFrame([dict(r) for r in rows])
        if not df.empty:
            df["role"] = df["role"].apply(lambda r: "admin" if r == "college_admin" else r)
        return df


def get_hod_activity_history_df(
    auth_ctx: AuthContext,
    hod_user_id: int,
    limit: int = 100,
    db_url: str | None = None,
) -> pd.DataFrame:
    """Return audit activity performed by or targeting a specific HOD account."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        hod = session.get(User, int(hod_user_id))
        if not hod or int(hod.college_id or -1) != int(actor.college_id):
            return pd.DataFrame()
        stmt = (
            select(
                AuditLog.log_id,
                AuditLog.timestamp,
                func.coalesce(User.username, "system").label("actor_username"),
                AuditLog.action,
                func.coalesce(AuditLog.details, "").label("details"),
            )
            .outerjoin(User, User.user_id == AuditLog.user_id)
            .where(
                AuditLog.college_id == int(actor.college_id),
                (AuditLog.user_id == hod.user_id)
                | (AuditLog.details.like(f"%target={hod.username}%"))
                | (AuditLog.details.like(f"%{hod.username}%")),
            )
            .order_by(AuditLog.log_id.desc())
            .limit(int(limit))
        )
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def delete_college_user(auth_ctx: AuthContext, target_user_id: int, db_url: str | None = None) -> bool:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod"])
        target = session.get(User, int(target_user_id))
        if not target:
            return False
        _assert_user_management_permission(session, actor, target)
        if target.user_id == actor.user_id or target.username == "admin":
            return False
        log_audit(session, actor.user_id, actor.college_id, "DELETE_USER", f"username={target.username}")
        session.delete(target)
        return True


# ---------------------------------------------------------
# ACADEMIC STRUCTURE & FACULTY ASSIGNMENTS
# ---------------------------------------------------------
def _normalize_department_code(raw_code: str) -> str:
    clean = re.sub(r"\s+", "-", str(raw_code or "").strip().upper())
    clean = re.sub(r"-{2,}", "-", clean).strip("-")
    if not clean:
        raise ValueError("Department code is required.")
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{1,31}", clean):
        raise ValueError("Department code must be 2–32 characters using letters, digits, '-' or '_'.")
    return clean


def _validate_iso_date(raw_val: str | None, field_label: str, required: bool = False) -> str | None:
    s = str(raw_val or "").strip()
    if not s:
        if required:
            raise ValueError(f"{field_label} is required (YYYY-MM-DD).")
        return None
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field_label} must follow YYYY-MM-DD format (e.g., 2026-07-01).") from exc
    return s


def _validate_date_range(start_date: str | None, end_date: str | None, start_label: str = "Start Date", end_label: str = "End Date") -> tuple[str | None, str | None]:
    s_clean = _validate_iso_date(start_date, start_label, required=False)
    e_clean = _validate_iso_date(end_date, end_label, required=False)
    if s_clean and e_clean and e_clean < s_clean:
        raise ValueError(f"{end_label} ({e_clean}) cannot be earlier than {start_label} ({s_clean}).")
    return s_clean, e_clean


def create_department(
    auth_ctx: AuthContext,
    department_name: str,
    department_code: str | None = None,
    db_url: str | None = None,
) -> int:
    clean = str(department_name or "").strip()
    if not clean:
        raise ValueError("Department name is required.")
    explicit_code = department_code is not None
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])

        existing = session.execute(
            select(Department).where(Department.college_id == actor.college_id, func.lower(Department.department_name) == clean.lower())
        ).scalar_one_or_none()

        if explicit_code:
            clean_code = _normalize_department_code(department_code)
            dup_code = session.execute(
                select(Department).where(
                    Department.college_id == actor.college_id,
                    func.upper(Department.department_code) == clean_code,
                )
            ).scalar_one_or_none()
            if dup_code and (not existing or int(dup_code.department_id) != int(existing.department_id)):
                raise ValueError(f"Department code '{clean_code}' is already assigned to '{dup_code.department_name}'.")
            if existing:
                if existing.department_code and existing.department_code.upper() != clean_code:
                    raise ValueError(f"Department '{clean}' already exists with code '{existing.department_code}'.")
                return existing.department_id
        else:
            if existing:
                return existing.department_id
            used_codes = {
                str(r or "").strip().upper()
                for r in session.execute(select(Department.department_code).where(Department.college_id == actor.college_id)).scalars().all()
                if str(r or "").strip()
            }
            token = re.sub(r"[^A-Z0-9_-]", "", clean.upper().replace(" ", "-"))
            token = re.sub(r"-{2,}", "-", token).strip("-_")
            base = token[:24] if len(token) >= 2 else f"DEPT{len(used_codes) + 1}"
            clean_code = base
            suffix = 2
            while clean_code in used_codes:
                tail = f"-{suffix}"
                clean_code = f"{base[:24 - len(tail)]}{tail}"
                suffix += 1

        dept = Department(
            college_id=int(actor.college_id),
            department_name=clean,
            department_code=clean_code,
            status="active",
        )
        session.add(dept)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_DEPARTMENT", f"{clean} [{clean_code}]")
        return dept.department_id


def update_department(
    auth_ctx: AuthContext,
    department_id: int,
    department_name: str,
    department_code: str | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean = str(department_name or "").strip()
    if not clean:
        return False, "Department name is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            dept = session.get(Department, int(department_id))
            if not dept:
                return False, "Department not found."
            enforce_college_scope(actor, dept.college_id)

            if department_code is not None:
                clean_code = _normalize_department_code(department_code)
            elif getattr(dept, "department_code", ""):
                clean_code = _normalize_department_code(dept.department_code)
            else:
                return False, "Department code is required."

            dup = session.execute(
                select(Department).where(
                    Department.college_id == actor.college_id,
                    func.lower(Department.department_name) == clean.lower(),
                    Department.department_id != dept.department_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Department '{clean}' already exists."

            dup_code = session.execute(
                select(Department).where(
                    Department.college_id == actor.college_id,
                    func.upper(Department.department_code) == clean_code,
                    Department.department_id != dept.department_id,
                )
            ).scalar_one_or_none()
            if dup_code:
                return False, f"Department code '{clean_code}' is already assigned to '{dup_code.department_name}'."

            if status == "inactive" and getattr(dept, "status", "active") != "inactive":
                act_hod = session.scalar(
                    select(func.count(User.user_id)).where(User.department_id == dept.department_id, User.role == "hod", User.status == "active")
                ) or 0
                act_fac = session.scalar(
                    select(func.count(User.user_id)).where(User.department_id == dept.department_id, User.role == "faculty", User.status == "active")
                ) or 0
                act_crs = session.scalar(
                    select(func.count(Course.course_id)).where(Course.department_id == dept.department_id, Course.status == "active")
                ) or 0
                act_cls = session.scalar(
                    select(func.count(ClassGroup.class_id))
                    .join(Course, Course.course_id == ClassGroup.course_id)
                    .where(Course.department_id == dept.department_id, ClassGroup.status == "active")
                ) or 0
                act_stu = session.scalar(
                    select(func.count(Student.student_id))
                    .join(ClassGroup, ClassGroup.class_id == Student.class_id)
                    .join(Course, Course.course_id == ClassGroup.course_id)
                    .where(Course.department_id == dept.department_id, Student.status == "active")
                ) or 0
                blockers = []
                if act_hod:
                    blockers.append(f"{act_hod} active HOD(s)")
                if act_fac:
                    blockers.append(f"{act_fac} active faculty")
                if act_crs:
                    blockers.append(f"{act_crs} active course(s)")
                if act_cls:
                    blockers.append(f"{act_cls} active class(es)")
                if act_stu:
                    blockers.append(f"{act_stu} active student(s)")
                if blockers:
                    return (
                        False,
                        f"Cannot deactivate '{dept.department_name}' while active dependencies exist: {', '.join(blockers)}. "
                        "Reassign or deactivate dependent records first.",
                    )

            dept.department_name = clean
            dept.department_code = clean_code
            if status is not None:
                dept.status = status
            log_audit(
                session,
                actor.user_id,
                actor.college_id,
                "UPDATE_DEPARTMENT",
                f"id={dept.department_id}, name={clean}, code={clean_code}, status={dept.status}",
            )
            return True, f"Department '{clean}' [{clean_code}] updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def get_department_oversight_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    """Read-only institutional department summary (HOD, faculty, active classes, students, courses)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        depts = session.execute(
            select(Department).where(Department.college_id == int(actor.college_id)).order_by(Department.department_name)
        ).scalars().all()
        rows = []
        for d in depts:
            active_hods = session.execute(
                select(User).where(
                    User.college_id == int(actor.college_id),
                    User.department_id == d.department_id,
                    User.role == "hod",
                    User.status == "active",
                )
            ).scalars().all()
            fac_n = session.scalar(
                select(func.count(User.user_id)).where(
                    User.college_id == int(actor.college_id),
                    User.department_id == d.department_id,
                    User.role == "faculty",
                    User.status == "active",
                )
            ) or 0
            crs_n = session.scalar(
                select(func.count(Course.course_id)).where(
                    Course.college_id == int(actor.college_id),
                    Course.department_id == d.department_id,
                    Course.status == "active",
                )
            ) or 0
            cls_n = session.scalar(
                select(func.count(ClassGroup.class_id))
                .join(Course, Course.course_id == ClassGroup.course_id)
                .where(
                    Course.department_id == d.department_id,
                    ClassGroup.status == "active",
                )
            ) or 0
            stu_n = session.scalar(
                select(func.count(Student.student_id))
                .join(ClassGroup, ClassGroup.class_id == Student.class_id)
                .join(Course, Course.course_id == ClassGroup.course_id)
                .where(Course.department_id == d.department_id, Student.status == "active")
            ) or 0
            eval_n = session.scalar(
                select(func.count(AcademicRecord.record_id))
                .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
                .join(Course, Course.course_id == Subject.course_id)
                .where(Course.department_id == d.department_id)
            ) or 0
            primary_hod = active_hods[0] if active_hods else None
            rows.append({
                "department_id": d.department_id,
                "department_name": d.department_name,
                "department_code": getattr(d, "department_code", "") or "",
                "status": getattr(d, "status", "active"),
                "active_hod_user_id": primary_hod.user_id if primary_hod else None,
                "active_hod_name": primary_hod.name if primary_hod else "Unassigned",
                "active_hod_username": primary_hod.username if primary_hod else "",
                "faculty_count": int(fac_n),
                "course_count": int(crs_n),
                "active_class_count": int(cls_n),
                "student_count": int(stu_n),
                "evaluated_count": int(eval_n),
            })
        return pd.DataFrame(rows)


def create_course(
    auth_ctx: AuthContext,
    department_id: int,
    course_name: str,
    duration_years: int = 4,
    total_semesters: int = 8,
    db_url: str | None = None,
) -> int:
    clean = str(course_name or "").strip()
    if not clean:
        raise ValueError("Course name is required.")
    dur_y = int(duration_years)
    tot_s = int(total_semesters)
    if dur_y < 1 or dur_y > 8:
        raise ValueError("Course duration must be between 1 and 8 years.")
    if tot_s < 1 or tot_s > 16:
        raise ValueError("Total semesters must be between 1 and 16.")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        dept = session.get(Department, int(department_id))
        if not dept:
            raise ValueError("Department not found.")
        enforce_college_scope(actor, dept.college_id)
        existing = session.execute(
            select(Course).where(
                Course.college_id == actor.college_id,
                Course.department_id == dept.department_id,
                func.lower(Course.course_name) == clean.lower(),
            )
        ).scalar_one_or_none()
        if existing:
            return existing.course_id
        course = Course(
            college_id=int(actor.college_id),
            department_id=dept.department_id,
            course_name=clean,
            duration_years=dur_y,
            total_semesters=tot_s,
            status="active",
        )
        session.add(course)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_COURSE", f"{clean} ({dur_y}y/{tot_s}sem)")
        return course.course_id


def update_course(
    auth_ctx: AuthContext,
    course_id: int,
    course_name: str,
    duration_years: int | None = None,
    total_semesters: int | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean = str(course_name or "").strip()
    if not clean:
        return False, "Course name is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    if duration_years is not None and (int(duration_years) < 1 or int(duration_years) > 8):
        return False, "Course duration must be between 1 and 8 years."
    if total_semesters is not None and (int(total_semesters) < 1 or int(total_semesters) > 16):
        return False, "Total semesters must be between 1 and 16."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            crs = session.get(Course, int(course_id))
            if not crs:
                return False, "Course not found."
            enforce_college_scope(actor, crs.college_id)
            dup = session.execute(
                select(Course).where(
                    Course.college_id == actor.college_id,
                    Course.department_id == crs.department_id,
                    func.lower(Course.course_name) == clean.lower(),
                    Course.course_id != crs.course_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Course '{clean}' already exists in this department."
            crs.course_name = clean
            if duration_years is not None:
                crs.duration_years = int(duration_years)
            if total_semesters is not None:
                crs.total_semesters = int(total_semesters)
            if status is not None:
                crs.status = status
            log_audit(
                session,
                actor.user_id,
                actor.college_id,
                "UPDATE_COURSE",
                f"id={crs.course_id}, name={clean}, duration={crs.duration_years}y/{crs.total_semesters}sem, status={crs.status}",
            )
            return True, f"Course '{clean}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def create_academic_session(
    auth_ctx: AuthContext,
    session_name: str,
    start_date: str | None = None,
    end_date: str | None = None,
    academic_year: str | None = None,
    is_current: bool = False,
    db_url: str | None = None,
) -> int:
    clean = str(session_name or "").strip()
    if not clean:
        raise ValueError("Session name is required.")
    clean_ay = str(academic_year or clean).strip()
    s_clean, e_clean = _validate_date_range(start_date, end_date, "Session Start Date", "Session End Date")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        existing = session.execute(
            select(AcademicSession).where(
                AcademicSession.college_id == actor.college_id,
                func.lower(AcademicSession.session_name) == clean.lower(),
            )
        ).scalar_one_or_none()
        if existing:
            return existing.session_id

        cur_count = session.scalar(
            select(func.count(AcademicSession.session_id)).where(
                AcademicSession.college_id == actor.college_id,
                AcademicSession.is_current == True,
            )
        ) or 0
        make_current = bool(is_current) or (cur_count == 0)
        if make_current:
            for prev in session.execute(
                select(AcademicSession).where(AcademicSession.college_id == actor.college_id, AcademicSession.is_current == True)
            ).scalars().all():
                prev.is_current = False
            session.flush()

        sess = AcademicSession(
            college_id=int(actor.college_id),
            session_name=clean,
            academic_year=clean_ay,
            start_date=s_clean,
            end_date=e_clean,
            status="active",
            is_current=make_current,
        )
        session.add(sess)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_SESSION", f"{clean} (ay={clean_ay}, current={make_current})")
        return sess.session_id


def update_academic_session(
    auth_ctx: AuthContext,
    session_id: int,
    session_name: str,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str | None = None,
    academic_year: str | None = None,
    is_current: bool | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean = str(session_name or "").strip()
    if not clean:
        return False, "Session name is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        s_clean, e_clean = _validate_date_range(start_date, end_date, "Session Start Date", "Session End Date")
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            sess = session.get(AcademicSession, int(session_id))
            if not sess:
                return False, "Academic session not found."
            enforce_college_scope(actor, sess.college_id)
            dup = session.execute(
                select(AcademicSession).where(
                    AcademicSession.college_id == actor.college_id,
                    func.lower(AcademicSession.session_name) == clean.lower(),
                    AcademicSession.session_id != sess.session_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Academic session '{clean}' already exists."

            if status == "inactive" and getattr(sess, "is_current", False) and is_current is not False:
                return False, "Cannot deactivate the designated Current Active Session. Switch the active session to another year first."

            if is_current is True:
                for prev in session.execute(
                    select(AcademicSession).where(
                        AcademicSession.college_id == actor.college_id,
                        AcademicSession.session_id != sess.session_id,
                        AcademicSession.is_current == True,
                    )
                ).scalars().all():
                    prev.is_current = False
                session.flush()
                sess.is_current = True
                sess.status = "active"
            elif is_current is False and getattr(sess, "is_current", False):
                sess.is_current = False

            sess.session_name = clean
            if academic_year is not None and str(academic_year).strip():
                sess.academic_year = str(academic_year).strip()
            elif not getattr(sess, "academic_year", None):
                sess.academic_year = clean
            sess.start_date = s_clean
            sess.end_date = e_clean
            if status is not None and is_current is not True:
                sess.status = status
            log_audit(
                session,
                actor.user_id,
                actor.college_id,
                "UPDATE_SESSION",
                f"id={sess.session_id}, name={clean}, status={sess.status}, is_current={bool(getattr(sess, 'is_current', False))}",
            )
            return True, f"Session '{clean}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def set_current_academic_session(auth_ctx: AuthContext, session_id: int, db_url: str | None = None) -> tuple[bool, str]:
    """Atomically switch the college's single designated Current Active Academic Session."""
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            target = session.get(AcademicSession, int(session_id))
            if not target:
                return False, "Academic session not found."
            enforce_college_scope(actor, target.college_id)
            for prev in session.execute(
                select(AcademicSession).where(
                    AcademicSession.college_id == int(actor.college_id),
                    AcademicSession.session_id != target.session_id,
                    AcademicSession.is_current == True,
                )
            ).scalars().all():
                prev.is_current = False
            session.flush()
            target.is_current = True
            target.status = "active"
            log_audit(session, actor.user_id, actor.college_id, "SET_CURRENT_SESSION", f"session={target.session_name}")
            return True, f"'{target.session_name}' is now the Current Active Academic Session."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def create_class_group(
    auth_ctx: AuthContext,
    course_id: int,
    semester: str,
    section: str,
    session_id: int,
    class_name: str | None = None,
    db_url: str | None = None,
) -> int:
    sem = str(semester or "").strip()
    sec = str(section or "A").strip()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        course = session.get(Course, int(course_id))
        acad_sess = session.get(AcademicSession, int(session_id))
        if not course or not acad_sess:
            raise ValueError("Course or Academic Session not found.")
        enforce_college_scope(actor, course.college_id)
        enforce_college_scope(actor, acad_sess.college_id)
        enforce_department_scope(session, actor, course.department_id)

        existing = session.execute(
            select(ClassGroup).where(
                ClassGroup.college_id == actor.college_id,
                ClassGroup.course_id == course.course_id,
                func.lower(ClassGroup.semester) == sem.lower(),
                func.lower(ClassGroup.section) == sec.lower(),
                ClassGroup.session_id == acad_sess.session_id,
            )
        ).scalar_one_or_none()
        if existing:
            return existing.class_id

        label = str(class_name or f"{course.course_name} {sem} {sec}").strip()
        cg = ClassGroup(
            college_id=int(actor.college_id),
            course_id=course.course_id,
            semester=sem,
            section=sec,
            session_id=acad_sess.session_id,
            class_name=label,
            status="active",
        )
        session.add(cg)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_CLASS", label)
        return cg.class_id


def update_class_group(
    auth_ctx: AuthContext,
    class_id: int,
    class_name: str,
    semester: str | None = None,
    section: str | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_name = str(class_name or "").strip()
    if not clean_name:
        return False, "Class name is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["hod"])
            cg = session.get(ClassGroup, int(class_id))
            if not cg:
                return False, "Class not found."
            enforce_college_scope(actor, cg.college_id)
            course = session.get(Course, int(cg.course_id))
            enforce_department_scope(session, actor, int(course.department_id if course else -1))
            cg.class_name = clean_name
            if semester is not None and str(semester).strip():
                cg.semester = str(semester).strip()
            if section is not None and str(section).strip():
                cg.section = str(section).strip()
            if status is not None:
                cg.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_CLASS", f"id={cg.class_id}, name={clean_name}, status={cg.status}")
            return True, f"Class '{clean_name}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def create_subject(
    auth_ctx: AuthContext,
    course_id: int,
    semester: str,
    subject_name: str,
    subject_code: str,
    db_url: str | None = None,
) -> int:
    sem = str(semester or "").strip()
    s_name = str(subject_name or "").strip()
    s_code = str(subject_code or s_name[:32]).strip().upper()
    if not s_name:
        raise ValueError("Subject name is required.")
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        course = session.get(Course, int(course_id))
        if not course:
            raise ValueError("Course not found.")
        enforce_college_scope(actor, course.college_id)
        enforce_department_scope(session, actor, course.department_id)

        existing = session.execute(
            select(Subject).where(
                Subject.college_id == actor.college_id,
                Subject.course_id == course.course_id,
                func.lower(Subject.semester) == sem.lower(),
                Subject.subject_code == s_code,
            )
        ).scalar_one_or_none()
        if existing:
            return existing.subject_id

        subj = Subject(
            college_id=int(actor.college_id),
            course_id=course.course_id,
            semester=sem,
            subject_name=s_name,
            subject_code=s_code,
            status="active",
        )
        session.add(subj)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_SUBJECT", f"{s_code} - {s_name}")
        return subj.subject_id


def update_subject(
    auth_ctx: AuthContext,
    subject_id: int,
    subject_name: str,
    subject_code: str | None = None,
    semester: str | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_name = str(subject_name or "").strip()
    if not clean_name:
        return False, "Subject name is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["hod"])
            subj = session.get(Subject, int(subject_id))
            if not subj:
                return False, "Subject not found."
            enforce_college_scope(actor, subj.college_id)
            course = session.get(Course, int(subj.course_id))
            enforce_department_scope(session, actor, int(course.department_id if course else -1))
            subj.subject_name = clean_name
            if subject_code is not None and str(subject_code).strip():
                subj.subject_code = str(subject_code).strip().upper()
            if semester is not None and str(semester).strip():
                subj.semester = str(semester).strip()
            if status is not None:
                subj.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_SUBJECT", f"id={subj.subject_id}, code={subj.subject_code}, status={subj.status}")
            return True, f"Subject '{clean_name}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def assign_faculty(
    auth_ctx: AuthContext,
    faculty_id: int,
    class_id: int,
    subject_id: int,
    db_url: str | None = None,
) -> int:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        fac = session.get(User, int(faculty_id))
        cg = session.get(ClassGroup, int(class_id))
        subj = session.get(Subject, int(subject_id))
        if not fac or not cg or not subj:
            raise ValueError("Faculty, Class, or Subject not found.")
        if normalize_role(fac.role) != "faculty":
            raise ValueError("Selected user is not a Faculty account.")
        if fac.status != "active":
            raise ValueError("Cannot assign an inactive Faculty account.")
        enforce_college_scope(actor, int(fac.college_id or -1))
        enforce_college_scope(actor, cg.college_id)
        enforce_college_scope(actor, subj.college_id)
        cls_c = session.get(Course, int(cg.course_id))
        sub_c = session.get(Course, int(subj.course_id))
        enforce_department_scope(session, actor, int(cls_c.department_id if cls_c else -1))
        enforce_department_scope(session, actor, int(sub_c.department_id if sub_c else -1))

        existing = session.execute(
            select(FacultyAssignment).where(
                FacultyAssignment.college_id == actor.college_id,
                FacultyAssignment.faculty_id == fac.user_id,
                FacultyAssignment.class_id == cg.class_id,
                FacultyAssignment.subject_id == subj.subject_id,
            )
        ).scalar_one_or_none()
        if existing:
            return existing.assignment_id

        fa = FacultyAssignment(
            college_id=int(actor.college_id),
            faculty_id=fac.user_id,
            class_id=cg.class_id,
            subject_id=subj.subject_id,
        )
        session.add(fa)
        session.flush()
        log_audit(
            session,
            actor.user_id,
            actor.college_id,
            "ASSIGN_FACULTY",
            f"faculty={fac.username}, class={cg.class_name}, subject={subj.subject_name}",
        )
        return fa.assignment_id


def revoke_faculty_assignment(
    auth_ctx: AuthContext,
    assignment_id: int,
    db_url: str | None = None,
) -> bool:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        fa = session.get(FacultyAssignment, int(assignment_id))
        if not fa:
            return False
        enforce_college_scope(actor, fa.college_id)
        enforce_faculty_assignment(session, actor, int(fa.class_id), int(fa.subject_id))
        log_audit(
            session,
            actor.user_id,
            actor.college_id,
            "REVOKE_FACULTY_ASSIGNMENT",
            f"assignment_id={fa.assignment_id}, faculty_id={fa.faculty_id}, class_id={fa.class_id}, subject_id={fa.subject_id}",
        )
        session.delete(fa)
        return True


def list_departments_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = select(Department).where(Department.college_id == int(actor.college_id))
        if normalize_role(actor.role) == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        rows = session.execute(stmt.order_by(Department.department_name)).scalars().all()
        return pd.DataFrame([
            {
                "department_id": d.department_id,
                "college_id": d.college_id,
                "department_name": d.department_name,
                "department_code": getattr(d, "department_code", None) or "",
                "status": getattr(d, "status", "active"),
            }
            for d in rows
        ])


def list_courses_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                Course.course_id,
                Course.college_id,
                Course.department_id,
                Department.department_name,
                func.coalesce(Department.department_code, "").label("department_code"),
                Course.course_name,
                Course.duration_years,
                Course.total_semesters,
                Course.status,
            )
            .join(Department, Department.department_id == Course.department_id)
            .where(Course.college_id == int(actor.college_id))
        )
        if normalize_role(actor.role) == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        stmt = stmt.order_by(Department.department_name, Course.course_name)
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def list_academic_sessions_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        rows = session.execute(
            select(AcademicSession)
            .where(AcademicSession.college_id == int(actor.college_id))
            .order_by(AcademicSession.is_current.desc(), AcademicSession.session_id.desc())
        ).scalars().all()
        return pd.DataFrame([
            {
                "session_id": s.session_id,
                "college_id": s.college_id,
                "session_name": s.session_name,
                "academic_year": getattr(s, "academic_year", None) or s.session_name,
                "start_date": s.start_date or "",
                "end_date": s.end_date or "",
                "status": getattr(s, "status", "active"),
                "is_current": bool(getattr(s, "is_current", False)),
            }
            for s in rows
        ])


def create_semester_config(
    auth_ctx: AuthContext,
    session_id: int,
    semester_number: int,
    semester_name: str,
    term_type: str = "Odd",
    course_id: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str = "active",
    db_url: str | None = None,
) -> int:
    clean_name = str(semester_name or "").strip()
    if not clean_name:
        raise ValueError("Semester name is required.")
    sem_num = int(semester_number)
    if sem_num < 1 or sem_num > 16:
        raise ValueError("Semester number must be between 1 and 16.")
    if term_type not in ("Odd", "Even", "Summer", "Annual"):
        raise ValueError("Term type must be Odd, Even, Summer, or Annual.")
    if status not in ("active", "upcoming", "completed", "inactive"):
        raise ValueError("Invalid semester status.")
    s_clean, e_clean = _validate_date_range(start_date, end_date, "Semester Start Date", "Semester End Date")
    clean_cid = int(course_id) if course_id else None

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        acad_sess = session.get(AcademicSession, int(session_id))
        if not acad_sess:
            raise ValueError("Academic session not found.")
        enforce_college_scope(actor, acad_sess.college_id)
        if clean_cid is not None:
            crs = session.get(Course, clean_cid)
            if not crs:
                raise ValueError("Course not found.")
            enforce_college_scope(actor, crs.college_id)

        dup_stmt = select(SemesterConfig).where(
            SemesterConfig.college_id == int(actor.college_id),
            SemesterConfig.session_id == acad_sess.session_id,
            SemesterConfig.course_id == clean_cid,
            func.lower(SemesterConfig.semester_name) == clean_name.lower(),
        )
        dup = session.execute(dup_stmt).scalar_one_or_none()
        if dup:
            raise ValueError(f"Semester '{clean_name}' already exists for this session and scope.")

        cfg = SemesterConfig(
            college_id=int(actor.college_id),
            session_id=acad_sess.session_id,
            course_id=clean_cid,
            semester_number=sem_num,
            semester_name=clean_name,
            term_type=term_type,
            start_date=s_clean,
            end_date=e_clean,
            status=status,
            created_at=utcnow_str(),
        )
        session.add(cfg)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_SEMESTER_CONFIG", f"{clean_name} (#{sem_num}, {status})")
        return cfg.semester_config_id


def update_semester_config(
    auth_ctx: AuthContext,
    semester_config_id: int,
    semester_name: str,
    semester_number: int | None = None,
    term_type: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_name = str(semester_name or "").strip()
    if not clean_name:
        return False, "Semester name is required."
    if status is not None and status not in ("active", "upcoming", "completed", "inactive"):
        return False, "Status must be active, upcoming, completed, or inactive."
    if term_type is not None and term_type not in ("Odd", "Even", "Summer", "Annual"):
        return False, "Term type must be Odd, Even, Summer, or Annual."
    if semester_number is not None and (int(semester_number) < 1 or int(semester_number) > 16):
        return False, "Semester number must be between 1 and 16."
    try:
        s_clean, e_clean = _validate_date_range(start_date, end_date, "Semester Start Date", "Semester End Date")
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            cfg = session.get(SemesterConfig, int(semester_config_id))
            if not cfg:
                return False, "Semester configuration not found."
            enforce_college_scope(actor, cfg.college_id)
            dup = session.execute(
                select(SemesterConfig).where(
                    SemesterConfig.college_id == int(actor.college_id),
                    SemesterConfig.session_id == cfg.session_id,
                    SemesterConfig.course_id == cfg.course_id,
                    func.lower(SemesterConfig.semester_name) == clean_name.lower(),
                    SemesterConfig.semester_config_id != cfg.semester_config_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Semester '{clean_name}' already exists for this session and scope."
            cfg.semester_name = clean_name
            if semester_number is not None:
                cfg.semester_number = int(semester_number)
            if term_type is not None:
                cfg.term_type = term_type
            cfg.start_date = s_clean
            cfg.end_date = e_clean
            if status is not None:
                cfg.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_SEMESTER_CONFIG", f"id={cfg.semester_config_id}, name={clean_name}, status={cfg.status}")
            return True, f"Semester '{clean_name}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def list_semester_configs_df(auth_ctx: AuthContext, session_id: int | None = None, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                SemesterConfig.semester_config_id,
                SemesterConfig.college_id,
                SemesterConfig.session_id,
                AcademicSession.session_name,
                SemesterConfig.course_id,
                func.coalesce(Course.course_name, "College-Wide").label("course_name"),
                SemesterConfig.semester_number,
                SemesterConfig.semester_name,
                SemesterConfig.term_type,
                func.coalesce(SemesterConfig.start_date, "").label("start_date"),
                func.coalesce(SemesterConfig.end_date, "").label("end_date"),
                SemesterConfig.status,
            )
            .join(AcademicSession, AcademicSession.session_id == SemesterConfig.session_id)
            .outerjoin(Course, Course.course_id == SemesterConfig.course_id)
            .where(SemesterConfig.college_id == int(actor.college_id))
        )
        if session_id is not None:
            stmt = stmt.where(SemesterConfig.session_id == int(session_id))
        stmt = stmt.order_by(AcademicSession.session_id.desc(), SemesterConfig.semester_number, SemesterConfig.semester_name)
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def create_exam_policy(
    auth_ctx: AuthContext,
    session_id: int,
    exam_type: str,
    max_marks: float,
    passing_marks: float,
    weightage_pct: float = 100.0,
    assessment_structure: str = "",
    policy_notes: str = "",
    effective_from: str | None = None,
    course_id: int | None = None,
    db_url: str | None = None,
) -> int:
    clean_type = str(exam_type or "").strip()
    if not clean_type:
        raise ValueError("Examination type is required.")
    mx = float(max_marks)
    pm = float(passing_marks)
    wt = float(weightage_pct)
    if mx <= 0:
        raise ValueError("Maximum marks must be greater than 0.")
    if pm < 0 or pm > mx:
        raise ValueError(f"Passing marks ({pm}) must be between 0 and maximum marks ({mx}).")
    if wt < 0 or wt > 100:
        raise ValueError("Weightage percentage must be between 0 and 100.")
    eff_clean = _validate_iso_date(effective_from, "Effective From Date", required=False)
    clean_cid = int(course_id) if course_id else None

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        acad_sess = session.get(AcademicSession, int(session_id))
        if not acad_sess:
            raise ValueError("Academic session not found.")
        enforce_college_scope(actor, acad_sess.college_id)
        if clean_cid is not None:
            crs = session.get(Course, clean_cid)
            if not crs:
                raise ValueError("Course not found.")
            enforce_college_scope(actor, crs.college_id)

        dup = session.execute(
            select(ExamPolicy).where(
                ExamPolicy.college_id == int(actor.college_id),
                ExamPolicy.session_id == acad_sess.session_id,
                ExamPolicy.course_id == clean_cid,
                func.lower(ExamPolicy.exam_type) == clean_type.lower(),
            )
        ).scalar_one_or_none()
        if dup:
            raise ValueError(f"Examination policy '{clean_type}' already exists for this session and scope.")

        pol = ExamPolicy(
            college_id=int(actor.college_id),
            session_id=acad_sess.session_id,
            course_id=clean_cid,
            exam_type=clean_type,
            assessment_structure=str(assessment_structure or "").strip(),
            max_marks=mx,
            passing_marks=pm,
            weightage_pct=wt,
            policy_notes=str(policy_notes or "").strip(),
            effective_from=eff_clean,
            status="active",
            created_at=utcnow_str(),
        )
        session.add(pol)
        session.flush()
        log_audit(
            session,
            actor.user_id,
            actor.college_id,
            "CREATE_EXAM_POLICY",
            f"session={acad_sess.session_name}, exam_type={clean_type}, max={mx}, pass={pm}, wt={wt}%",
        )
        return pol.exam_policy_id


def update_exam_policy(
    auth_ctx: AuthContext,
    exam_policy_id: int,
    exam_type: str,
    max_marks: float,
    passing_marks: float,
    weightage_pct: float = 100.0,
    assessment_structure: str = "",
    policy_notes: str = "",
    effective_from: str | None = None,
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_type = str(exam_type or "").strip()
    if not clean_type:
        return False, "Examination type is required."
    if status is not None and status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    try:
        mx = float(max_marks)
        pm = float(passing_marks)
        wt = float(weightage_pct)
        if mx <= 0:
            return False, "Maximum marks must be greater than 0."
        if pm < 0 or pm > mx:
            return False, f"Passing marks ({pm}) must be between 0 and maximum marks ({mx})."
        if wt < 0 or wt > 100:
            return False, "Weightage percentage must be between 0 and 100."
        eff_clean = _validate_iso_date(effective_from, "Effective From Date", required=False)

        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            pol = session.get(ExamPolicy, int(exam_policy_id))
            if not pol:
                return False, "Examination policy not found."
            enforce_college_scope(actor, pol.college_id)
            dup = session.execute(
                select(ExamPolicy).where(
                    ExamPolicy.college_id == int(actor.college_id),
                    ExamPolicy.session_id == pol.session_id,
                    ExamPolicy.course_id == pol.course_id,
                    func.lower(ExamPolicy.exam_type) == clean_type.lower(),
                    ExamPolicy.exam_policy_id != pol.exam_policy_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Examination policy '{clean_type}' already exists for this session and scope."
            pol.exam_type = clean_type
            pol.max_marks = mx
            pol.passing_marks = pm
            pol.weightage_pct = wt
            pol.assessment_structure = str(assessment_structure or "").strip()
            pol.policy_notes = str(policy_notes or "").strip()
            pol.effective_from = eff_clean
            if status is not None:
                pol.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_EXAM_POLICY", f"id={pol.exam_policy_id}, type={clean_type}, status={pol.status}")
            return True, f"Examination policy '{clean_type}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def list_exam_policies_df(auth_ctx: AuthContext, session_id: int | None = None, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                ExamPolicy.exam_policy_id,
                ExamPolicy.college_id,
                ExamPolicy.session_id,
                AcademicSession.session_name,
                ExamPolicy.course_id,
                func.coalesce(Course.course_name, "All Programs (College-Wide)").label("course_name"),
                ExamPolicy.exam_type,
                ExamPolicy.assessment_structure,
                ExamPolicy.max_marks,
                ExamPolicy.passing_marks,
                ExamPolicy.weightage_pct,
                ExamPolicy.policy_notes,
                func.coalesce(ExamPolicy.effective_from, "").label("effective_from"),
                ExamPolicy.status,
            )
            .join(AcademicSession, AcademicSession.session_id == ExamPolicy.session_id)
            .outerjoin(Course, Course.course_id == ExamPolicy.course_id)
            .where(ExamPolicy.college_id == int(actor.college_id))
        )
        if session_id is not None:
            stmt = stmt.where(ExamPolicy.session_id == int(session_id))
        stmt = stmt.order_by(AcademicSession.session_id.desc(), ExamPolicy.exam_type)
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def create_calendar_event(
    auth_ctx: AuthContext,
    session_id: int,
    event_title: str,
    event_category: str,
    start_date: str,
    end_date: str | None = None,
    course_id: int | None = None,
    semester_name: str | None = None,
    description: str = "",
    status: str = "scheduled",
    db_url: str | None = None,
) -> int:
    clean_title = str(event_title or "").strip()
    if not clean_title:
        raise ValueError("Event title is required.")
    if event_category not in ("Exam Schedule", "Academic Event", "Submission Deadline", "Term Milestone", "Holiday"):
        raise ValueError("Invalid calendar event category.")
    if status not in ("scheduled", "completed", "cancelled"):
        raise ValueError("Status must be scheduled, completed, or cancelled.")
    s_clean = _validate_iso_date(start_date, "Start Date", required=True)
    _, e_clean = _validate_date_range(s_clean, end_date or s_clean, "Start Date", "End Date")
    clean_cid = int(course_id) if course_id else None
    clean_sem = str(semester_name or "").strip() or None

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        acad_sess = session.get(AcademicSession, int(session_id))
        if not acad_sess:
            raise ValueError("Academic session not found.")
        enforce_college_scope(actor, acad_sess.college_id)
        if clean_cid is not None:
            crs = session.get(Course, clean_cid)
            if not crs:
                raise ValueError("Course not found.")
            enforce_college_scope(actor, crs.college_id)

        dup = session.execute(
            select(AcademicCalendarEvent).where(
                AcademicCalendarEvent.college_id == int(actor.college_id),
                AcademicCalendarEvent.session_id == acad_sess.session_id,
                func.lower(AcademicCalendarEvent.event_title) == clean_title.lower(),
                AcademicCalendarEvent.start_date == s_clean,
            )
        ).scalar_one_or_none()
        if dup:
            raise ValueError(f"Calendar event '{clean_title}' on {s_clean} already exists.")

        ev = AcademicCalendarEvent(
            college_id=int(actor.college_id),
            session_id=acad_sess.session_id,
            course_id=clean_cid,
            semester_name=clean_sem,
            event_title=clean_title,
            event_category=event_category,
            start_date=s_clean,
            end_date=e_clean,
            description=str(description or "").strip(),
            status=status,
            created_at=utcnow_str(),
        )
        session.add(ev)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "CREATE_CALENDAR_EVENT", f"{event_category}: {clean_title} ({s_clean})")
        return ev.event_id


def update_calendar_event(
    auth_ctx: AuthContext,
    event_id: int,
    event_title: str,
    event_category: str,
    start_date: str,
    end_date: str | None = None,
    description: str = "",
    status: str | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    clean_title = str(event_title or "").strip()
    if not clean_title:
        return False, "Event title is required."
    if event_category not in ("Exam Schedule", "Academic Event", "Submission Deadline", "Term Milestone", "Holiday"):
        return False, "Invalid calendar event category."
    if status is not None and status not in ("scheduled", "completed", "cancelled"):
        return False, "Status must be scheduled, completed, or cancelled."
    try:
        s_clean = _validate_iso_date(start_date, "Start Date", required=True)
        _, e_clean = _validate_date_range(s_clean, end_date or s_clean, "Start Date", "End Date")
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            require_roles(actor, ["college_admin"])
            ev = session.get(AcademicCalendarEvent, int(event_id))
            if not ev:
                return False, "Calendar event not found."
            enforce_college_scope(actor, ev.college_id)
            dup = session.execute(
                select(AcademicCalendarEvent).where(
                    AcademicCalendarEvent.college_id == int(actor.college_id),
                    AcademicCalendarEvent.session_id == ev.session_id,
                    func.lower(AcademicCalendarEvent.event_title) == clean_title.lower(),
                    AcademicCalendarEvent.start_date == s_clean,
                    AcademicCalendarEvent.event_id != ev.event_id,
                )
            ).scalar_one_or_none()
            if dup:
                return False, f"Calendar event '{clean_title}' on {s_clean} already exists."
            ev.event_title = clean_title
            ev.event_category = event_category
            ev.start_date = s_clean
            ev.end_date = e_clean
            ev.description = str(description or "").strip()
            if status is not None:
                ev.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_CALENDAR_EVENT", f"id={ev.event_id}, title={clean_title}, status={ev.status}")
            return True, f"Calendar event '{clean_title}' updated."
    except PermissionError:
        raise
    except Exception as exc:
        return False, str(exc)


def list_calendar_events_df(auth_ctx: AuthContext, session_id: int | None = None, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                AcademicCalendarEvent.event_id,
                AcademicCalendarEvent.college_id,
                AcademicCalendarEvent.session_id,
                AcademicSession.session_name,
                AcademicCalendarEvent.course_id,
                func.coalesce(Course.course_name, "College-Wide").label("course_name"),
                func.coalesce(AcademicCalendarEvent.semester_name, "All Semesters").label("semester_name"),
                AcademicCalendarEvent.event_title,
                AcademicCalendarEvent.event_category,
                AcademicCalendarEvent.start_date,
                func.coalesce(AcademicCalendarEvent.end_date, "").label("end_date"),
                AcademicCalendarEvent.description,
                AcademicCalendarEvent.status,
            )
            .join(AcademicSession, AcademicSession.session_id == AcademicCalendarEvent.session_id)
            .outerjoin(Course, Course.course_id == AcademicCalendarEvent.course_id)
            .where(AcademicCalendarEvent.college_id == int(actor.college_id))
        )
        if session_id is not None:
            stmt = stmt.where(AcademicCalendarEvent.session_id == int(session_id))
        stmt = stmt.order_by(AcademicCalendarEvent.start_date, AcademicCalendarEvent.event_id.desc())
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def list_class_groups_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                ClassGroup.class_id,
                ClassGroup.college_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                ClassGroup.status,
                ClassGroup.course_id,
                Course.course_name,
                Department.department_id,
                Department.department_name,
                ClassGroup.session_id,
                AcademicSession.session_name,
            )
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .where(ClassGroup.college_id == int(actor.college_id))
        )
        if normalize_role(actor.role) == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        stmt = stmt.order_by(AcademicSession.session_name.desc(), Course.course_name, ClassGroup.semester, ClassGroup.section)
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def list_subjects_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        stmt = (
            select(
                Subject.subject_id,
                Subject.college_id,
                Subject.course_id,
                Course.course_name,
                Department.department_id,
                Department.department_name,
                Subject.semester,
                Subject.subject_name,
                Subject.subject_code,
                Subject.status,
            )
            .join(Course, Course.course_id == Subject.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .where(Subject.college_id == int(actor.college_id))
        )
        if normalize_role(actor.role) == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        stmt = stmt.order_by(Course.course_name, Subject.semester, Subject.subject_name)
        return pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])


def list_students_directory_df(
    auth_ctx: AuthContext,
    class_id: int | None = None,
    department_id: int | None = None,
    status_filter: str | None = None,
    search_query: str | None = None,
    db_url: str | None = None,
) -> pd.DataFrame:
    """List Student master directory records scoped by role (Principal: college, HOD: dept, Faculty: assigned classes)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        role = normalize_role(actor.role)
        stmt = (
            select(
                Student.student_id,
                Student.college_id,
                Student.class_id,
                Student.student_code,
                Student.student_name,
                Student.status,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Course.course_id,
                Course.course_name,
                Department.department_id,
                Department.department_name,
                AcademicSession.session_name,
                func.count(AcademicRecord.record_id).label("record_count"),
            )
            .join(ClassGroup, ClassGroup.class_id == Student.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .outerjoin(AcademicRecord, AcademicRecord.student_id == Student.student_id)
            .where(Student.college_id == int(actor.college_id))
        )
        if role == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        elif role == "faculty":
            assigned_cls_ids = [
                int(r[0])
                for r in session.execute(
                    select(FacultyAssignment.class_id).where(
                        FacultyAssignment.college_id == int(actor.college_id),
                        FacultyAssignment.faculty_id == int(actor.user_id),
                    )
                ).all()
            ]
            if not assigned_cls_ids:
                return pd.DataFrame()
            stmt = stmt.where(Student.class_id.in_(assigned_cls_ids))
        elif department_id is not None:
            stmt = stmt.where(Department.department_id == int(department_id))

        if class_id is not None:
            stmt = stmt.where(Student.class_id == int(class_id))
        if status_filter in ("active", "inactive"):
            stmt = stmt.where(Student.status == status_filter)

        stmt = stmt.group_by(
            Student.student_id,
            Student.college_id,
            Student.class_id,
            Student.student_code,
            Student.student_name,
            Student.status,
            ClassGroup.class_name,
            ClassGroup.semester,
            ClassGroup.section,
            Course.course_id,
            Course.course_name,
            Department.department_id,
            Department.department_name,
            AcademicSession.session_name,
        ).order_by(ClassGroup.class_name, Student.student_code)

        df = pd.DataFrame([dict(r) for r in session.execute(stmt).mappings().all()])
        if not df.empty and search_query and str(search_query).strip():
            q = str(search_query).strip().lower()
            mask = (
                df["student_code"].astype(str).str.lower().str.contains(q, na=False)
                | df["student_name"].astype(str).str.lower().str.contains(q, na=False)
            )
            df = df[mask].reset_index(drop=True)
        return df


def create_or_update_student(
    auth_ctx: AuthContext,
    class_id: int,
    student_code: str,
    student_name: str,
    status: str = "active",
    student_id: int | None = None,
    db_url: str | None = None,
) -> dict:
    """Add or update a Student master record inside Principal/HOD authorized scope."""
    raw_code = str(student_code or "").strip()
    clean_name = str(student_name or "").strip()
    if not raw_code:
        raise ValueError("Student ID / Enrollment code is required.")
    if len(clean_name) < 2:
        raise ValueError("Student name must be at least 2 characters.")
    if status not in ("active", "inactive"):
        raise ValueError("Status must be 'active' or 'inactive'.")

    anon_code = anonymize_student_code(raw_code)
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        cg = session.get(ClassGroup, int(class_id))
        if not cg:
            raise ValueError("Selected Class not found.")
        enforce_college_scope(actor, cg.college_id)
        course = session.get(Course, int(cg.course_id))
        enforce_department_scope(session, actor, int(course.department_id if course else -1))

        if student_id is not None:
            st_obj = session.get(Student, int(student_id))
            if not st_obj:
                raise ValueError("Student record not found.")
            enforce_college_scope(actor, st_obj.college_id)
            cur_cg = session.get(ClassGroup, int(st_obj.class_id))
            cur_crs = session.get(Course, int(cur_cg.course_id)) if cur_cg else None
            enforce_department_scope(session, actor, int(cur_crs.department_id if cur_crs else -1))
            dup = session.execute(
                select(Student).where(
                    Student.college_id == actor.college_id,
                    Student.class_id == cg.class_id,
                    Student.student_code == anon_code,
                    Student.student_id != st_obj.student_id,
                )
            ).scalar_one_or_none()
            if dup:
                raise ValueError(f"Student code '{anon_code}' already exists in {cg.class_name}.")
            st_obj.class_id = cg.class_id
            st_obj.student_code = anon_code
            st_obj.student_name = clean_name
            st_obj.status = status
            log_audit(session, actor.user_id, actor.college_id, "UPDATE_STUDENT", f"id={st_obj.student_id}, code={anon_code}, status={status}")
        else:
            dup = session.execute(
                select(Student).where(
                    Student.college_id == actor.college_id,
                    Student.class_id == cg.class_id,
                    Student.student_code == anon_code,
                )
            ).scalar_one_or_none()
            if dup:
                raise ValueError(f"Student '{anon_code}' is already enrolled in {cg.class_name}.")
            st_obj = Student(
                college_id=int(actor.college_id),
                class_id=cg.class_id,
                student_code=anon_code,
                student_name=clean_name,
                status=status,
            )
            session.add(st_obj)
            session.flush()
            log_audit(session, actor.user_id, actor.college_id, "CREATE_STUDENT", f"id={st_obj.student_id}, code={anon_code}, class={cg.class_name}")

        return {
            "student_id": int(st_obj.student_id),
            "student_code": st_obj.student_code,
            "student_name": st_obj.student_name,
            "class_id": int(st_obj.class_id),
            "status": st_obj.status,
        }


def transfer_student_class(
    auth_ctx: AuthContext,
    student_id: int,
    target_class_id: int,
    db_url: str | None = None,
) -> dict:
    """Transfer a student to another class/section (HOD restricted to transfers inside own department)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        st_obj = session.get(Student, int(student_id))
        target_cg = session.get(ClassGroup, int(target_class_id))
        if not st_obj or not target_cg:
            raise ValueError("Student or target Class not found.")
        enforce_college_scope(actor, st_obj.college_id)
        enforce_college_scope(actor, target_cg.college_id)

        src_cg = session.get(ClassGroup, int(st_obj.class_id))
        src_crs = session.get(Course, int(src_cg.course_id)) if src_cg else None
        tgt_crs = session.get(Course, int(target_cg.course_id))
        enforce_department_scope(session, actor, int(src_crs.department_id if src_crs else -1))
        enforce_department_scope(session, actor, int(tgt_crs.department_id if tgt_crs else -1))

        dup = session.execute(
            select(Student).where(
                Student.college_id == actor.college_id,
                Student.class_id == target_cg.class_id,
                Student.student_code == st_obj.student_code,
                Student.student_id != st_obj.student_id,
            )
        ).scalar_one_or_none()
        if dup:
            raise ValueError(f"Student '{st_obj.student_code}' already exists in target class '{target_cg.class_name}'.")

        old_cls = st_obj.class_id
        st_obj.class_id = target_cg.class_id
        log_audit(session, actor.user_id, actor.college_id, "TRANSFER_STUDENT", f"student={st_obj.student_code}, from={old_cls}, to={target_cg.class_id}")
        return {
            "student_id": int(st_obj.student_id),
            "student_code": st_obj.student_code,
            "class_id": int(st_obj.class_id),
            "class_name": target_cg.class_name,
        }


def update_student_status(
    auth_ctx: AuthContext,
    student_id: int,
    new_status: str,
    db_url: str | None = None,
) -> tuple[bool, str]:
    if new_status not in ("active", "inactive"):
        return False, "Status must be 'active' or 'inactive'."
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        st_obj = session.get(Student, int(student_id))
        if not st_obj:
            return False, "Student not found."
        enforce_college_scope(actor, st_obj.college_id)
        cg = session.get(ClassGroup, int(st_obj.class_id))
        crs = session.get(Course, int(cg.course_id)) if cg else None
        enforce_department_scope(session, actor, int(crs.department_id if crs else -1))
        st_obj.status = new_status
        log_audit(session, actor.user_id, actor.college_id, "UPDATE_STUDENT_STATUS", f"student={st_obj.student_code}, status={new_status}")
        return True, f"Student '{st_obj.student_code}' marked {new_status}."


def bulk_import_student_roster(
    auth_ctx: AuthContext,
    class_id: int,
    df: pd.DataFrame,
    db_url: str | None = None,
) -> dict:
    """Import/upsert a Student Master roster CSV/Excel sheet into a target class safely."""
    if df is None or df.empty:
        return {"inserted": 0, "updated": 0, "errors": ["Uploaded file has no rows."]}

    cols_l = {str(c).strip().lower(): c for c in df.columns}
    id_col = next((orig for low, orig in cols_l.items() if any(k in low for k in ("student_id", "student id", "roll", "enrollment", "code", "id"))), None)
    name_col = next((orig for low, orig in cols_l.items() if "name" in low and "class" not in low), None)
    if id_col is None:
        return {"inserted": 0, "updated": 0, "errors": ["Missing a Student ID / Roll / Enrollment column."]}

    inserted = 0
    updated = 0
    errors: list[str] = []
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod"])
        cg = session.get(ClassGroup, int(class_id))
        if not cg:
            raise ValueError("Target class not found.")
        enforce_college_scope(actor, cg.college_id)
        crs = session.get(Course, int(cg.course_id))
        enforce_department_scope(session, actor, int(crs.department_id if crs else -1))

        batch_anon_to_raw: dict[str, str] = {}
        for idx, row in df.iterrows():
            raw_id = str(row.get(id_col, "") or "").strip()
            if not raw_id or raw_id.lower() in ("nan", "none"):
                errors.append(f"Row {idx + 1}: Blank Student ID.")
                continue
            anon_code = anonymize_student_code(raw_id)
            if anon_code in batch_anon_to_raw and batch_anon_to_raw[anon_code] != raw_id:
                errors.append(
                    f"Row {idx + 1}: Anonymization collision '{anon_code}' between '{batch_anon_to_raw[anon_code]}' and '{raw_id}'. Skipped to prevent student merge."
                )
                continue
            batch_anon_to_raw[anon_code] = raw_id
            raw_name = str(row.get(name_col, "") or "").strip() if name_col else ""
            clean_name = raw_name if (raw_name and raw_name.lower() != "nan") else f"Student {anon_code}"

            existing = session.execute(
                select(Student).where(
                    Student.college_id == actor.college_id,
                    Student.class_id == cg.class_id,
                    Student.student_code == anon_code,
                )
            ).scalar_one_or_none()
            if existing:
                if raw_name and raw_name.lower() != "nan":
                    existing.student_name = clean_name
                existing.status = "active"
                updated += 1
            else:
                session.add(
                    Student(
                        college_id=int(actor.college_id),
                        class_id=cg.class_id,
                        student_code=anon_code,
                        student_name=clean_name,
                        status="active",
                    )
                )
                inserted += 1
        log_audit(session, actor.user_id, actor.college_id, "BULK_IMPORT_STUDENTS", f"class_id={cg.class_id}, inserted={inserted}, updated={updated}")
    return {"inserted": inserted, "updated": updated, "errors": errors}


def list_accessible_assignments_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty"])
        role = normalize_role(actor.role)
        stmt = (
            select(
                FacultyAssignment.assignment_id,
                FacultyAssignment.faculty_id,
                User.username.label("faculty_username"),
                User.name.label("faculty_name"),
                User.status.label("faculty_status"),
                Department.department_id,
                Department.department_name,
                Course.course_id,
                Course.course_name,
                AcademicSession.session_id,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(User, User.user_id == FacultyAssignment.faculty_id)
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == int(actor.college_id))
            .order_by(AcademicSession.session_name.desc(), Course.course_name, ClassGroup.semester, ClassGroup.class_name, Subject.subject_name)
        )
        if role == "hod":
            stmt = stmt.where(Department.department_id == int(actor.department_id))
        elif role == "faculty":
            stmt = stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))
        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def get_hod_portal_overview_data(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    """Strictly department-scoped metrics, rosters, faculty workload & interventions for HOD."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["hod", "college_admin"])
        role = normalize_role(actor.role)
        dept_id = int(actor.department_id) if actor.department_id is not None else None
        if role == "hod" and dept_id is None:
            raise PermissionError("HOD account is not assigned to any department.")

        dept_row = session.get(Department, dept_id) if dept_id is not None else None
        college = session.get(College, int(actor.college_id))

        rec_stmt = (
            select(
                AcademicRecord.record_id,
                Student.student_code.label("student_id"),
                Student.student_name,
                Department.department_id,
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_name,
                ClassGroup.semester,
                Subject.subject_name,
                Subject.subject_code,
                User.name.label("faculty_name"),
                AcademicRecord.attendance,
                AcademicRecord.internal_1,
                AcademicRecord.internal_2,
                AcademicRecord.assignment_marks.label("assignment"),
                AcademicRecord.practical_marks.label("practical"),
                AcademicRecord.overall_score,
                AcademicRecord.category,
                AcademicRecord.recovery_plan,
                AcademicRecord.updated_at,
            )
            .join(Upload, Upload.upload_id == AcademicRecord.upload_id)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .join(ClassGroup, ClassGroup.class_id == Student.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
            .join(User, User.user_id == Upload.faculty_id)
            .where(AcademicRecord.college_id == int(actor.college_id))
        )
        if dept_id is not None:
            rec_stmt = rec_stmt.where(Department.department_id == dept_id)
        records_df = pd.DataFrame([dict(r) for r in session.execute(rec_stmt).mappings().all()])

        int_stmt = (
            select(
                Intervention.id,
                Intervention.student_id,
                Intervention.subject,
                Intervention.faculty_name,
                Intervention.action_plan,
                Intervention.status,
                Intervention.baseline_overall,
                Intervention.latest_overall,
                Intervention.follow_up_date,
                Department.department_id,
            )
            .outerjoin(ClassGroup, ClassGroup.class_id == Intervention.class_id)
            .outerjoin(Course, Course.course_id == ClassGroup.course_id)
            .outerjoin(Department, Department.department_id == Course.department_id)
            .where(Intervention.college_id == int(actor.college_id))
        )
        if dept_id is not None:
            int_stmt = int_stmt.where(Department.department_id == dept_id)
        interventions_df = pd.DataFrame([dict(r) for r in session.execute(int_stmt.order_by(Intervention.updated_at.desc())).mappings().all()])

        return {
            "college_name": college.college_name if college else "SISTec-R",
            "department_id": dept_id,
            "department_name": dept_row.department_name if dept_row else "All Departments",
            "records_df": records_df,
            "interventions_df": interventions_df,
            "total_records": int(len(records_df)),
            "good_count": int((records_df["category"] == "Good").sum()) if not records_df.empty else 0,
            "avg_count": int((records_df["category"] == "Average").sum()) if not records_df.empty else 0,
            "risk_count": int((records_df["category"] == "At Risk").sum()) if not records_df.empty else 0,
        }


def get_faculty_profile_info(auth_ctx: AuthContext, db_url: str | None = None) -> dict:
    """Return read-only profile, college, derived departments, and assignment summary for an authenticated faculty member."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)

        user_row = session.get(User, int(actor.user_id))
        college_row = session.get(College, int(actor.college_id)) if actor.college_id is not None else None

        assign_stmt = (
            select(
                FacultyAssignment.assignment_id,
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == int(actor.college_id))
            .order_by(AcademicSession.session_name.desc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        assign_rows = [dict(r) for r in session.execute(assign_stmt).mappings().all()]
        assign_df = pd.DataFrame(assign_rows)

        assigned_class_ids = sorted({int(r["class_id"]) for r in assign_rows})
        student_count = 0
        if assigned_class_ids:
            student_count = int(
                session.execute(
                    select(func.count(Student.student_id)).where(
                        Student.college_id == int(actor.college_id),
                        Student.class_id.in_(assigned_class_ids),
                        Student.status == "active",
                    )
                ).scalar()
                or 0
            )

        default_prefs = {
            "at_risk_alerts": True,
            "mentoring_reminders": True,
            "upload_summaries": True,
            "weekly_digest": False,
        }
        try:
            stored_prefs = json.loads(user_row.notification_prefs) if (user_row and user_row.notification_prefs) else {}
            if not isinstance(stored_prefs, dict):
                stored_prefs = {}
        except Exception:
            stored_prefs = {}
        merged_prefs = {k: bool(stored_prefs.get(k, v)) for k, v in default_prefs.items()}

        return {
            "user_id": int(actor.user_id),
            "username": user_row.username if user_row else actor.username,
            "name": user_row.name if user_row else actor.name,
            "email": user_row.email if user_row else (actor.email or ""),
            "role": "Faculty" if role == "faculty" else "College Admin",
            "status": user_row.status if user_row else "active",
            "created_at": user_row.created_at if user_row else "",
            "college_id": int(actor.college_id) if actor.college_id is not None else None,
            "college_name": college_row.college_name if college_row else "N/A",
            "college_code": college_row.college_code if college_row else "N/A",
            "college_address": (college_row.address or "") if college_row else "",
            "college_email": (college_row.email or "") if college_row else "",
            "departments": sorted({r["department_name"] for r in assign_rows if r.get("department_name")}),
            "courses": sorted({r["course_name"] for r in assign_rows if r.get("course_name")}),
            "sessions": sorted({r["session_name"] for r in assign_rows if r.get("session_name")}),
            "assigned_classes_count": len(assigned_class_ids),
            "assigned_subjects_count": len({int(r["subject_id"]) for r in assign_rows}),
            "assigned_students_count": student_count,
            "assignments_df": assign_df,
            "notification_prefs": merged_prefs,
        }


def change_own_password(
    auth_ctx: AuthContext,
    current_password: str,
    new_password: str,
    confirm_password: str,
    db_url: str | None = None,
) -> tuple[bool, str]:
    """Allow an authenticated user (including faculty) to change ONLY their own password."""
    if not current_password or not new_password:
        return False, "Current and new passwords are required."
    if new_password != confirm_password:
        return False, "New password and confirmation do not match."
    if len(new_password) < 8:
        return False, "New password must be at least 8 characters long."
    if current_password == new_password:
        return False, "New password must differ from current password."

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["super_admin", "college_admin", "hod", "faculty"])
        user_row = session.get(User, int(actor.user_id))
        if not user_row or not verify_password(user_row.password_hash, current_password):
            return False, "Current password is incorrect."
        user_row.password_hash = hash_password(new_password)
        user_row.must_change_password = False
        log_audit(session, actor.user_id, actor.college_id, "CHANGE_OWN_PASSWORD", f"user={actor.username}")
        return True, "Password changed successfully."


def update_own_profile_preferences(
    auth_ctx: AuthContext,
    full_name: str | None = None,
    email: str | None = None,
    prefs: dict | None = None,
    db_url: str | None = None,
) -> tuple[bool, str]:
    """Allow an authenticated user to update ONLY display name, email, and notification preferences (never role/college)."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "hod", "faculty", "super_admin"])
        user_row = session.get(User, int(actor.user_id))
        if not user_row:
            return False, "Account not found."

        if full_name is not None:
            clean_name = str(full_name).strip()
            if len(clean_name) < 2:
                return False, "Full name must be at least 2 characters."
            user_row.name = clean_name

        if email is not None:
            clean_email = str(email).strip() or None
            if clean_email:
                dup = session.execute(
                    select(User).where(func.lower(User.email) == clean_email.lower(), User.user_id != user_row.user_id)
                ).scalar_one_or_none()
                if dup:
                    return False, "Email address is already used by another account."
            user_row.email = clean_email

        if prefs is not None:
            allowed_keys = ("at_risk_alerts", "mentoring_reminders", "upload_summaries", "weekly_digest")
            clean_prefs = {k: bool(prefs.get(k, False)) for k in allowed_keys}
            user_row.notification_prefs = json.dumps(clean_prefs)

        log_audit(session, actor.user_id, actor.college_id, "UPDATE_PROFILE_PREFERENCES", f"user={actor.username}")
        return True, "Profile and notification preferences saved."


def get_faculty_dashboard_data(
    auth_ctx: AuthContext,
    session_filter: str = "All Sessions",
    course_filter: str = "All Courses",
    class_filter: str = "All Classes",
    db_url: str | None = None,
) -> dict:
    """
    Return real-time, backend-scoped dashboard metrics and tables for an authenticated
    faculty member (or college admin inspecting within their college).
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)
        thresholds = get_college_thresholds(college_id=cid, db_url=db_url)
        att_risk_limit = float(thresholds.get("attendance_risk", 65.0))
        avg_min = float(thresholds.get("avg_min", 55.0))

        assign_stmt = (
            select(
                FacultyAssignment.assignment_id,
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == cid)
            .order_by(AcademicSession.session_name.desc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        all_assignments = [dict(r) for r in session.execute(assign_stmt).mappings().all()]

        session_options = ["All Sessions"] + sorted(
            {r["session_name"] for r in all_assignments if r.get("session_name")},
            reverse=True,
        )
        after_session = [
            r for r in all_assignments
            if session_filter in (None, "", "All Sessions") or r["session_name"] == session_filter
        ]
        course_options = ["All Courses"] + sorted(
            {r["course_name"] for r in after_session if r.get("course_name")}
        )
        after_course = [
            r for r in after_session
            if course_filter in (None, "", "All Courses") or r["course_name"] == course_filter
        ]
        class_options = ["All Classes"] + sorted(
            {r["class_name"] for r in after_course if r.get("class_name")}
        )
        filtered_assignments = [
            r for r in after_course
            if class_filter in (None, "", "All Classes") or r["class_name"] == class_filter
        ]

        assigned_class_ids = sorted({int(r["class_id"]) for r in filtered_assignments})
        assigned_subject_ids = sorted({int(r["subject_id"]) for r in filtered_assignments})
        assigned_pairs = {(int(r["class_id"]), int(r["subject_id"])) for r in filtered_assignments}

        assigned_students_count = 0
        if assigned_class_ids:
            assigned_students_count = int(
                session.execute(
                    select(func.count(Student.student_id)).where(
                        Student.college_id == cid,
                        Student.class_id.in_(assigned_class_ids),
                        Student.status == "active",
                    )
                ).scalar()
                or 0
            )

        # Uploads in filtered assigned pairs
        uploads_rows = []
        matching_upload_ids = set()
        if assigned_pairs:
            up_stmt = (
                select(
                    Upload.upload_id,
                    Upload.class_id,
                    Upload.subject_id,
                    Upload.file_name.label("dataset_name"),
                    Course.course_name,
                    AcademicSession.session_name,
                    ClassGroup.class_name,
                    ClassGroup.semester,
                    Subject.subject_name.label("subject"),
                    User.username.label("uploaded_by"),
                    Upload.row_count,
                    Upload.good_count,
                    Upload.avg_count,
                    Upload.risk_count,
                    Upload.uploaded_at,
                )
                .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
                .join(Course, Course.course_id == ClassGroup.course_id)
                .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
                .join(Subject, Subject.subject_id == Upload.subject_id)
                .join(User, User.user_id == Upload.faculty_id)
                .where(
                    Upload.college_id == cid,
                    Upload.upload_status == "processed",
                    Upload.class_id.in_(assigned_class_ids),
                )
                .order_by(Upload.upload_id.desc())
            )
            for row in session.execute(up_stmt).mappings().all():
                r_dict = dict(row)
                if (int(r_dict["class_id"]), int(r_dict["subject_id"])) in assigned_pairs:
                    matching_upload_ids.add(int(r_dict["upload_id"]))
                    uploads_rows.append(r_dict)

        recent_uploads_df = pd.DataFrame(uploads_rows[:8])

        # Latest academic records per (student_id, subject_id) within authorized scope
        latest_records_map: dict[tuple[int, int], dict] = {}
        scoped_record_ids = set()
        if assigned_pairs:
            rec_stmt = (
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.upload_id,
                    AcademicRecord.student_id.label("student_pk"),
                    AcademicRecord.subject_id,
                    Upload.class_id,
                    Student.student_code.label("student_id"),
                    ClassGroup.class_name,
                    ClassGroup.semester,
                    Course.course_name,
                    AcademicSession.session_name,
                    Subject.subject_name.label("subject"),
                    AcademicRecord.attendance,
                    AcademicRecord.internal_marks,
                    AcademicRecord.assignment_marks.label("assignment"),
                    AcademicRecord.practical_marks.label("practical"),
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                    AcademicRecord.main_reason,
                    AcademicRecord.recovery_plan,
                    AcademicRecord.updated_at,
                )
                .select_from(AcademicRecord)
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .join(Student, Student.student_id == AcademicRecord.student_id)
                .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
                .join(Course, Course.course_id == ClassGroup.course_id)
                .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
                .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
                .where(
                    AcademicRecord.college_id == cid,
                    Upload.class_id.in_(assigned_class_ids),
                )
                .order_by(AcademicRecord.record_id.desc())
            )
            for row in session.execute(rec_stmt).mappings().all():
                r_dict = dict(row)
                if (int(r_dict["class_id"]), int(r_dict["subject_id"])) not in assigned_pairs:
                    continue
                scoped_record_ids.add(int(r_dict["record_id"]))
                key = (int(r_dict["student_pk"]), int(r_dict["subject_id"]))
                if key not in latest_records_map:
                    latest_records_map[key] = r_dict

        latest_records = list(latest_records_map.values())
        records_df = pd.DataFrame(latest_records)

        # Predictions linked to scoped academic records (or created by this faculty when unfiltered)
        pred_stmt = (
            select(
                Prediction.prediction_id,
                Prediction.record_id,
                Prediction.student_code,
                Prediction.predicted_category,
                Prediction.ml_category,
                Prediction.predicted_final_marks,
                Prediction.confidence,
                Prediction.main_reason,
                Prediction.created_by_user_id,
                Prediction.created_at,
                MLModelRegistry.model_name,
                MLModelRegistry.model_version,
            )
            .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
            .where(Prediction.college_id == cid)
            .order_by(Prediction.prediction_id.desc())
        )
        filters_active = (
            session_filter not in (None, "", "All Sessions")
            or course_filter not in (None, "", "All Courses")
            or class_filter not in (None, "", "All Classes")
        )
        scoped_preds = []
        latest_pred_by_record: dict[int, dict] = {}
        for row in session.execute(pred_stmt).mappings().all():
            p_dict = dict(row)
            rec_id = p_dict.get("record_id")
            if rec_id is not None:
                if int(rec_id) not in scoped_record_ids:
                    continue
                if int(rec_id) not in latest_pred_by_record:
                    latest_pred_by_record[int(rec_id)] = p_dict
                scoped_preds.append(p_dict)
            else:
                if not filters_active and (
                    role == "college_admin" or p_dict.get("created_by_user_id") == int(actor.user_id)
                ):
                    scoped_preds.append(p_dict)

        # Category counts: prioritize latest Prediction category per scoped record when available,
        # falling back to stored AcademicRecord.category so uploaded records and saved predictions stay consistent.
        good_count = 0
        avg_count = 0
        risk_count = 0
        review_rows = []
        for rec in latest_records:
            pred = latest_pred_by_record.get(int(rec["record_id"]))
            effective_cat = (pred["predicted_category"] if pred else rec["category"]) or "Average"
            rec_with_cat = dict(rec)
            rec_with_cat["effective_category"] = effective_cat
            rec_with_cat["prediction_timestamp"] = pred["created_at"] if pred else ""
            if effective_cat == "Good":
                good_count += 1
            elif effective_cat == "At Risk":
                risk_count += 1
            else:
                avg_count += 1

            needs_review = (
                effective_cat == "At Risk"
                or float(rec["attendance"] or 0.0) < att_risk_limit
                or float(rec["overall_score"] or 0.0) < avg_min
            )
            if needs_review:
                reasons = []
                if effective_cat == "At Risk":
                    reasons.append("Predicted At Risk")
                if float(rec["attendance"] or 0.0) < att_risk_limit:
                    reasons.append(f"Attendance {float(rec['attendance']):.0f}% < {att_risk_limit:.0f}%")
                if float(rec["overall_score"] or 0.0) < avg_min:
                    reasons.append(f"Score {float(rec['overall_score']):.1f}% < {avg_min:.0f}%")
                rec_with_cat["review_trigger"] = "; ".join(reasons)
                review_rows.append(rec_with_cat)

        review_rows.sort(key=lambda r: (float(r.get("overall_score") or 0.0), float(r.get("attendance") or 0.0)))
        students_review_df = pd.DataFrame(review_rows)

        # If no class academic records yet, reflect ad-hoc saved faculty predictions when unfiltered
        saved_good = sum(1 for p in scoped_preds if p.get("predicted_category") == "Good")
        saved_avg = sum(1 for p in scoped_preds if p.get("predicted_category") == "Average")
        saved_risk = sum(1 for p in scoped_preds if p.get("predicted_category") == "At Risk")
        if not latest_records and scoped_preds:
            good_count, avg_count, risk_count = saved_good, saved_avg, saved_risk

        active_model = session.execute(
            select(MLModelRegistry).where(MLModelRegistry.is_active == True).order_by(MLModelRegistry.model_id.desc())
        ).scalars().first()
        latest_pred = scoped_preds[0] if scoped_preds else None
        latest_prediction_summary = {
            "total_evaluated": len(latest_records) if latest_records else len(scoped_preds),
            "saved_predictions_count": len(scoped_preds),
            "good_count": good_count,
            "avg_count": avg_count,
            "risk_count": risk_count,
            "latest_timestamp": latest_pred["created_at"] if latest_pred else (uploads_rows[0]["uploaded_at"] if uploads_rows else ""),
            "model_name": (latest_pred.get("model_name") if latest_pred and latest_pred.get("model_name") else (active_model.model_name if active_model else "Not trained")),
            "model_version": (latest_pred.get("model_version") if latest_pred and latest_pred.get("model_version") else (active_model.model_version if active_model else "N/A")),
            "source_label": (
                "Saved ML Predictions + Class Records"
                if scoped_preds and latest_records
                else ("Saved ML Predictions" if scoped_preds else ("Class Academic Records" if latest_records else "No predictions yet"))
            ),
        }

        # Pending mentoring follow-ups
        int_stmt = select(Intervention).where(
            Intervention.college_id == cid,
            Intervention.status.in_(["Pending", "Open", "In Progress"]),
        ).order_by(Intervention.id.desc())
        if role == "faculty":
            int_stmt = int_stmt.where(
                (Intervention.faculty_id == int(actor.user_id))
                | (Intervention.faculty_id.is_(None) & (Intervention.faculty_name == actor.name))
            )
        assigned_subject_names = {r["subject_name"] for r in filtered_assignments}
        pending_int_rows = []
        for iv in session.execute(int_stmt).scalars().all():
            if filters_active:
                in_upload = iv.dataset_id is not None and int(iv.dataset_id) in matching_upload_ids
                in_subj = iv.subject in assigned_subject_names
                if not (in_upload or in_subj):
                    continue
            pending_int_rows.append(
                {
                    "id": iv.id,
                    "dataset_id": iv.dataset_id,
                    "student_id": iv.student_id,
                    "subject": iv.subject,
                    "faculty_name": iv.faculty_name,
                    "action_plan": iv.action_plan,
                    "status": iv.status,
                    "baseline_overall": iv.baseline_overall,
                    "latest_overall": iv.latest_overall,
                    "created_at": iv.created_at,
                    "updated_at": iv.updated_at,
                }
            )
        pending_mentoring_df = pd.DataFrame(pending_int_rows)

        # Recent activities from AuditLog
        audit_stmt = (
            select(
                AuditLog.log_id,
                AuditLog.action,
                AuditLog.details,
                AuditLog.timestamp,
                User.username.label("actor_username"),
            )
            .outerjoin(User, User.user_id == AuditLog.user_id)
            .where(AuditLog.college_id == cid)
            .order_by(AuditLog.log_id.desc())
            .limit(10)
        )
        if role == "faculty":
            audit_stmt = audit_stmt.where(AuditLog.user_id == int(actor.user_id))
        recent_activities_df = pd.DataFrame([dict(r) for r in session.execute(audit_stmt).mappings().all()])

        return {
            "filter_options": {
                "sessions": session_options,
                "courses": course_options,
                "classes": class_options,
            },
            "assignments_df": pd.DataFrame(filtered_assignments),
            "metrics": {
                "assigned_classes": len(assigned_class_ids),
                "assigned_students": assigned_students_count,
                "assigned_subjects": len(assigned_subject_ids),
                "recent_uploads_count": len(uploads_rows),
                "good_count": good_count,
                "avg_count": avg_count,
                "risk_count": risk_count,
                "students_requiring_review": len(review_rows),
                "pending_mentoring": len(pending_int_rows),
            },
            "latest_prediction_summary": latest_prediction_summary,
            "recent_uploads_df": recent_uploads_df,
            "students_review_df": students_review_df,
            "pending_mentoring_df": pending_mentoring_df,
            "recent_activities_df": recent_activities_df,
            "records_df": records_df,
        }


def get_faculty_class_cards(
    auth_ctx: AuthContext,
    session_filter: str = "All Sessions",
    course_filter: str = "All Courses",
    db_url: str | None = None,
) -> dict:
    """
    Phase 3: Return assigned (class, subject) cards with enrolled student counts,
    latest record distributions, and upload metadata strictly within backend permissions.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)

        assign_stmt = (
            select(
                FacultyAssignment.assignment_id,
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == cid)
            .order_by(AcademicSession.session_name.desc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        all_rows = [dict(r) for r in session.execute(assign_stmt).mappings().all()]
        session_opts = ["All Sessions"] + sorted(
            {r["session_name"] for r in all_rows if r.get("session_name")},
            reverse=True,
        )
        after_sess = [
            r for r in all_rows
            if session_filter in (None, "", "All Sessions") or r["session_name"] == session_filter
        ]
        course_opts = ["All Courses"] + sorted(
            {r["course_name"] for r in after_sess if r.get("course_name")}
        )
        filtered = [
            r for r in after_sess
            if course_filter in (None, "", "All Courses") or r["course_name"] == course_filter
        ]

        class_ids = sorted({int(r["class_id"]) for r in filtered})
        subject_ids = sorted({int(r["subject_id"]) for r in filtered})
        pair_set = {(int(r["class_id"]), int(r["subject_id"])) for r in filtered}

        enrolled_by_class: dict[int, int] = {}
        if class_ids:
            stu_counts = session.execute(
                select(Student.class_id, func.count(Student.student_id))
                .where(
                    Student.college_id == cid,
                    Student.class_id.in_(class_ids),
                    Student.status == "active",
                )
                .group_by(Student.class_id)
            ).all()
            enrolled_by_class = {int(c): int(cnt) for c, cnt in stu_counts}

        latest_upload_by_pair: dict[tuple[int, int], dict] = {}
        if class_ids:
            up_rows = session.execute(
                select(
                    Upload.upload_id,
                    Upload.class_id,
                    Upload.subject_id,
                    Upload.file_name,
                    Upload.uploaded_at,
                )
                .where(
                    Upload.college_id == cid,
                    Upload.upload_status == "processed",
                    Upload.class_id.in_(class_ids),
                    Upload.subject_id.in_(subject_ids),
                )
                .order_by(Upload.upload_id.desc())
            ).mappings().all()
            for u in up_rows:
                key = (int(u["class_id"]), int(u["subject_id"]))
                if key in pair_set and key not in latest_upload_by_pair:
                    latest_upload_by_pair[key] = dict(u)

        latest_rec_by_pair_student: dict[tuple[int, int], dict[int, dict]] = {}
        if class_ids:
            rec_rows = session.execute(
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.student_id,
                    AcademicRecord.subject_id,
                    Upload.class_id,
                    AcademicRecord.attendance,
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                )
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .where(
                    AcademicRecord.college_id == cid,
                    Upload.class_id.in_(class_ids),
                    AcademicRecord.subject_id.in_(subject_ids),
                )
                .order_by(AcademicRecord.record_id.desc())
            ).mappings().all()
            for r in rec_rows:
                pair = (int(r["class_id"]), int(r["subject_id"]))
                if pair not in pair_set:
                    continue
                stu_map = latest_rec_by_pair_student.setdefault(pair, {})
                spk = int(r["student_id"])
                if spk not in stu_map:
                    stu_map[spk] = dict(r)

        cards = []
        for row in filtered:
            cid_cls = int(row["class_id"])
            sid_sub = int(row["subject_id"])
            pair = (cid_cls, sid_sub)
            stu_map = latest_rec_by_pair_student.get(pair, {})
            recs = list(stu_map.values())
            good_n = sum(1 for r in recs if r["category"] == "Good")
            avg_n = sum(1 for r in recs if r["category"] == "Average")
            risk_n = sum(1 for r in recs if r["category"] == "At Risk")
            avg_att = round(sum(float(r["attendance"] or 0.0) for r in recs) / len(recs), 1) if recs else None
            avg_ovr = round(sum(float(r["overall_score"] or 0.0) for r in recs) / len(recs), 1) if recs else None
            enrolled_n = enrolled_by_class.get(cid_cls, 0)
            up_meta = latest_upload_by_pair.get(pair)
            cards.append(
                {
                    **row,
                    "total_students": max(enrolled_n, len(recs)),
                    "evaluated_count": len(recs),
                    "good_count": good_n,
                    "avg_count": avg_n,
                    "risk_count": risk_n,
                    "avg_attendance": avg_att,
                    "avg_overall_score": avg_ovr,
                    "latest_upload_id": up_meta["upload_id"] if up_meta else None,
                    "latest_upload_name": up_meta["file_name"] if up_meta else None,
                    "latest_upload_at": up_meta["uploaded_at"] if up_meta else None,
                }
            )

        return {
            "filter_options": {"sessions": session_opts, "courses": course_opts},
            "cards": cards,
        }


def get_class_subject_roster(
    auth_ctx: AuthContext,
    class_id: int,
    subject_id: int,
    db_url: str | None = None,
) -> dict:
    """
    Phase 3: Fetch complete student roster with latest academic summary and latest prediction
    for an authorized (class_id, subject_id) pair. Enforces college and faculty assignment permissions.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)

        cg = session.get(ClassGroup, int(class_id))
        subj = session.get(Subject, int(subject_id))
        if not cg or not subj:
            raise ValueError("Selected class or subject does not exist.")
        enforce_college_scope(actor, cg.college_id)
        enforce_college_scope(actor, subj.college_id)
        if role == "faculty":
            enforce_faculty_assignment(session, actor, int(class_id), int(subject_id))

        cid = int(cg.college_id)
        meta_row = session.execute(
            select(
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Course.course_name,
                Department.department_name,
                AcademicSession.session_name,
            )
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .where(ClassGroup.class_id == int(class_id))
        ).mappings().one()
        class_info = {
            **dict(meta_row),
            "subject_id": int(subj.subject_id),
            "subject_name": subj.subject_name,
            "subject_code": subj.subject_code,
        }

        students = session.execute(
            select(Student)
            .where(Student.college_id == cid, Student.class_id == int(class_id), Student.status == "active")
            .order_by(Student.student_code.asc())
        ).scalars().all()

        # Uploads matching this (class_id, subject_id)
        uploads_rows = [
            dict(u)
            for u in session.execute(
                select(
                    Upload.upload_id.label("id"),
                    Upload.upload_id,
                    Upload.file_name.label("dataset_name"),
                    Upload.row_count,
                    Upload.good_count,
                    Upload.avg_count,
                    Upload.risk_count,
                    Upload.uploaded_at,
                    User.username.label("uploaded_by"),
                )
                .join(User, User.user_id == Upload.faculty_id)
                .where(
                    Upload.college_id == cid,
                    Upload.upload_status == "processed",
                    Upload.class_id == int(class_id),
                    Upload.subject_id == int(subject_id),
                )
                .order_by(Upload.upload_id.desc())
            ).mappings().all()
        ]
        uploads_df = pd.DataFrame(uploads_rows)

        # Latest AcademicRecord per Student in (class_id, subject_id)
        rec_rows = session.execute(
            select(
                AcademicRecord.record_id,
                AcademicRecord.upload_id,
                AcademicRecord.student_id.label("student_pk"),
                AcademicRecord.attendance,
                AcademicRecord.internal_1,
                AcademicRecord.internal_2,
                AcademicRecord.internal_marks,
                AcademicRecord.assignment_marks,
                AcademicRecord.practical_marks,
                AcademicRecord.previous_performance,
                AcademicRecord.previous_backlogs,
                AcademicRecord.overall_score,
                AcademicRecord.category,
                AcademicRecord.main_reason,
                AcademicRecord.recovery_plan,
                AcademicRecord.updated_at,
            )
            .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
            .where(
                AcademicRecord.college_id == cid,
                Upload.class_id == int(class_id),
                AcademicRecord.subject_id == int(subject_id),
            )
            .order_by(AcademicRecord.record_id.desc())
        ).mappings().all()

        latest_rec_by_spk: dict[int, dict] = {}
        all_rec_ids = set()
        for r in rec_rows:
            r_dict = dict(r)
            all_rec_ids.add(int(r_dict["record_id"]))
            spk = int(r_dict["student_pk"])
            if spk not in latest_rec_by_spk:
                latest_rec_by_spk[spk] = r_dict

        # Latest Prediction per record_id
        latest_pred_by_rec: dict[int, dict] = {}
        if all_rec_ids:
            pred_rows = session.execute(
                select(
                    Prediction.prediction_id,
                    Prediction.record_id,
                    Prediction.predicted_category,
                    Prediction.ml_category,
                    Prediction.predicted_final_marks,
                    Prediction.confidence,
                    Prediction.created_at,
                    MLModelRegistry.model_name,
                    MLModelRegistry.model_version,
                )
                .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
                .where(Prediction.college_id == cid, Prediction.record_id.in_(list(all_rec_ids)))
                .order_by(Prediction.prediction_id.desc())
            ).mappings().all()
            for p in pred_rows:
                rid = int(p["record_id"])
                if rid not in latest_pred_by_rec:
                    latest_pred_by_rec[rid] = dict(p)

        roster_rows = []
        for s in students:
            rec = latest_rec_by_spk.get(int(s.student_id))
            pred = latest_pred_by_rec.get(int(rec["record_id"])) if rec else None
            anon_id = anonymize_student_code(s.student_code)
            if rec:
                roster_rows.append(
                    {
                        "student_pk": int(s.student_id),
                        "student_id": anon_id,
                        "has_record": True,
                        "record_id": int(rec["record_id"]),
                        "upload_id": int(rec["upload_id"]),
                        "attendance": float(rec["attendance"]),
                        "internal_1": float(rec["internal_1"]),
                        "internal_2": float(rec["internal_2"]),
                        "internal_marks": float(rec["internal_marks"]),
                        "assignment": float(rec["assignment_marks"]),
                        "practical": float(rec["practical_marks"]),
                        "previous_performance": rec["previous_performance"],
                        "previous_backlogs": int(rec["previous_backlogs"] or 0),
                        "overall_score": float(rec["overall_score"]),
                        "category": rec["category"],
                        "latest_prediction": pred["predicted_category"] if pred else None,
                        "predicted_final_marks": float(pred["predicted_final_marks"]) if pred and pred["predicted_final_marks"] else None,
                        "confidence": float(pred["confidence"]) if pred else 0.0,
                        "model_version": (pred.get("model_version") or pred.get("model_name") or "Policy Baseline") if pred else "Not Predicted",
                        "prediction_timestamp": pred["created_at"] if pred else "",
                        "main_reason": rec["main_reason"],
                        "recovery_plan": rec["recovery_plan"],
                        "updated_at": rec["updated_at"],
                    }
                )
            else:
                roster_rows.append(
                    {
                        "student_pk": int(s.student_id),
                        "student_id": anon_id,
                        "has_record": False,
                        "record_id": None,
                        "upload_id": None,
                        "attendance": None,
                        "internal_1": None,
                        "internal_2": None,
                        "internal_marks": None,
                        "assignment": None,
                        "practical": None,
                        "previous_performance": None,
                        "previous_backlogs": 0,
                        "overall_score": None,
                        "category": "No Data",
                        "latest_prediction": None,
                        "predicted_final_marks": None,
                        "confidence": 0.0,
                        "model_version": "Not Predicted",
                        "prediction_timestamp": "",
                        "main_reason": "No academic upload yet",
                        "recovery_plan": "Upload academic dataset for this student",
                        "updated_at": "",
                    }
                )

        return {
            "class_info": class_info,
            "roster_df": pd.DataFrame(roster_rows),
            "uploads_df": uploads_df,
        }


def get_student_profile_detail(
    auth_ctx: AuthContext,
    class_id: int,
    subject_id: int,
    student_code: str,
    db_url: str | None = None,
) -> dict:
    """
    Phase 3: Fetch detailed anonymised individual student profile including academic overview,
    attendance history, assessment history, previous performance, latest prediction & model version,
    and mentoring history strictly for an authorized class & subject assignment.
    """
    clean_code = anonymize_student_code(student_code)
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)

        cg = session.get(ClassGroup, int(class_id))
        subj = session.get(Subject, int(subject_id))
        if not cg or not subj:
            raise ValueError("Selected class or subject does not exist.")
        enforce_college_scope(actor, cg.college_id)
        enforce_college_scope(actor, subj.college_id)
        if role == "faculty":
            enforce_faculty_assignment(session, actor, int(class_id), int(subject_id))

        cid = int(cg.college_id)
        stu = session.execute(
            select(Student).where(
                Student.college_id == cid,
                Student.class_id == int(class_id),
                Student.student_code == clean_code,
            )
        ).scalar_one_or_none()
        if not stu:
            raise ValueError("Student not found in the selected authorized class.")

        class_meta = session.execute(
            select(
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Course.course_name,
                Department.department_name,
                AcademicSession.session_name,
            )
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .where(ClassGroup.class_id == int(class_id))
        ).mappings().one()
        class_info = {
            **dict(class_meta),
            "class_id": int(class_id),
            "subject_id": int(subject_id),
            "subject_name": subj.subject_name,
            "subject_code": subj.subject_code,
        }

        upload_ids = [
            int(uid)
            for uid in session.execute(
                select(Upload.upload_id).where(
                    Upload.college_id == cid,
                    Upload.upload_status == "processed",
                    Upload.class_id == int(class_id),
                    Upload.subject_id == int(subject_id),
                )
            ).scalars().all()
        ]

        # Academic record snapshots across uploads for this (student, subject, class)
        rec_rows = [
            dict(r)
            for r in session.execute(
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.upload_id,
                    Upload.file_name.label("dataset_name"),
                    AcademicRecord.attendance,
                    AcademicRecord.internal_1,
                    AcademicRecord.internal_2,
                    AcademicRecord.internal_marks,
                    AcademicRecord.assignment_marks.label("assignment"),
                    AcademicRecord.practical_marks.label("practical"),
                    AcademicRecord.previous_performance,
                    AcademicRecord.previous_backlogs,
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                    AcademicRecord.main_reason,
                    AcademicRecord.recovery_plan,
                    AcademicRecord.updated_at,
                )
                .select_from(AcademicRecord)
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .where(
                    AcademicRecord.college_id == cid,
                    AcademicRecord.student_id == int(stu.student_id),
                    AcademicRecord.subject_id == int(subject_id),
                    Upload.class_id == int(class_id),
                )
                .order_by(AcademicRecord.record_id.desc())
            ).mappings().all()
        ]
        overview = rec_rows[0] if rec_rows else None
        record_snapshots_df = pd.DataFrame(rec_rows)

        # Latest prediction linked to any of these record_ids (or unlinked predictions by student_code in same college if record_id present)
        rec_ids = [int(r["record_id"]) for r in rec_rows]
        latest_prediction = None
        prediction_history_rows = []
        if rec_ids:
            pred_rows = session.execute(
                select(
                    Prediction.prediction_id,
                    Prediction.record_id,
                    Prediction.predicted_category,
                    Prediction.ml_category,
                    Prediction.predicted_final_marks,
                    Prediction.confidence,
                    Prediction.prediction_probabilities,
                    Prediction.main_reason,
                    Prediction.created_by,
                    Prediction.created_at,
                    MLModelRegistry.model_name,
                    MLModelRegistry.model_version,
                )
                .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
                .where(Prediction.college_id == cid, Prediction.record_id.in_(rec_ids))
                .order_by(Prediction.prediction_id.desc())
            ).mappings().all()
            prediction_history_rows = [dict(p) for p in pred_rows]
            if prediction_history_rows:
                latest_prediction = prediction_history_rows[0]

        # Attendance log history for this student within class-subject uploads
        attendance_logs_df = pd.DataFrame()
        if upload_ids:
            att_rows = session.execute(
                select(
                    AttendanceLog.attendance_date,
                    AttendanceLog.status,
                    AttendanceLog.marked_by,
                    AttendanceLog.created_at,
                    AttendanceLog.dataset_id.label("upload_id"),
                )
                .where(
                    AttendanceLog.college_id == cid,
                    AttendanceLog.dataset_id.in_(upload_ids),
                    AttendanceLog.student_id == clean_code,
                )
                .order_by(AttendanceLog.id.desc())
            ).mappings().all()
            attendance_logs_df = pd.DataFrame([dict(r) for r in att_rows])

        # Assessment / marks update log history for this student within class-subject uploads
        marks_logs_df = pd.DataFrame()
        if upload_ids:
            mk_rows = session.execute(
                select(
                    MarksLog.assessment_type,
                    MarksLog.score,
                    MarksLog.max_score,
                    MarksLog.updated_by,
                    MarksLog.created_at,
                    MarksLog.dataset_id.label("upload_id"),
                )
                .where(
                    MarksLog.college_id == cid,
                    MarksLog.dataset_id.in_(upload_ids),
                    MarksLog.student_id == clean_code,
                )
                .order_by(MarksLog.id.desc())
            ).mappings().all()
            marks_logs_df = pd.DataFrame([dict(r) for r in mk_rows])

        # Mentoring history for this student in this college & class/subject
        ment_stmt = select(Intervention).where(
            Intervention.college_id == cid,
            Intervention.student_id == clean_code,
        )
        if upload_ids:
            ment_stmt = ment_stmt.where(
                (Intervention.dataset_id.in_(upload_ids))
                | (Intervention.subject == subj.subject_name)
            )
        else:
            ment_stmt = ment_stmt.where(Intervention.subject == subj.subject_name)

        ment_rows = session.execute(ment_stmt.order_by(Intervention.id.desc())).scalars().all()
        mentoring_history_df = pd.DataFrame([
            {
                "id": iv.id,
                "subject": iv.subject,
                "faculty_name": iv.faculty_name,
                "action_plan": iv.action_plan,
                "status": iv.status,
                "baseline_overall": iv.baseline_overall,
                "latest_overall": iv.latest_overall,
                "delta": round(float(iv.latest_overall) - float(iv.baseline_overall), 1),
                "created_at": iv.created_at,
                "updated_at": iv.updated_at,
            }
            for iv in ment_rows
        ])

        return {
            "student_id": clean_code,
            "status": stu.status,
            "class_info": class_info,
            "overview": overview,
            "latest_prediction": latest_prediction,
            "prediction_history_df": pd.DataFrame(prediction_history_rows),
            "attendance_logs_df": attendance_logs_df,
            "marks_logs_df": marks_logs_df,
            "record_snapshots_df": record_snapshots_df,
            "mentoring_history_df": mentoring_history_df,
        }


def get_faculty_academic_analytics_data(
    auth_ctx: AuthContext,
    session_filter: str = "All Sessions",
    course_filter: str = "All Courses",
    semester_filter: str = "All Semesters",
    class_filter: str = "All Classes",
    subject_filter: str = "All Subjects",
    db_url: str | None = None,
) -> dict:
    """
    Phase 6: Return cascading filter options and backend-authorized academic records
    (latest snapshots + chronological history) for the authenticated faculty's assigned scope.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)

        assign_stmt = (
            select(
                FacultyAssignment.assignment_id,
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == cid)
            .order_by(AcademicSession.session_name.desc(), ClassGroup.semester.asc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        all_assigns = [dict(r) for r in session.execute(assign_stmt).mappings().all()]

        session_opts = ["All Sessions"] + sorted(
            {r["session_name"] for r in all_assigns if r.get("session_name")},
            reverse=True,
        )
        s_rows = [
            r for r in all_assigns
            if session_filter in (None, "", "All Sessions") or r["session_name"] == session_filter
        ]
        course_opts = ["All Courses"] + sorted(
            {r["course_name"] for r in s_rows if r.get("course_name")}
        )
        c_rows = [
            r for r in s_rows
            if course_filter in (None, "", "All Courses") or r["course_name"] == course_filter
        ]
        semester_opts = ["All Semesters"] + sorted(
            {r["semester"] for r in c_rows if r.get("semester")}
        )
        sem_rows = [
            r for r in c_rows
            if semester_filter in (None, "", "All Semesters") or r["semester"] == semester_filter
        ]
        class_opts = ["All Classes"] + sorted(
            {r["class_name"] for r in sem_rows if r.get("class_name")}
        )
        cls_rows = [
            r for r in sem_rows
            if class_filter in (None, "", "All Classes") or r["class_name"] == class_filter
        ]
        subject_opts = ["All Subjects"] + sorted(
            {r["subject_name"] for r in cls_rows if r.get("subject_name")}
        )
        filtered_assigns = [
            r for r in cls_rows
            if subject_filter in (None, "", "All Subjects") or r["subject_name"] == subject_filter
        ]

        class_ids = sorted({int(r["class_id"]) for r in filtered_assigns})
        assigned_pairs = {(int(r["class_id"]), int(r["subject_id"])) for r in filtered_assigns}

        history_rows = []
        latest_map: dict[tuple[int, int], dict] = {}

        if assigned_pairs:
            rec_stmt = (
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.upload_id,
                    AcademicRecord.student_id.label("student_pk"),
                    AcademicRecord.subject_id,
                    Upload.class_id,
                    Upload.file_name.label("dataset_name"),
                    Upload.uploaded_at,
                    Student.student_code.label("student_id"),
                    Course.course_name,
                    AcademicSession.session_name,
                    ClassGroup.class_name,
                    ClassGroup.semester,
                    ClassGroup.section,
                    Subject.subject_name.label("subject"),
                    Subject.subject_code,
                    AcademicRecord.attendance,
                    AcademicRecord.internal_1,
                    AcademicRecord.internal_2,
                    AcademicRecord.internal_marks,
                    AcademicRecord.assignment_marks.label("assignment"),
                    AcademicRecord.practical_marks.label("practical"),
                    AcademicRecord.previous_performance,
                    AcademicRecord.previous_backlogs,
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                    AcademicRecord.updated_at,
                )
                .select_from(AcademicRecord)
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .join(Student, Student.student_id == AcademicRecord.student_id)
                .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
                .join(Course, Course.course_id == ClassGroup.course_id)
                .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
                .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
                .where(
                    AcademicRecord.college_id == cid,
                    Upload.class_id.in_(class_ids),
                )
                .order_by(AcademicRecord.record_id.asc())
            )
            raw_recs = [dict(r) for r in session.execute(rec_stmt).mappings().all()]
            scoped_recs = [
                r for r in raw_recs
                if (int(r["class_id"]), int(r["subject_id"])) in assigned_pairs
            ]
            rec_ids = [int(r["record_id"]) for r in scoped_recs]

            latest_pred_by_rec: dict[int, dict] = {}
            if rec_ids:
                pred_rows = session.execute(
                    select(
                        Prediction.prediction_id,
                        Prediction.record_id,
                        Prediction.predicted_category,
                        Prediction.predicted_final_marks,
                    )
                    .where(Prediction.college_id == cid, Prediction.record_id.in_(rec_ids))
                    .order_by(Prediction.prediction_id.desc())
                ).mappings().all()
                for p in pred_rows:
                    rid = int(p["record_id"])
                    if rid not in latest_pred_by_rec:
                        latest_pred_by_rec[rid] = dict(p)

            for r in scoped_recs:
                p = latest_pred_by_rec.get(int(r["record_id"]))
                r["effective_category"] = (p["predicted_category"] if p else r["category"]) or "Average"
                r["internal_pct"] = round(float(r["internal_marks"] or 0.0) / 70.0 * 100.0, 1)
                r["assignment_pct"] = round(float(r["assignment"] or 0.0) / 10.0 * 100.0, 1)
                r["practical_pct"] = round(float(r["practical"] or 0.0) / 50.0 * 100.0, 1)
                history_rows.append(r)

            for r in reversed(history_rows):
                key = (int(r["student_pk"]), int(r["subject_id"]))
                if key not in latest_map:
                    latest_map[key] = r

        history_df = pd.DataFrame(history_rows)
        latest_df = pd.DataFrame(list(latest_map.values()))

        if latest_df.empty:
            summary = {
                "total_records": 0,
                "unique_students": 0,
                "classes_count": len(class_ids),
                "subjects_count": len({int(r["subject_id"]) for r in filtered_assigns}),
                "mean_attendance": 0.0,
                "mean_overall": 0.0,
                "mean_internals": 0.0,
                "mean_assignment": 0.0,
                "good_count": 0,
                "avg_count": 0,
                "risk_count": 0,
            }
        else:
            summary = {
                "total_records": int(len(latest_df)),
                "unique_students": int(latest_df["student_id"].nunique()),
                "classes_count": int(latest_df["class_name"].nunique()),
                "subjects_count": int(latest_df["subject"].nunique()),
                "mean_attendance": round(float(latest_df["attendance"].mean()), 1),
                "mean_overall": round(float(latest_df["overall_score"].mean()), 1),
                "mean_internals": round(float(latest_df["internal_marks"].mean()), 1),
                "mean_assignment": round(float(latest_df["assignment"].mean()), 1),
                "good_count": int((latest_df["effective_category"] == "Good").sum()),
                "avg_count": int((latest_df["effective_category"] == "Average").sum()),
                "risk_count": int((latest_df["effective_category"] == "At Risk").sum()),
            }

        return {
            "filter_options": {
                "sessions": session_opts,
                "courses": course_opts,
                "semesters": semester_opts,
                "classes": class_opts,
                "subjects": subject_opts,
            },
            "assignments_df": pd.DataFrame(filtered_assigns),
            "latest_records_df": latest_df,
            "history_records_df": history_df,
            "summary": summary,
        }


def get_faculty_reports_data(
    auth_ctx: AuthContext,
    session_filter: str = "All Sessions",
    course_filter: str = "All Courses",
    class_filter: str = "All Classes",
    subject_filter: str = "All Subjects",
    category_filter: str = "All",
    db_url: str | None = None,
) -> dict:
    """
    Phase 8: Build backend-scoped faculty reports (prediction history, upload history,
    student-wise, class-wise, subject-wise, and mentoring reports) with full metadata
    including class, subject, academic session, generation date, and model version.
    """
    generated_at = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)

        col_obj = session.get(College, cid)
        college_name = col_obj.college_name if col_obj else "Assigned College"
        active_mod = session.execute(
            select(MLModelRegistry).where(MLModelRegistry.is_active == True).order_by(MLModelRegistry.model_id.desc())
        ).scalars().first()
        default_model_ver = f"{active_mod.model_name} ({active_mod.model_version})" if active_mod else "Institutional Policy Baseline"

        assign_stmt = (
            select(
                AcademicSession.session_name,
                Course.course_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .select_from(FacultyAssignment)
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == cid)
            .order_by(AcademicSession.session_name.desc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        all_assigns = [dict(r) for r in session.execute(assign_stmt).mappings().all()]
        sess_opts = ["All Sessions"] + sorted({r["session_name"] for r in all_assigns}, reverse=True)
        r_s = [r for r in all_assigns if session_filter in (None, "", "All Sessions") or r["session_name"] == session_filter]
        crs_opts = ["All Courses"] + sorted({r["course_name"] for r in r_s})
        r_c = [r for r in r_s if course_filter in (None, "", "All Courses") or r["course_name"] == course_filter]
        cls_opts = ["All Classes"] + sorted({r["class_name"] for r in r_c})
        r_cl = [r for r in r_c if class_filter in (None, "", "All Classes") or r["class_name"] == class_filter]
        sub_opts = ["All Subjects"] + sorted({r["subject_name"] for r in r_cl})
        filtered_assigns = [r for r in r_cl if subject_filter in (None, "", "All Subjects") or r["subject_name"] == subject_filter]

        assigned_pairs = {(int(r["class_id"]), int(r["subject_id"])) for r in filtered_assigns}
        assigned_class_ids = sorted({int(r["class_id"]) for r in filtered_assigns})
        pair_meta_map = {(int(r["class_id"]), int(r["subject_id"])): r for r in filtered_assigns}
        filters_active = (
            session_filter not in (None, "", "All Sessions")
            or course_filter not in (None, "", "All Courses")
            or class_filter not in (None, "", "All Classes")
            or subject_filter not in (None, "", "All Subjects")
        )

        # Latest academic records within authorized scope
        latest_records_map: dict[tuple[int, int, int], dict] = {}
        scoped_record_meta: dict[int, dict] = {}
        scoped_upload_ids = set()
        if assigned_pairs:
            rec_rows = session.execute(
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.upload_id,
                    AcademicRecord.student_id.label("student_pk"),
                    AcademicRecord.subject_id,
                    Upload.class_id,
                    Student.student_code.label("student_id"),
                    Course.course_name,
                    AcademicSession.session_name,
                    ClassGroup.class_name,
                    ClassGroup.semester,
                    Subject.subject_name,
                    Subject.subject_code,
                    AcademicRecord.attendance,
                    AcademicRecord.internal_marks,
                    AcademicRecord.assignment_marks,
                    AcademicRecord.practical_marks,
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                    AcademicRecord.updated_at,
                )
                .select_from(AcademicRecord)
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .join(Student, Student.student_id == AcademicRecord.student_id)
                .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
                .join(Course, Course.course_id == ClassGroup.course_id)
                .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
                .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
                .where(AcademicRecord.college_id == cid, Upload.class_id.in_(assigned_class_ids))
                .order_by(AcademicRecord.record_id.desc())
            ).mappings().all()
            for row in rec_rows:
                rd = dict(row)
                if (int(rd["class_id"]), int(rd["subject_id"])) not in assigned_pairs:
                    continue
                scoped_record_meta[int(rd["record_id"])] = rd
                scoped_upload_ids.add(int(rd["upload_id"]))
                key = (int(rd["student_pk"]), int(rd["class_id"]), int(rd["subject_id"]))
                if key not in latest_records_map:
                    latest_records_map[key] = rd

        # 1. Prediction history scoped cleanly
        pred_stmt = (
            select(Prediction, MLModelRegistry.model_name, MLModelRegistry.model_version)
            .select_from(Prediction)
            .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
            .where(Prediction.college_id == cid)
            .order_by(Prediction.prediction_id.desc())
        )
        pred_history_rows = []
        latest_pred_by_record: dict[int, dict] = {}
        used_models = []
        for pred, m_name, m_ver in session.execute(pred_stmt).all():
            rid = pred.record_id
            rec_info = scoped_record_meta.get(int(rid)) if rid is not None else None
            if rid is not None and rec_info is None:
                continue
            if rid is None:
                if filters_active:
                    continue
                if role == "faculty" and pred.created_by_user_id not in (int(actor.user_id), None) and pred.created_by != actor.username:
                    continue
                if role == "faculty" and pred.created_by != actor.username and pred.created_by_user_id != int(actor.user_id):
                    continue
            if category_filter != "All" and pred.predicted_category != category_filter:
                pass

            mod_str = f"{m_name} ({m_ver})" if m_name and m_ver else (m_ver or "Policy Baseline")
            used_models.append(mod_str)
            p_entry = {
                "Prediction #": int(pred.prediction_id),
                "Student ID": pred.student_code,
                "Class": rec_info["class_name"] if rec_info else "Custom / What-If",
                "Subject": rec_info["subject_name"] if rec_info else "General",
                "Academic Session": rec_info["session_name"] if rec_info else "N/A",
                "Attendance %": round(float(pred.attendance), 1),
                "Internals /70": round(float(pred.internal_1 + pred.internal_2), 1),
                "Assignment /10": round(float(pred.assignment), 1),
                "Practical /50": round(float(pred.practical), 1),
                "Predicted Final %": round(float(pred.predicted_final_marks), 1),
                "Category": pred.predicted_category,
                "Confidence %": round(float(pred.confidence), 1),
                "Model Version": mod_str,
                "Predicted At": pred.created_at,
                "Reason": pred.main_reason,
                "Generated At": generated_at,
            }
            if rid is not None and int(rid) not in latest_pred_by_record:
                latest_pred_by_record[int(rid)] = {"category": pred.predicted_category, "final_marks": float(pred.predicted_final_marks), "model_version": mod_str, "created_at": pred.created_at}
            if category_filter == "All" or pred.predicted_category == category_filter:
                pred_history_rows.append(p_entry)

        report_model_ver = used_models[0] if used_models else default_model_ver

        # 2. Student-wise report
        stu_rows = []
        for rec in latest_records_map.values():
            lp = latest_pred_by_record.get(int(rec["record_id"]))
            eff_cat = (lp["category"] if lp else rec["category"]) or "Average"
            if category_filter != "All" and eff_cat != category_filter:
                continue
            stu_rows.append({
                "Student ID": rec["student_id"],
                "Academic Session": rec["session_name"],
                "Course": rec["course_name"],
                "Class": rec["class_name"],
                "Semester": rec["semester"],
                "Subject": rec["subject_name"],
                "Attendance %": round(float(rec["attendance"]), 1),
                "Internals /70": round(float(rec["internal_marks"]), 1),
                "Assignment /10": round(float(rec["assignment_marks"]), 1),
                "Practical /50": round(float(rec["practical_marks"]), 1),
                "Overall Score %": round(float(rec["overall_score"]), 1),
                "Category": eff_cat,
                "Est. Final %": round(lp["final_marks"], 1) if lp else round(float(rec["overall_score"]), 1),
                "Model Version": lp["model_version"] if lp else report_model_ver,
                "Generated At": generated_at,
            })
        student_wise_df = pd.DataFrame(stu_rows)

        # 3. Class-wise & 4. Subject-wise reports
        class_wise_rows = []
        subj_wise_rows = []
        if not student_wise_df.empty:
            for (sess_n, crs_n, sem_n, cls_n), grp in student_wise_df.groupby(["Academic Session", "Course", "Semester", "Class"]):
                sub_str = ", ".join(sorted(grp["Subject"].unique().tolist()))
                class_wise_rows.append({
                    "Academic Session": sess_n,
                    "Course": crs_n,
                    "Semester": sem_n,
                    "Class": cls_n,
                    "Subject": sub_str,
                    "Records": int(len(grp)),
                    "Good": int((grp["Category"] == "Good").sum()),
                    "Average": int((grp["Category"] == "Average").sum()),
                    "At Risk": int((grp["Category"] == "At Risk").sum()),
                    "Mean Attendance %": round(float(grp["Attendance %"].mean()), 1),
                    "Mean Overall %": round(float(grp["Overall Score %"].mean()), 1),
                    "Model Version": report_model_ver,
                    "Generated At": generated_at,
                })
            for (sess_n, sub_n), grp in student_wise_df.groupby(["Academic Session", "Subject"]):
                cls_str = ", ".join(sorted(grp["Class"].unique().tolist()))
                subj_wise_rows.append({
                    "Academic Session": sess_n,
                    "Subject": sub_n,
                    "Class": cls_str,
                    "Students": int(len(grp)),
                    "Good": int((grp["Category"] == "Good").sum()),
                    "Average": int((grp["Category"] == "Average").sum()),
                    "At Risk": int((grp["Category"] == "At Risk").sum()),
                    "Mean Attendance %": round(float(grp["Attendance %"].mean()), 1),
                    "Mean Overall %": round(float(grp["Overall Score %"].mean()), 1),
                    "Model Version": report_model_ver,
                    "Generated At": generated_at,
                })

        # 5. Upload history
        up_stmt = (
            select(
                Upload.upload_id,
                Upload.class_id,
                Upload.subject_id,
                Upload.file_name,
                Upload.upload_status,
                AcademicSession.session_name,
                ClassGroup.class_name,
                Subject.subject_name,
                Upload.row_count,
                Upload.good_count,
                Upload.avg_count,
                Upload.risk_count,
                Upload.uploaded_at,
            )
            .select_from(Upload)
            .outerjoin(ClassGroup, ClassGroup.class_id == Upload.class_id)
            .outerjoin(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .outerjoin(Subject, Subject.subject_id == Upload.subject_id)
            .where(Upload.college_id == cid, Upload.upload_status != "historical_training")
            .order_by(Upload.upload_id.desc())
        )
        if role == "faculty":
            up_stmt = up_stmt.where(Upload.faculty_id == int(actor.user_id))

        up_rows = []
        for u in session.execute(up_stmt).mappings().all():
            c_i, s_i = u["class_id"], u["subject_id"]
            if c_i is not None and s_i is not None:
                if (int(c_i), int(s_i)) not in assigned_pairs:
                    continue
            elif filters_active:
                continue
            up_rows.append({
                "Upload #": int(u["upload_id"]),
                "Academic Session": u["session_name"] or "N/A",
                "Class": u["class_name"] or "Unmapped",
                "Subject": u["subject_name"] or "Unmapped",
                "File Name": u["file_name"],
                "Status": u["upload_status"],
                "Rows": int(u["row_count"]),
                "Good": int(u["good_count"]),
                "Average": int(u["avg_count"]),
                "At Risk": int(u["risk_count"]),
                "Model Version": report_model_ver,
                "Uploaded At": u["uploaded_at"],
                "Generated At": generated_at,
            })

        # 6. Mentoring reports
        all_subj_names = {r["subject_name"] for r in filtered_assigns}
        iv_stmt = (
            select(Intervention, ClassGroup.class_name, AcademicSession.session_name)
            .select_from(Intervention)
            .outerjoin(ClassGroup, ClassGroup.class_id == Intervention.class_id)
            .outerjoin(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .where(Intervention.college_id == cid)
            .order_by(Intervention.id.desc())
        )
        if role == "faculty":
            iv_stmt = iv_stmt.where(
                (Intervention.faculty_id == int(actor.user_id))
                | (Intervention.faculty_id.is_(None) & (Intervention.faculty_name == actor.name))
            )
        ment_rows = []
        for iv, cname, sname in session.execute(iv_stmt).all():
            if filters_active:
                in_pair = iv.class_id is not None and iv.subject_id is not None and (int(iv.class_id), int(iv.subject_id)) in assigned_pairs
                in_legacy = (iv.dataset_id in scoped_upload_ids) or (iv.subject in all_subj_names)
                if not (in_pair or in_legacy):
                    continue
            norm_st = "Open" if iv.status == "Pending" else iv.status
            ment_rows.append({
                "Plan #": int(iv.id),
                "Academic Session": sname or "N/A",
                "Class": cname or "Assigned Class",
                "Subject": iv.subject,
                "Student ID": iv.student_id,
                "Status": norm_st,
                "Reason": iv.reason_for_intervention or "",
                "Action Plan": iv.action_plan,
                "Action Taken": iv.action_taken or "",
                "Follow-Up Date": iv.follow_up_date or "",
                "Outcome": iv.follow_up_outcome or "",
                "Baseline %": round(float(iv.baseline_overall), 1),
                "Latest %": round(float(iv.latest_overall), 1),
                "Change %": round(float(iv.latest_overall) - float(iv.baseline_overall), 1),
                "Model Version": report_model_ver,
                "Generated At": generated_at,
            })

        return {
            "filter_options": {
                "sessions": sess_opts,
                "courses": crs_opts,
                "classes": cls_opts,
                "subjects": sub_opts,
            },
            "metadata": {
                "college_name": college_name,
                "faculty_name": actor.name,
                "session": session_filter,
                "course": course_filter,
                "class_name": class_filter,
                "subject": subject_filter,
                "category": category_filter,
                "generated_at": generated_at,
                "model_version": report_model_ver,
            },
            "prediction_history_df": pd.DataFrame(pred_history_rows),
            "upload_history_df": pd.DataFrame(up_rows),
            "student_wise_df": student_wise_df,
            "class_wise_df": pd.DataFrame(class_wise_rows),
            "subject_wise_df": pd.DataFrame(subj_wise_rows),
            "mentoring_reports_df": pd.DataFrame(ment_rows),
        }


# ---------------------------------------------------------
# COLLEGE THRESHOLD SETTINGS (SCOPED BY COLLEGE_ID)
# ---------------------------------------------------------
def get_college_thresholds(college_id: int | None = None, db_url: str | None = None) -> dict:
    with get_session(db_url) as session:
        cid = college_id
        if cid is None:
            first_c = session.execute(select(College).order_by(College.college_id)).scalars().first()
            cid = first_c.college_id if first_c else None
        if cid is None:
            return {"risk_att": 60.0, "risk_score": 50.0, "good_att": 75.0, "good_score": 75.0}
        rows = session.execute(
            select(CollegeSetting).where(CollegeSetting.college_id == int(cid))
        ).scalars().all()
        res = {r.key: float(r.value) for r in rows}
    return {
        "risk_att": res.get("risk_att_threshold", 60.0),
        "risk_score": res.get("risk_score_threshold", 50.0),
        "good_att": res.get("good_att_threshold", 75.0),
        "good_score": res.get("good_score_threshold", 75.0),
    }


def update_college_thresholds(
    auth_ctx: AuthContext,
    risk_att: float,
    risk_score: float,
    good_att: float,
    good_score: float,
    db_url: str | None = None,
):
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        cid = int(actor.college_id)
        for k, v in [
            ("risk_att_threshold", risk_att),
            ("risk_score_threshold", risk_score),
            ("good_att_threshold", good_att),
            ("good_score_threshold", good_score),
        ]:
            row = session.execute(
                select(CollegeSetting).where(CollegeSetting.college_id == cid, CollegeSetting.key == k)
            ).scalar_one_or_none()
            if row:
                row.value = float(v)
                row.updated_at = now
            else:
                session.add(CollegeSetting(college_id=cid, key=k, value=float(v), updated_at=now))
        log_audit(session, actor.user_id, cid, "UPDATE_THRESHOLDS", f"risk_att={risk_att}, risk_score={risk_score}")


# ---------------------------------------------------------
# TENANT-ISOLATED UPLOADS, STUDENTS, ATTENDANCE, MARKS & PREDICTIONS
# ---------------------------------------------------------
def _resolve_or_create_class_subject_for_admin(
    session,
    actor: User,
    class_name: str,
    subject_name: str,
    semester: str,
) -> tuple[ClassGroup, Subject, int]:
    """Resolve existing ClassGroup+Subject in actor.college_id; only College Admin may auto-create missing academic hierarchy."""
    cid = int(actor.college_id)
    cls_clean = class_name.strip()
    subj_clean = subject_name.strip()
    sem_clean = semester.strip()

    cg = session.execute(
        select(ClassGroup).where(
            ClassGroup.college_id == cid,
            func.lower(ClassGroup.class_name) == cls_clean.lower(),
            func.lower(ClassGroup.semester) == sem_clean.lower(),
        )
    ).scalar_one_or_none()

    subj = session.execute(
        select(Subject).where(
            Subject.college_id == cid,
            func.lower(Subject.subject_name) == subj_clean.lower(),
            func.lower(Subject.semester) == sem_clean.lower(),
        )
    ).scalar_one_or_none()

    if cg is not None and subj is not None:
        return cg, subj, cg.session_id

    if normalize_role(actor.role) != "college_admin":
        raise PermissionError(
            "Access denied: this Class & Subject is not assigned to your account. Ask your College Admin to create and assign it."
        )

    dept_name = cls_clean.split()[0].upper() if cls_clean else "GENERAL"
    dept = session.execute(
        select(Department).where(Department.college_id == cid, func.lower(Department.department_name) == dept_name.lower())
    ).scalar_one_or_none()
    if dept is None:
        dept = Department(college_id=cid, department_name=dept_name)
        session.add(dept)
        session.flush()

    course = session.execute(
        select(Course).where(
            Course.college_id == cid,
            Course.department_id == dept.department_id,
            func.lower(Course.course_name) == cls_clean.lower(),
        )
    ).scalar_one_or_none()
    if course is None:
        course = Course(college_id=cid, department_id=dept.department_id, course_name=cls_clean)
        session.add(course)
        session.flush()

    acad_sess = session.execute(
        select(AcademicSession).where(AcademicSession.college_id == cid).order_by(AcademicSession.session_id)
    ).scalars().first()
    if acad_sess is None:
        acad_sess = AcademicSession(college_id=cid, session_name="Default Session")
        session.add(acad_sess)
        session.flush()

    if cg is None:
        cg = ClassGroup(
            college_id=cid,
            course_id=course.course_id,
            semester=sem_clean,
            section="A",
            session_id=acad_sess.session_id,
            class_name=cls_clean,
        )
        session.add(cg)
        session.flush()

    if subj is None:
        subj = Subject(
            college_id=cid,
            course_id=course.course_id,
            semester=sem_clean,
            subject_name=subj_clean,
            subject_code=subj_clean[:32].upper(),
        )
        session.add(subj)
        session.flush()

    return cg, subj, acad_sess.session_id


def save_uploaded_class_records(
    auth_ctx: AuthContext,
    dataset_name: str,
    class_name: str,
    subject: str,
    semester: str,
    records_df: pd.DataFrame,
    replace_existing: bool = True,
    class_id: int | None = None,
    subject_id: int | None = None,
    model_id: int | None = None,
    generate_predictions: bool = True,
    db_url: str | None = None,
) -> int:
    now = utcnow_str()
    good_c = int((records_df["category"] == "Good").sum())
    avg_c = int((records_df["category"] == "Average").sum())
    risk_c = int((records_df["category"] == "At Risk").sum())

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        cid = int(actor.college_id)

        if class_id is not None and subject_id is not None:
            cg = session.get(ClassGroup, int(class_id))
            subj = session.get(Subject, int(subject_id))
            if not cg or not subj:
                raise ValueError("Selected Class or Subject does not exist.")
            enforce_college_scope(actor, cg.college_id)
            enforce_college_scope(actor, subj.college_id)
            session_id = cg.session_id
        else:
            cg, subj, session_id = _resolve_or_create_class_subject_for_admin(
                session, actor, class_name, subject, semester
            )

        enforce_faculty_assignment(session, actor, cg.class_id, subj.subject_id)

        if replace_existing:
            existing_uploads = session.execute(
                select(Upload).where(
                    Upload.college_id == cid,
                    Upload.faculty_id == actor.user_id,
                    Upload.class_id == cg.class_id,
                    Upload.subject_id == subj.subject_id,
                    Upload.upload_status == "processed",
                )
            ).scalars().all()
            for ex in existing_uploads:
                session.delete(ex)
            session.flush()

        ext = dataset_name.rsplit(".", 1)[-1].lower() if "." in dataset_name else "csv"
        upload = Upload(
            college_id=cid,
            faculty_id=actor.user_id,
            class_id=cg.class_id,
            subject_id=subj.subject_id,
            session_id=session_id,
            file_name=dataset_name,
            file_type=ext,
            upload_status="processed",
            row_count=len(records_df),
            good_count=good_c,
            avg_count=avg_c,
            risk_count=risk_c,
            uploaded_at=now,
        )
        session.add(upload)
        session.flush()

        for _, r in records_df.iterrows():
            s_code = anonymize_student_code(str(r["student_id"]))
            st_obj = session.execute(
                select(Student).where(
                    Student.college_id == cid,
                    Student.class_id == cg.class_id,
                    Student.student_code == s_code,
                )
            ).scalar_one_or_none()
            if st_obj is None:
                st_obj = Student(
                    college_id=cid,
                    class_id=cg.class_id,
                    student_code=s_code,
                    student_name=s_code,
                    status="active",
                )
                session.add(st_obj)
                session.flush()

            i1 = float(r["internal_1"])
            i2 = float(r["internal_2"])
            prev_p = float(r["previous_performance"]) if "previous_performance" in r and pd.notna(r["previous_performance"]) else None
            prev_bk = int(r["previous_backlogs"]) if "previous_backlogs" in r and pd.notna(r["previous_backlogs"]) else 0
            rec = AcademicRecord(
                college_id=cid,
                upload_id=upload.upload_id,
                student_id=st_obj.student_id,
                subject_id=subj.subject_id,
                attendance=float(r["attendance"]),
                internal_marks=round(i1 + i2, 1),
                internal_1=i1,
                internal_2=i2,
                assignment_marks=float(r["assignment"]),
                practical_marks=float(r["practical"]),
                previous_performance=prev_p,
                previous_backlogs=prev_bk,
                exam_marks=float(r["exam_marks"]),
                overall_score=float(r["overall_score"]),
                category=str(r["category"]),
                main_reason=str(r["main_reason"]),
                recovery_plan=str(r["recovery_plan"]),
                updated_at=now,
            )
            session.add(rec)
            session.flush()

            if generate_predictions:
                probs_val = r["ml_probabilities"] if "ml_probabilities" in r and isinstance(r["ml_probabilities"], dict) else {}
                conf_val = float(r["confidence"]) if "confidence" in r and pd.notna(r["confidence"]) else 0.0
                ml_cat_val = str(r["ml_predicted_category"]) if "ml_predicted_category" in r and pd.notna(r["ml_predicted_category"]) else str(r["category"])
                est_marks_val = float(r["ml_estimated_final_marks"]) if "ml_estimated_final_marks" in r and pd.notna(r["ml_estimated_final_marks"]) else float(r["overall_score"])
                rec_model_id = int(r["model_id"]) if "model_id" in r and pd.notna(r["model_id"]) else model_id

                session.add(
                    Prediction(
                        college_id=cid,
                        record_id=rec.record_id,
                        model_id=rec_model_id,
                        student_code=s_code,
                        attendance=float(r["attendance"]),
                        internal_1=i1,
                        internal_2=i2,
                        assignment=float(r["assignment"]),
                        practical=float(r["practical"]),
                        exam_marks=float(r["exam_marks"]),
                        overall_score=float(r["overall_score"]),
                        predicted_final_marks=est_marks_val,
                        predicted_category=str(r["category"]),
                        ml_category=ml_cat_val,
                        confidence=conf_val,
                        prediction_probabilities=json.dumps(probs_val),
                        main_reason=str(r["main_reason"]),
                        created_by=actor.username,
                        created_by_user_id=actor.user_id,
                        created_at=now,
                    )
                )

        log_audit(
            session,
            actor.user_id,
            cid,
            "UPLOAD_CLASS_DATASET" if generate_predictions else "UPLOAD_ACADEMIC_DATA",
            f"upload_id={upload.upload_id}, class={cg.class_name}, subject={subj.subject_name}, rows={len(records_df)}, predictions_generated={generate_predictions}",
        )
        return upload.upload_id


def generate_predictions_for_upload(
    auth_ctx: AuthContext,
    upload_id: int,
    apply_predictions_fn,
    db_url: str | None = None,
) -> dict:
    """
    Phase 4 Workflow Step 2: Generate ML predictions for an already saved pre-exam academic upload.
    Does NOT train supervised models on unlabelled uploads and excludes current final exam marks.
    """
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up or up.upload_status != "processed":
            raise ValueError("Processed academic upload not found.")
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        rows = session.execute(
            select(AcademicRecord, Student.student_code)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .where(AcademicRecord.college_id == up.college_id, AcademicRecord.upload_id == up.upload_id)
            .order_by(AcademicRecord.record_id.asc())
        ).all()
        if not rows:
            raise ValueError("No saved academic records found in this upload.")

        input_df = pd.DataFrame([
            {
                "record_id": int(rec.record_id),
                "student_id": str(code),
                "attendance": float(rec.attendance),
                "internal_1": float(rec.internal_1),
                "internal_2": float(rec.internal_2),
                "assignment": float(rec.assignment_marks),
                "practical": float(rec.practical_marks),
                "previous_performance": rec.previous_performance,
                "previous_backlogs": int(rec.previous_backlogs or 0),
                "overall_score": float(rec.overall_score),
                "category": str(rec.category),
                "main_reason": str(rec.main_reason),
                "recovery_plan": str(rec.recovery_plan),
            }
            for rec, code in rows
        ])

        cg_obj = session.get(ClassGroup, int(up.class_id)) if up.class_id else None
        crs_obj = session.get(Course, int(cg_obj.course_id)) if cg_obj else None
        up_dept_id = int(crs_obj.department_id) if crs_obj else None
        up_sess_id = int(cg_obj.session_id) if cg_obj else None

        import inspect

        fn_sig = inspect.signature(apply_predictions_fn)
        call_kw: dict = {"college_id": int(up.college_id), "db_url": db_url}
        if "department_id" in fn_sig.parameters:
            call_kw["department_id"] = up_dept_id
        if "subject_id" in fn_sig.parameters:
            call_kw["subject_id"] = int(up.subject_id) if up.subject_id else None
        if "session_id" in fn_sig.parameters:
            call_kw["session_id"] = up_sess_id

        scored_df, active_model_id, active_bundle = apply_predictions_fn(input_df, **call_kw)

        rec_map = {int(rec.record_id): (rec, str(code)) for rec, code in rows}
        rec_ids = list(rec_map.keys())

        # Remove prior predictions for these exact records so repeated Generate Predictions stays clean
        existing_preds = session.execute(
            select(Prediction).where(Prediction.college_id == up.college_id, Prediction.record_id.in_(rec_ids))
        ).scalars().all()
        for ep in existing_preds:
            session.delete(ep)
        session.flush()

        for _, sr in scored_df.iterrows():
            rid = int(sr["record_id"])
            rec, s_code = rec_map[rid]
            cat = str(sr.get("category") or rec.category)
            ovr = float(sr.get("overall_score") if pd.notna(sr.get("overall_score")) else rec.overall_score)
            reason = str(sr.get("main_reason") or rec.main_reason)
            rec.category = cat
            rec.overall_score = ovr
            rec.main_reason = reason
            rec.updated_at = now

            probs_val = sr["ml_probabilities"] if "ml_probabilities" in sr and isinstance(sr["ml_probabilities"], dict) else {}
            conf_avail_row = bool(sr["confidence_available"]) if "confidence_available" in sr else bool(active_bundle and active_bundle.get("probabilities_calibrated") and probs_val)
            conf_val = float(sr["confidence"]) if (conf_avail_row and "confidence" in sr and pd.notna(sr["confidence"])) else 0.0
            ml_cat_val = str(sr["ml_predicted_category"]) if "ml_predicted_category" in sr and pd.notna(sr["ml_predicted_category"]) else ("Policy Baseline" if not active_bundle else cat)
            est_marks_val = float(sr["ml_estimated_final_marks"]) if "ml_estimated_final_marks" in sr and pd.notna(sr["ml_estimated_final_marks"]) else ovr
            rec_model_id = int(sr["model_id"]) if "model_id" in sr and pd.notna(sr["model_id"]) else active_model_id
            exp_m = str(sr.get("explanation_method") or (active_bundle.get("selected_model_name", "ML") if active_bundle else "Institutional Policy Baseline (Non-ML)"))
            m_ver = str(active_bundle.get("model_version", "")) if active_bundle else "Policy-Rule-Only"

            session.add(
                Prediction(
                    college_id=up.college_id,
                    record_id=rid,
                    model_id=rec_model_id,
                    department_id=up_dept_id,
                    class_id=up.class_id,
                    subject_id=up.subject_id,
                    session_id=up_sess_id,
                    model_version=m_ver,
                    student_code=s_code,
                    attendance=float(rec.attendance),
                    internal_1=float(rec.internal_1),
                    internal_2=float(rec.internal_2),
                    assignment=float(rec.assignment_marks),
                    practical=float(rec.practical_marks),
                    previous_performance=rec.previous_performance,
                    previous_backlogs=int(rec.previous_backlogs or 0),
                    exam_marks=0.0,
                    overall_score=ovr,
                    predicted_final_marks=est_marks_val,
                    expected_final_marks_available=bool(active_bundle and active_bundle.get("regressor_pipeline") is not None),
                    predicted_category=cat,
                    ml_category=ml_cat_val,
                    confidence=conf_val,
                    confidence_available=conf_avail_row,
                    explanation_method=exp_m,
                    prediction_probabilities=json.dumps(probs_val),
                    main_reason=reason if active_bundle else f"[Policy Baseline — No Scoped ML Model] {reason}",
                    created_by=actor.username,
                    created_by_user_id=actor.user_id,
                    created_at=now,
                )
            )

        _refresh_upload_counts(session, up)
        log_audit(
            session,
            actor.user_id,
            up.college_id,
            "GENERATE_UPLOAD_PREDICTIONS",
            f"upload_id={up.upload_id}, count={len(scored_df)}, model_id={active_model_id}",
        )
        return {
            "upload_id": int(up.upload_id),
            "count": int(len(scored_df)),
            "good_count": int(up.good_count),
            "avg_count": int(up.avg_count),
            "risk_count": int(up.risk_count),
            "model_id": active_model_id,
            "model_name": active_bundle["selected_model_name"] if active_bundle else "Institutional Policy Baseline",
            "model_version": active_bundle["model_version"] if active_bundle else "Policy-Rule",
        }


def get_faculty_upload_history_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    """Return authorized upload history (processed + failed attempts) with prediction counts for Data Management."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)

        assigned_pairs = None
        if role == "faculty":
            assigned_pairs = {
                (int(c), int(s))
                for c, s in session.execute(
                    select(FacultyAssignment.class_id, FacultyAssignment.subject_id).where(
                        FacultyAssignment.college_id == cid,
                        FacultyAssignment.faculty_id == int(actor.user_id),
                    )
                ).all()
            }

        stmt = (
            select(
                Upload.upload_id,
                Upload.class_id,
                Upload.subject_id,
                Upload.faculty_id,
                Upload.file_name,
                Upload.file_type,
                Upload.upload_status,
                AcademicSession.session_name,
                Course.course_name,
                ClassGroup.class_name,
                Subject.subject_name,
                Upload.row_count,
                Upload.good_count,
                Upload.avg_count,
                Upload.risk_count,
                Upload.uploaded_at,
            )
            .outerjoin(ClassGroup, ClassGroup.class_id == Upload.class_id)
            .outerjoin(Course, Course.course_id == ClassGroup.course_id)
            .outerjoin(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .outerjoin(Subject, Subject.subject_id == Upload.subject_id)
            .where(Upload.college_id == cid, Upload.upload_status != "historical_training")
            .order_by(Upload.upload_id.desc())
        )
        if role == "faculty":
            stmt = stmt.where(Upload.faculty_id == int(actor.user_id))

        raw_rows = [dict(r) for r in session.execute(stmt).mappings().all()]
        if role == "faculty" and assigned_pairs is not None:
            filtered_rows = []
            for r in raw_rows:
                c_i = r.get("class_id")
                s_i = r.get("subject_id")
                if c_i is not None and s_i is not None:
                    if (int(c_i), int(s_i)) in assigned_pairs:
                        filtered_rows.append(r)
                elif r.get("upload_status") == "validation_failed":
                    filtered_rows.append(r)
            raw_rows = filtered_rows

        pred_counts_rows = session.execute(
            select(AcademicRecord.upload_id, func.count(Prediction.prediction_id))
            .join(Prediction, Prediction.record_id == AcademicRecord.record_id)
            .where(AcademicRecord.college_id == cid)
            .group_by(AcademicRecord.upload_id)
        ).all()
        pred_counts = {int(uid): int(cnt) for uid, cnt in pred_counts_rows}

        for r in raw_rows:
            uid = int(r["upload_id"])
            p_cnt = pred_counts.get(uid, 0)
            r["prediction_count"] = p_cnt
            r["prediction_status"] = "Generated" if p_cnt > 0 else ("Not Generated" if r["upload_status"] == "processed" else "N/A")

        return pd.DataFrame(raw_rows)


def import_bulk_attendance_sheet(
    auth_ctx: AuthContext,
    upload_id: int,
    att_date: str,
    att_df: pd.DataFrame,
    classify_fn,
    db_url: str | None = None,
) -> dict:
    """
    Phase 4: Import attendance updates from a CSV/Excel DataFrame for an authorized class upload.
    Supports either 'Attendance' (%) OR 'Status' (Present/Absent) columns with strict validation.
    """
    if att_df is None or att_df.empty:
        return {"updated": 0, "failed": 1, "errors_df": pd.DataFrame([{"row_number": 1, "student_id": "", "error": "Uploaded attendance file is empty."}])}

    cols_lower = {str(c).strip().lower(): c for c in att_df.columns}
    sid_col = next((orig for cl, orig in cols_lower.items() if any(p in cl for p in ["student_id", "student id", "student_code", "enrollment", "roll"])), None)
    att_col = next((orig for cl, orig in cols_lower.items() if "attendance" in cl or cl in ("att", "att %", "attendance %")), None)
    stat_col = next((orig for cl, orig in cols_lower.items() if "status" in cl), None)

    if not sid_col or (not att_col and not stat_col):
        return {
            "updated": 0,
            "failed": len(att_df),
            "errors_df": pd.DataFrame([{"row_number": 1, "student_id": "", "error": "Required columns: Student_ID and either Attendance (%) or Status (Present/Absent)."}]),
        }

    now = utcnow_str()
    updated = 0
    errors = []

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up:
            raise ValueError("Selected class upload not found.")
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        rec_rows = session.execute(
            select(AcademicRecord, Student.student_code)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .where(AcademicRecord.upload_id == up.upload_id, AcademicRecord.college_id == up.college_id)
        ).all()
        rec_by_code = {str(code): rec for rec, code in rec_rows}

        for r_idx, (_, r) in enumerate(att_df.iterrows(), start=2):
            raw_sid = r.get(sid_col)
            if pd.isna(raw_sid) or not str(raw_sid).strip():
                errors.append({"row_number": r_idx, "student_id": "(Blank)", "error": "Missing Student ID."})
                continue
            anon_code = anonymize_student_code(str(raw_sid).strip())
            rec = rec_by_code.get(anon_code)
            if not rec:
                errors.append({"row_number": r_idx, "student_id": str(raw_sid).strip(), "error": f"Student '{anon_code}' not found in this uploaded class."})
                continue

            log_status = "Present"
            if att_col and not pd.isna(r.get(att_col)) and str(r.get(att_col)).strip() != "":
                val_s = str(r.get(att_col)).strip().rstrip("%").strip()
                try:
                    new_att = float(val_s)
                except ValueError:
                    errors.append({"row_number": r_idx, "student_id": anon_code, "error": f"Invalid Attendance value '{r.get(att_col)}'."})
                    continue
                if new_att < 0.0 or new_att > 100.0:
                    errors.append({"row_number": r_idx, "student_id": anon_code, "error": f"Attendance {new_att:g}% outside valid 0–100 range."})
                    continue
                new_att = round(new_att, 1)
                log_status = "Present" if new_att >= float(rec.attendance) else "Absent"
            elif stat_col and not pd.isna(r.get(stat_col)):
                st_str = str(r.get(stat_col)).strip().capitalize()
                if st_str not in ("Present", "Absent"):
                    errors.append({"row_number": r_idx, "student_id": anon_code, "error": f"Status '{st_str}' must be Present or Absent."})
                    continue
                log_status = st_str
                session_val = 100.0 if st_str == "Present" else 0.0
                new_att = max(0.0, min(100.0, round((float(rec.attendance) * 24.0 + session_val) / 25.0, 1)))
            else:
                errors.append({"row_number": r_idx, "student_id": anon_code, "error": "Missing both Attendance % and Status value."})
                continue

            cat, ovr, reason, recovery = classify_fn(
                new_att, rec.internal_1, rec.internal_2, rec.assignment_marks, rec.practical_marks, rec.exam_marks, college_id=up.college_id
            )
            rec.attendance = new_att
            rec.overall_score = ovr
            rec.category = cat
            rec.main_reason = reason
            rec.recovery_plan = recovery
            rec.updated_at = now
            session.add(
                AttendanceLog(
                    college_id=up.college_id,
                    dataset_id=up.upload_id,
                    student_id=anon_code,
                    attendance_date=att_date,
                    status=log_status,
                    marked_by=actor.name,
                    created_at=now,
                )
            )
            updated += 1

        _refresh_upload_counts(session, up)
        log_audit(session, actor.user_id, up.college_id, "ATTENDANCE_IMPORT", f"upload_id={up.upload_id}, updated={updated}, failed={len(errors)}")

    return {
        "updated": updated,
        "failed": len(errors),
        "errors_df": pd.DataFrame(errors) if errors else pd.DataFrame(columns=["row_number", "student_id", "error"]),
    }


def record_failed_upload_attempt(
    auth_ctx: AuthContext,
    dataset_name: str,
    class_id: int | None,
    subject_id: int | None,
    total_rows: int,
    error_summary: str,
    db_url: str | None = None,
) -> int:
    """Persist failed upload audit trail so administrators and faculty can monitor upload validation errors."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        if class_id is not None:
            cg = session.get(ClassGroup, int(class_id))
            if not cg:
                raise ValueError("Selected class does not exist.")
            enforce_college_scope(actor, cg.college_id)
        if subject_id is not None:
            subj = session.get(Subject, int(subject_id))
            if not subj:
                raise ValueError("Selected subject does not exist.")
            enforce_college_scope(actor, subj.college_id)
        if normalize_role(actor.role) == "faculty" and class_id is not None and subject_id is not None:
            enforce_faculty_assignment(session, actor, int(class_id), int(subject_id))

        ext = dataset_name.rsplit(".", 1)[-1].lower() if "." in dataset_name else "csv"
        up = Upload(
            college_id=int(actor.college_id),
            faculty_id=actor.user_id,
            class_id=class_id,
            subject_id=subject_id,
            session_id=None,
            file_name=dataset_name,
            file_type=ext,
            upload_status="validation_failed",
            row_count=int(total_rows),
            good_count=0,
            avg_count=0,
            risk_count=0,
            uploaded_at=utcnow_str(),
        )
        session.add(up)
        session.flush()
        log_audit(session, actor.user_id, actor.college_id, "UPLOAD_VALIDATION_FAILED", f"file={dataset_name}, {error_summary}")
        return up.upload_id


def get_uploads_df(auth_ctx: AuthContext, only_own: bool = False, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        role = normalize_role(actor.role)

        stmt = (
            select(
                Upload.upload_id.label("id"),
                Upload.upload_id,
                Upload.college_id,
                Upload.class_id,
                Upload.subject_id,
                Upload.file_name.label("dataset_name"),
                Department.department_name,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_name,
                Subject.subject_name.label("subject"),
                ClassGroup.semester,
                User.username.label("uploaded_by"),
                User.name.label("faculty_name"),
                Upload.row_count,
                Upload.good_count,
                Upload.avg_count,
                Upload.risk_count,
                Upload.uploaded_at,
            )
            .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(Department, Department.department_id == Course.department_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == Upload.subject_id)
            .join(User, User.user_id == Upload.faculty_id)
            .where(Upload.college_id == int(actor.college_id), Upload.upload_status == "processed")
        )

        if role == "faculty" or only_own:
            assigned_pairs = session.execute(
                select(FacultyAssignment.class_id, FacultyAssignment.subject_id).where(
                    FacultyAssignment.college_id == int(actor.college_id),
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).all()
            if role == "faculty":
                if not assigned_pairs:
                    return pd.DataFrame()
                assigned_ids = set((int(c), int(s)) for c, s in assigned_pairs)
                rows = [
                    dict(r)
                    for r in session.execute(stmt.where(Upload.faculty_id == actor.user_id).order_by(Upload.upload_id.desc())).mappings().all()
                    if (int(r["class_id"]), int(r["subject_id"])) in assigned_ids
                ]
                return pd.DataFrame(rows)
            stmt = stmt.where(Upload.faculty_id == int(actor.user_id))

        rows = session.execute(stmt.order_by(Upload.upload_id.desc())).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def get_academic_records_df(
    auth_ctx: AuthContext | None = None,
    upload_id: int | None = None,
    only_own: bool = False,
    db_url: str | None = None,
) -> pd.DataFrame:
    with get_session(db_url) as session:
        if auth_ctx is None:
            # Global ML helper call (no user PII, anonymised student_code features only)
            stmt = _academic_records_base_select()
            if upload_id is not None:
                stmt = stmt.where(AcademicRecord.upload_id == int(upload_id))
            rows = session.execute(stmt.order_by(AcademicRecord.overall_score.desc())).mappings().all()
            return pd.DataFrame([dict(r) for r in rows])

        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        role = normalize_role(actor.role)

        if upload_id is not None:
            up = session.get(Upload, int(upload_id))
            if not up:
                return pd.DataFrame()
            enforce_college_scope(actor, up.college_id)
            if role == "faculty":
                enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        stmt = _academic_records_base_select().where(AcademicRecord.college_id == int(actor.college_id))
        if upload_id is not None:
            stmt = stmt.where(AcademicRecord.upload_id == int(upload_id))

        if role == "faculty":
            stmt = stmt.join(
                FacultyAssignment,
                (FacultyAssignment.college_id == AcademicRecord.college_id)
                & (FacultyAssignment.class_id == Upload.class_id)
                & (FacultyAssignment.subject_id == AcademicRecord.subject_id)
                & (FacultyAssignment.faculty_id == int(actor.user_id)),
            ).where(Upload.faculty_id == int(actor.user_id))
        elif only_own:
            stmt = stmt.where(Upload.faculty_id == int(actor.user_id))

        rows = session.execute(stmt.order_by(AcademicRecord.overall_score.desc())).mappings().all()
        df = pd.DataFrame([dict(r) for r in rows])
        if df.empty:
            return df

        rec_ids = [int(x) for x in df["record_id"].tolist()]
        pred_rows = session.execute(
            select(
                Prediction.record_id,
                Prediction.confidence,
                Prediction.ml_category,
                Prediction.prediction_probabilities,
                MLModelRegistry.model_version,
                MLModelRegistry.model_name,
            )
            .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
            .where(Prediction.record_id.in_(rec_ids))
            .order_by(Prediction.prediction_id.desc())
        ).mappings().all()

        latest_pred: dict[int, dict] = {}
        for pr in pred_rows:
            rid = int(pr["record_id"])
            if rid not in latest_pred:
                latest_pred[rid] = dict(pr)

        df["confidence"] = df["record_id"].apply(lambda x: latest_pred.get(int(x), {}).get("confidence", 0.0))
        df["ml_category"] = df["record_id"].apply(lambda x: latest_pred.get(int(x), {}).get("ml_category", "Policy Baseline"))
        df["prediction_probabilities"] = df["record_id"].apply(lambda x: latest_pred.get(int(x), {}).get("prediction_probabilities", "{}"))
        df["model_version"] = df["record_id"].apply(
            lambda x: (
                f"{latest_pred[int(x)]['model_name']} ({latest_pred[int(x)]['model_version']})"
                if int(x) in latest_pred and latest_pred[int(x)].get("model_version")
                else "Policy Baseline"
            )
        )
        return df


def get_college_upload_history_df(auth_ctx: AuthContext, db_url: str | None = None) -> pd.DataFrame:
    """Return full upload history (processed + validation_failed) strictly scoped to the College Admin's college."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        stmt = (
            select(
                Upload.upload_id,
                Upload.file_name,
                Upload.file_type,
                Upload.upload_status,
                User.username.label("faculty_username"),
                User.name.label("faculty_name"),
                ClassGroup.class_name,
                Subject.subject_name,
                Upload.row_count,
                Upload.good_count,
                Upload.avg_count,
                Upload.risk_count,
                Upload.uploaded_at,
            )
            .join(User, User.user_id == Upload.faculty_id)
            .outerjoin(ClassGroup, ClassGroup.class_id == Upload.class_id)
            .outerjoin(Subject, Subject.subject_id == Upload.subject_id)
            .where(Upload.college_id == int(actor.college_id), Upload.upload_status != "historical_training")
            .order_by(Upload.upload_id.desc())
        )
        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([dict(r) for r in rows])


def _academic_records_base_select():
    return (
        select(
            AcademicRecord.record_id.label("id"),
            AcademicRecord.record_id,
            AcademicRecord.college_id,
            AcademicRecord.upload_id.label("dataset_id"),
            AcademicRecord.upload_id,
            Student.student_code.label("student_id"),
            Student.student_id.label("student_pk"),
            Department.department_name,
            Course.course_name,
            AcademicSession.session_name,
            ClassGroup.class_id,
            ClassGroup.class_name,
            Subject.subject_id,
            Subject.subject_name.label("subject"),
            ClassGroup.semester,
            AcademicRecord.attendance,
            AcademicRecord.internal_1,
            AcademicRecord.internal_2,
            AcademicRecord.internal_marks,
            AcademicRecord.assignment_marks.label("assignment"),
            AcademicRecord.practical_marks.label("practical"),
            AcademicRecord.previous_performance,
            AcademicRecord.previous_backlogs,
            AcademicRecord.exam_marks,
            AcademicRecord.overall_score,
            AcademicRecord.category,
            AcademicRecord.main_reason,
            AcademicRecord.recovery_plan,
            User.username.label("uploaded_by"),
            User.name.label("faculty_name"),
            AcademicRecord.updated_at,
        )
        .join(Student, Student.student_id == AcademicRecord.student_id)
        .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
        .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
        .join(Course, Course.course_id == ClassGroup.course_id)
        .join(Department, Department.department_id == Course.department_id)
        .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
        .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
        .join(User, User.user_id == Upload.faculty_id)
    )


def delete_upload(auth_ctx: AuthContext, upload_id: int, db_url: str | None = None):
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up:
            return
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))
            if int(up.faculty_id) != int(actor.user_id):
                raise PermissionError("Access denied: you can only delete your own uploads.")
        log_audit(session, actor.user_id, actor.college_id, "DELETE_UPLOAD", f"upload_id={up.upload_id}")
        session.delete(up)


def recalculate_college_records(auth_ctx: AuthContext, classify_fn, db_url: str | None = None):
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin"])
        cid = int(actor.college_id)
        recs = session.execute(select(AcademicRecord).where(AcademicRecord.college_id == cid)).scalars().all()
        for r in recs:
            cat, ovr, reason, recovery = classify_fn(
                r.attendance, r.internal_1, r.internal_2, r.assignment_marks, r.practical_marks, r.exam_marks, college_id=cid
            )
            r.overall_score = ovr
            r.category = cat
            r.main_reason = reason
            r.recovery_plan = recovery
            r.updated_at = now
        ups = session.execute(select(Upload).where(Upload.college_id == cid)).scalars().all()
        for up in ups:
            _refresh_upload_counts(session, up)
        log_audit(session, actor.user_id, cid, "RECALCULATE_COLLEGE_RECORDS", f"records={len(recs)}")


def _refresh_upload_counts(session, up: Upload):
    cats = session.execute(select(AcademicRecord.category).where(AcademicRecord.upload_id == up.upload_id)).scalars().all()
    up.row_count = len(cats)
    up.good_count = sum(1 for c in cats if c == "Good")
    up.avg_count = sum(1 for c in cats if c == "Average")
    up.risk_count = sum(1 for c in cats if c == "At Risk")


def _sync_intervention_progress(
    session,
    college_id: int,
    upload_id: int,
    student_code: str,
    latest_overall: float,
    latest_attendance: float,
    now: str,
    subject_id: int | None = None,
):
    stmt = select(Intervention).where(
        Intervention.college_id == int(college_id),
        Intervention.student_id == student_code,
    )
    if subject_id is not None:
        stmt = stmt.where((Intervention.dataset_id == int(upload_id)) | (Intervention.subject_id == int(subject_id)))
    else:
        stmt = stmt.where(Intervention.dataset_id == int(upload_id))
    for iv in session.execute(stmt).scalars().all():
        iv.latest_overall = float(latest_overall)
        iv.latest_attendance = float(latest_attendance)
        iv.updated_at = now


def record_bulk_attendance(
    auth_ctx: AuthContext,
    upload_id: int,
    att_date: str,
    records: list,
    classify_fn,
    db_url: str | None = None,
) -> int:
    now = utcnow_str()
    updated = 0
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up:
            return 0
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        for sid_code, status in records:
            if status not in ("Present", "Absent"):
                continue
            row = session.execute(
                select(AcademicRecord)
                .join(Student, Student.student_id == AcademicRecord.student_id)
                .where(AcademicRecord.upload_id == up.upload_id, Student.student_code == sid_code)
            ).scalar_one_or_none()
            if not row:
                continue
            session_val = 100.0 if status == "Present" else 0.0
            new_att = max(0.0, min(100.0, round((float(row.attendance) * 24.0 + session_val) / 25.0, 1)))
            cat, ovr, reason, recovery = classify_fn(
                new_att, row.internal_1, row.internal_2, row.assignment_marks, row.practical_marks, row.exam_marks, college_id=up.college_id
            )
            row.attendance = new_att
            row.overall_score = ovr
            row.category = cat
            row.main_reason = reason
            row.recovery_plan = recovery
            row.updated_at = now
            session.add(
                AttendanceLog(
                    college_id=up.college_id,
                    dataset_id=up.upload_id,
                    student_id=sid_code,
                    attendance_date=att_date,
                    status=status,
                    marked_by=actor.name,
                    created_at=now,
                )
            )
            _sync_intervention_progress(
                session, up.college_id, up.upload_id, sid_code, ovr, new_att, now, subject_id=up.subject_id
            )
            updated += 1

        _refresh_upload_counts(session, up)
        log_audit(session, actor.user_id, up.college_id, "BULK_ATTENDANCE", f"upload_id={up.upload_id}, updated={updated}")
    return updated


def update_student_marks(
    auth_ctx: AuthContext,
    upload_id: int,
    student_code: str,
    i1: float,
    i2: float,
    asn: float,
    prac: float,
    exam: float,
    classify_fn,
    db_url: str | None = None,
):
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up:
            return None
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        row = session.execute(
            select(AcademicRecord)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .where(AcademicRecord.upload_id == up.upload_id, Student.student_code == student_code)
        ).scalar_one_or_none()
        if not row:
            return None

        cat, ovr, reason, recovery = classify_fn(row.attendance, i1, i2, asn, prac, exam, college_id=up.college_id)
        row.internal_1 = float(i1)
        row.internal_2 = float(i2)
        row.internal_marks = round(float(i1) + float(i2), 1)
        row.assignment_marks = float(asn)
        row.practical_marks = float(prac)
        row.exam_marks = float(exam)
        row.overall_score = ovr
        row.category = cat
        row.main_reason = reason
        row.recovery_plan = recovery
        row.updated_at = now

        for a_type, score_val, max_val in [
            ("Internal Test 1", i1, 28),
            ("Internal Test 2", i2, 42),
            ("Assignment", asn, 10),
            ("Practical", prac, 50),
            ("Exam Benchmark", exam, 100),
        ]:
            session.add(
                MarksLog(
                    college_id=up.college_id,
                    dataset_id=up.upload_id,
                    student_id=student_code,
                    assessment_type=a_type,
                    score=float(score_val),
                    max_score=float(max_val),
                    updated_by=actor.name,
                    created_at=now,
                )
            )

        _sync_intervention_progress(
            session, up.college_id, up.upload_id, student_code, ovr, float(row.attendance), now, subject_id=up.subject_id
        )

        _refresh_upload_counts(session, up)
        log_audit(session, actor.user_id, up.college_id, "UPDATE_STUDENT_MARKS", f"student={student_code}, overall={ovr}")
        return {"student_id": student_code, "overall_score": ovr, "category": cat, "main_reason": reason}


def add_intervention(
    auth_ctx: AuthContext,
    upload_id: int,
    student_code: str,
    subject: str,
    action_plan: str,
    baseline_overall: float,
    db_url: str | None = None,
):
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        up = session.get(Upload, int(upload_id))
        if not up:
            raise ValueError("Upload not found.")
        enforce_college_scope(actor, up.college_id)
        if normalize_role(actor.role) == "faculty":
            enforce_faculty_assignment(session, actor, int(up.class_id), int(up.subject_id))

        anon_code = anonymize_student_code(student_code)
        rec = session.execute(
            select(AcademicRecord)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .where(AcademicRecord.upload_id == up.upload_id, Student.student_code == anon_code)
        ).scalar_one_or_none()
        base_att = float(rec.attendance) if rec else 0.0

        session.add(
            Intervention(
                college_id=int(actor.college_id),
                dataset_id=up.upload_id,
                class_id=up.class_id,
                subject_id=up.subject_id,
                student_id=anon_code,
                subject=subject,
                faculty_name=actor.name,
                faculty_id=actor.user_id,
                reason_for_intervention=rec.main_reason if rec else "",
                suggested_support=rec.recovery_plan if rec else "",
                action_plan=action_plan.strip(),
                status="Pending",
                baseline_overall=float(baseline_overall),
                latest_overall=float(baseline_overall),
                baseline_attendance=base_att,
                latest_attendance=base_att,
                created_at=now,
                updated_at=now,
            )
        )
        log_audit(session, actor.user_id, actor.college_id, "ADD_INTERVENTION", f"student={anon_code}")


def update_intervention_status(
    auth_ctx: AuthContext,
    intervention_id: int,
    status: str,
    db_url: str | None = None,
):
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        iv = session.get(Intervention, int(intervention_id))
        if not iv:
            return
        enforce_college_scope(actor, iv.college_id)
        if normalize_role(actor.role) == "faculty" and iv.faculty_id not in (None, actor.user_id):
            raise PermissionError("Access denied: you can only update your own mentoring interventions.")
        iv.status = status
        iv.updated_at = utcnow_str()


def get_interventions_df(auth_ctx: AuthContext, only_own: bool = False, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        stmt = select(Intervention).where(Intervention.college_id == int(actor.college_id))
        if normalize_role(actor.role) == "faculty" or only_own:
            stmt = stmt.where(
                (Intervention.faculty_id == int(actor.user_id))
                | (Intervention.faculty_id.is_(None) & (Intervention.faculty_name == actor.name))
            )
        rows = session.execute(stmt.order_by(Intervention.id.desc())).scalars().all()
        return pd.DataFrame([
            {
                "id": r.id,
                "college_id": r.college_id,
                "dataset_id": r.dataset_id,
                "class_id": r.class_id,
                "subject_id": r.subject_id,
                "student_id": r.student_id,
                "subject": r.subject,
                "faculty_name": r.faculty_name,
                "reason_for_intervention": r.reason_for_intervention or "",
                "suggested_support": r.suggested_support or "",
                "action_plan": r.action_plan,
                "action_taken": r.action_taken or "",
                "follow_up_date": r.follow_up_date or "",
                "follow_up_outcome": r.follow_up_outcome or "",
                "status": r.status,
                "baseline_overall": r.baseline_overall,
                "latest_overall": r.latest_overall,
                "baseline_attendance": r.baseline_attendance or 0.0,
                "latest_attendance": r.latest_attendance or 0.0,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
            }
            for r in rows
        ])


VALID_MENTORING_STATUSES = ("Open", "In Progress", "Completed")


def create_mentoring_plan(
    auth_ctx: AuthContext,
    student_code: str,
    class_id: int,
    subject_id: int,
    action_plan: str,
    reason_for_intervention: str = "",
    suggested_support: str = "",
    action_taken: str = "",
    follow_up_date: str = "",
    follow_up_outcome: str = "",
    status: str = "Open",
    upload_id: int | None = None,
    db_url: str | None = None,
) -> int:
    """Phase 7: Create a structured closed-loop mentoring plan with strict college & faculty assignment checks."""
    clean_plan = str(action_plan or "").strip()
    if not clean_plan:
        raise ValueError("Mentoring action plan cannot be empty.")
    if status not in VALID_MENTORING_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Expected one of {VALID_MENTORING_STATUSES}.")

    now = utcnow_str()
    clean_code = anonymize_student_code(student_code)

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        role = normalize_role(actor.role)

        cg = session.get(ClassGroup, int(class_id))
        subj = session.get(Subject, int(subject_id))
        if not cg or not subj:
            raise ValueError("Selected class or subject does not exist.")
        enforce_college_scope(actor, cg.college_id)
        enforce_college_scope(actor, subj.college_id)
        if role == "faculty":
            enforce_faculty_assignment(session, actor, int(class_id), int(subject_id))

        cid = int(cg.college_id)
        stu = session.execute(
            select(Student).where(
                Student.college_id == cid,
                Student.class_id == int(class_id),
                Student.student_code == clean_code,
            )
        ).scalar_one_or_none()
        if not stu:
            raise ValueError("Selected student does not belong to the authorized class.")

        rec = session.execute(
            select(AcademicRecord)
            .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
            .where(
                AcademicRecord.college_id == cid,
                AcademicRecord.student_id == stu.student_id,
                AcademicRecord.subject_id == int(subject_id),
                Upload.class_id == int(class_id),
            )
            .order_by(AcademicRecord.record_id.desc())
        ).scalars().first()

        base_ovr = float(rec.overall_score) if rec else 0.0
        base_att = float(rec.attendance) if rec else 0.0
        target_up_id = int(upload_id) if upload_id is not None else (int(rec.upload_id) if rec else None)

        iv = Intervention(
            college_id=cid,
            dataset_id=target_up_id,
            class_id=int(class_id),
            subject_id=int(subject_id),
            student_id=clean_code,
            subject=subj.subject_name,
            faculty_name=actor.name,
            faculty_id=actor.user_id,
            reason_for_intervention=str(reason_for_intervention or (rec.main_reason if rec else "")).strip(),
            suggested_support=str(suggested_support or (rec.recovery_plan if rec else "")).strip(),
            action_plan=clean_plan,
            action_taken=str(action_taken or "").strip(),
            follow_up_date=str(follow_up_date or "").strip(),
            follow_up_outcome=str(follow_up_outcome or "").strip(),
            status=status,
            baseline_overall=base_ovr,
            latest_overall=base_ovr,
            baseline_attendance=base_att,
            latest_attendance=base_att,
            created_at=now,
            updated_at=now,
        )
        session.add(iv)
        session.flush()
        log_audit(session, actor.user_id, cid, "CREATE_MENTORING_PLAN", f"id={iv.id}, student={clean_code}, subject={subj.subject_name}")
        return int(iv.id)


def update_mentoring_plan(
    auth_ctx: AuthContext,
    intervention_id: int,
    status: str | None = None,
    action_taken: str | None = None,
    follow_up_date: str | None = None,
    follow_up_outcome: str | None = None,
    action_plan: str | None = None,
    db_url: str | None = None,
) -> dict:
    """Phase 7: Update mentoring action taken, follow-up date/outcome, status, and refresh latest academic scores."""
    if status is not None and status not in VALID_MENTORING_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Expected one of {VALID_MENTORING_STATUSES}.")

    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        role = normalize_role(actor.role)

        iv = session.get(Intervention, int(intervention_id))
        if not iv:
            raise ValueError("Mentoring plan not found.")
        enforce_college_scope(actor, iv.college_id)
        if role == "faculty":
            if iv.class_id is not None and iv.subject_id is not None:
                enforce_faculty_assignment(session, actor, int(iv.class_id), int(iv.subject_id))
            elif iv.faculty_id not in (None, actor.user_id):
                raise PermissionError("Access denied: you can only update your own mentoring plans.")

        if status is not None:
            iv.status = status
        if action_taken is not None:
            iv.action_taken = str(action_taken).strip()
        if follow_up_date is not None:
            iv.follow_up_date = str(follow_up_date).strip()
        if follow_up_outcome is not None:
            iv.follow_up_outcome = str(follow_up_outcome).strip()
        if action_plan is not None and str(action_plan).strip():
            iv.action_plan = str(action_plan).strip()

        # Refresh latest academic progress from newest record for this student
        rec_q = (
            select(AcademicRecord)
            .join(Student, Student.student_id == AcademicRecord.student_id)
            .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
            .where(AcademicRecord.college_id == iv.college_id, Student.student_code == iv.student_id)
        )
        if iv.subject_id is not None:
            rec_q = rec_q.where(AcademicRecord.subject_id == int(iv.subject_id))
        if iv.class_id is not None:
            rec_q = rec_q.where(Upload.class_id == int(iv.class_id))
        latest_rec = session.execute(rec_q.order_by(AcademicRecord.record_id.desc())).scalars().first()
        if latest_rec:
            iv.latest_overall = float(latest_rec.overall_score)
            iv.latest_attendance = float(latest_rec.attendance)

        iv.updated_at = now
        log_audit(session, actor.user_id, iv.college_id, "UPDATE_MENTORING_PLAN", f"id={iv.id}, status={iv.status}")
        return {
            "id": int(iv.id),
            "student_id": iv.student_id,
            "status": iv.status,
            "baseline_overall": float(iv.baseline_overall),
            "latest_overall": float(iv.latest_overall),
            "overall_delta": round(float(iv.latest_overall) - float(iv.baseline_overall), 1),
            "baseline_attendance": float(iv.baseline_attendance or 0.0),
            "latest_attendance": float(iv.latest_attendance or 0.0),
            "attendance_delta": round(float(iv.latest_attendance or 0.0) - float(iv.baseline_attendance or 0.0), 1),
        }


def get_mentoring_workspace_data(
    auth_ctx: AuthContext,
    class_filter_pair: tuple[int, int] | None = None,
    status_filter: str = "All",
    db_url: str | None = None,
) -> dict:
    """
    Phase 7: Fetch backend-authorized students requiring review, evaluated roster,
    and full closed-loop mentoring plans with live academic progress comparisons.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "college_admin"])
        role = normalize_role(actor.role)
        cid = int(actor.college_id)
        thresholds = get_college_thresholds(college_id=cid, db_url=db_url)

        assign_stmt = (
            select(
                FacultyAssignment.assignment_id,
                Course.course_name,
                AcademicSession.session_name,
                ClassGroup.class_id,
                ClassGroup.class_name,
                ClassGroup.semester,
                ClassGroup.section,
                Subject.subject_id,
                Subject.subject_name,
                Subject.subject_code,
            )
            .join(ClassGroup, ClassGroup.class_id == FacultyAssignment.class_id)
            .join(Course, Course.course_id == ClassGroup.course_id)
            .join(AcademicSession, AcademicSession.session_id == ClassGroup.session_id)
            .join(Subject, Subject.subject_id == FacultyAssignment.subject_id)
            .where(FacultyAssignment.college_id == cid)
            .order_by(AcademicSession.session_name.desc(), ClassGroup.class_name.asc(), Subject.subject_name.asc())
        )
        if role == "faculty":
            assign_stmt = assign_stmt.where(FacultyAssignment.faculty_id == int(actor.user_id))

        all_assigns = [dict(r) for r in session.execute(assign_stmt).mappings().all()]
        if class_filter_pair is not None:
            filtered_assigns = [
                r for r in all_assigns
                if (int(r["class_id"]), int(r["subject_id"])) == (int(class_filter_pair[0]), int(class_filter_pair[1]))
            ]
        else:
            filtered_assigns = all_assigns

        assigned_pairs = {(int(r["class_id"]), int(r["subject_id"])) for r in filtered_assigns}
        assigned_class_ids = sorted({int(r["class_id"]) for r in filtered_assigns})

        latest_recs_map: dict[tuple[int, int, int], dict] = {}
        latest_by_code_subj: dict[tuple[str, str], dict] = {}
        if assigned_pairs:
            rec_rows = session.execute(
                select(
                    AcademicRecord.record_id,
                    AcademicRecord.upload_id,
                    AcademicRecord.student_id.label("student_pk"),
                    AcademicRecord.subject_id,
                    Upload.class_id,
                    Student.student_code.label("student_id"),
                    ClassGroup.class_name,
                    ClassGroup.semester,
                    ClassGroup.section,
                    Subject.subject_name.label("subject_name"),
                    Subject.subject_code,
                    AcademicRecord.attendance,
                    AcademicRecord.overall_score,
                    AcademicRecord.category,
                    AcademicRecord.main_reason,
                    AcademicRecord.recovery_plan,
                    AcademicRecord.updated_at,
                )
                .select_from(AcademicRecord)
                .join(Upload, (Upload.upload_id == AcademicRecord.upload_id) & (Upload.upload_status == "processed"))
                .join(Student, Student.student_id == AcademicRecord.student_id)
                .join(ClassGroup, ClassGroup.class_id == Upload.class_id)
                .join(Subject, Subject.subject_id == AcademicRecord.subject_id)
                .where(AcademicRecord.college_id == cid, Upload.class_id.in_(assigned_class_ids))
                .order_by(AcademicRecord.record_id.desc())
            ).mappings().all()
            for r in rec_rows:
                rd = dict(r)
                if (int(rd["class_id"]), int(rd["subject_id"])) not in assigned_pairs:
                    continue
                key = (int(rd["student_pk"]), int(rd["class_id"]), int(rd["subject_id"]))
                if key not in latest_recs_map:
                    latest_recs_map[key] = rd
                    latest_by_code_subj[(rd["student_id"], rd["subject_name"])] = rd

        roster_list = list(latest_recs_map.values())

        # Mentoring plans
        all_subj_names = {r["subject_name"] for r in filtered_assigns}
        all_up_ids = {int(r["upload_id"]) for r in roster_list}
        iv_stmt = (
            select(Intervention, ClassGroup.class_name)
            .outerjoin(ClassGroup, ClassGroup.class_id == Intervention.class_id)
            .where(Intervention.college_id == cid)
            .order_by(Intervention.id.desc())
        )
        if role == "faculty":
            iv_stmt = iv_stmt.where(
                (Intervention.faculty_id == int(actor.user_id))
                | (Intervention.faculty_id.is_(None) & (Intervention.faculty_name == actor.name))
            )

        iv_rows = []
        active_plan_keys = set()
        for iv, cname in session.execute(iv_stmt).all():
            if class_filter_pair is not None:
                matches_pair = (iv.class_id == int(class_filter_pair[0]) and iv.subject_id == int(class_filter_pair[1]))
                matches_legacy = (iv.dataset_id in all_up_ids) or (iv.subject in all_subj_names)
                if not (matches_pair or matches_legacy):
                    continue

            norm_stat = "Open" if iv.status == "Pending" else iv.status
            if status_filter != "All" and norm_stat != status_filter:
                pass

            if norm_stat in ("Open", "In Progress"):
                active_plan_keys.add((iv.student_id, iv.subject))

            rec_now = latest_by_code_subj.get((iv.student_id, iv.subject))
            cur_ovr = float(rec_now["overall_score"]) if rec_now else float(iv.latest_overall)
            cur_att = float(rec_now["attendance"]) if rec_now else float(iv.latest_attendance or 0.0)
            base_att = float(iv.baseline_attendance or 0.0)
            iv_rows.append(
                {
                    "id": int(iv.id),
                    "student_id": iv.student_id,
                    "class_id": iv.class_id,
                    "class_name": cname or (rec_now["class_name"] if rec_now else "N/A"),
                    "subject_id": iv.subject_id,
                    "subject": iv.subject,
                    "faculty_name": iv.faculty_name,
                    "reason_for_intervention": iv.reason_for_intervention or (rec_now["main_reason"] if rec_now else ""),
                    "suggested_support": iv.suggested_support or (rec_now["recovery_plan"] if rec_now else ""),
                    "action_plan": iv.action_plan,
                    "action_taken": iv.action_taken or "",
                    "support_goal": getattr(iv, "support_goal", "") or "",
                    "scenario_id": getattr(iv, "scenario_id", None),
                    "prediction_id": getattr(iv, "prediction_id", None),
                    "follow_up_date": iv.follow_up_date or "",
                    "follow_up_outcome": iv.follow_up_outcome or "",
                    "status": norm_stat,
                    "raw_status": iv.status,
                    "baseline_overall": round(float(iv.baseline_overall), 1),
                    "latest_overall": round(cur_ovr, 1),
                    "overall_delta": round(cur_ovr - float(iv.baseline_overall), 1),
                    "baseline_attendance": round(base_att, 1),
                    "latest_attendance": round(cur_att, 1),
                    "attendance_delta": round(cur_att - base_att, 1) if base_att > 0 else 0.0,
                    "created_at": iv.created_at,
                    "updated_at": iv.updated_at,
                }
            )

        filtered_iv_rows = [
            r for r in iv_rows
            if status_filter == "All" or r["status"] == status_filter
        ]

        review_rows = []
        for rec in roster_list:
            needs = (
                rec["category"] == "At Risk"
                or float(rec["attendance"]) < thresholds["risk_att"]
                or float(rec["overall_score"]) < thresholds["risk_score"]
            )
            if needs:
                row_copy = dict(rec)
                row_copy["has_active_plan"] = (rec["student_id"], rec["subject_name"]) in active_plan_keys
                review_rows.append(row_copy)

        review_rows.sort(key=lambda r: (r["has_active_plan"], float(r["overall_score"])))

        return {
            "assignments_df": pd.DataFrame(all_assigns),
            "roster_df": pd.DataFrame(roster_list),
            "review_queue_df": pd.DataFrame(review_rows),
            "interventions_df": pd.DataFrame(filtered_iv_rows),
            "summary": {
                "total_plans": len(iv_rows),
                "open_count": sum(1 for r in iv_rows if r["status"] == "Open"),
                "in_progress_count": sum(1 for r in iv_rows if r["status"] == "In Progress"),
                "completed_count": sum(1 for r in iv_rows if r["status"] == "Completed"),
                "review_needed_count": len(review_rows),
                "improved_count": sum(1 for r in iv_rows if r["overall_delta"] > 0),
            },
        }


def insert_prediction(
    auth_ctx: AuthContext,
    student_id: str,
    attendance: float,
    internal_1: float,
    internal_2: float,
    assignment: float,
    practical: float,
    exam_marks: float,
    overall_score: float,
    predicted_final_marks: float,
    category: str,
    ml_category: str,
    confidence: float,
    main_reason: str,
    record_id: int | None = None,
    model_id: int | None = None,
    probabilities: dict | None = None,
    db_url: str | None = None,
) -> int:
    anon_sid = anonymize_student_code(student_id)
    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty"])
        cid = int(actor.college_id)
        if record_id is not None:
            rec = session.get(AcademicRecord, int(record_id))
            if not rec:
                raise ValueError("Academic record not found.")
            enforce_college_scope(actor, rec.college_id)
            if normalize_role(actor.role) == "faculty":
                up = session.get(Upload, int(rec.upload_id))
                if not up:
                    raise PermissionError("Access denied: invalid upload reference.")
                enforce_faculty_assignment(session, actor, int(up.class_id), int(rec.subject_id))

        pred = Prediction(
            college_id=cid,
            record_id=record_id,
            model_id=model_id,
            student_code=anon_sid,
            attendance=float(attendance),
            internal_1=float(internal_1),
            internal_2=float(internal_2),
            assignment=float(assignment),
            practical=float(practical),
            exam_marks=float(exam_marks),
            overall_score=float(overall_score),
            predicted_final_marks=float(predicted_final_marks),
            predicted_category=category,
            ml_category=ml_category,
            confidence=float(confidence),
            prediction_probabilities=json.dumps(probabilities or {}),
            main_reason=main_reason,
            created_by=actor.username,
            created_by_user_id=actor.user_id,
            created_at=now,
        )
        session.add(pred)
        session.flush()
        log_audit(session, actor.user_id, cid, "SAVE_PREDICTION", f"student={anon_sid}, category={category}")
        return pred.prediction_id


def get_latest_prediction_for_record(
    auth_ctx: AuthContext,
    record_id: int,
    db_url: str | None = None,
) -> dict | None:
    """Return the latest saved prediction and model version for an authorized academic record."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        rec = session.get(AcademicRecord, int(record_id))
        if not rec:
            return None
        enforce_college_scope(actor, rec.college_id)
        if normalize_role(actor.role) == "faculty":
            up = session.get(Upload, int(rec.upload_id))
            if not up:
                raise PermissionError("Access denied: invalid upload reference.")
            enforce_faculty_assignment(session, actor, int(up.class_id), int(rec.subject_id))

        row = session.execute(
            select(
                Prediction.prediction_id,
                Prediction.predicted_category,
                Prediction.ml_category,
                Prediction.predicted_final_marks,
                Prediction.confidence,
                Prediction.prediction_probabilities,
                Prediction.main_reason,
                Prediction.created_at,
                MLModelRegistry.model_name,
                MLModelRegistry.model_version,
            )
            .outerjoin(MLModelRegistry, MLModelRegistry.model_id == Prediction.model_id)
            .where(Prediction.college_id == int(actor.college_id), Prediction.record_id == int(record_id))
            .order_by(Prediction.prediction_id.desc())
            .limit(1)
        ).mappings().first()
        return dict(row) if row else None


def get_predictions_df(
    auth_ctx: AuthContext,
    limit: int | None = None,
    category: str = "All",
    only_own: bool = False,
    db_url: str | None = None,
) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["college_admin", "faculty"])
        stmt = select(Prediction).where(Prediction.college_id == int(actor.college_id))
        if normalize_role(actor.role) == "faculty" or only_own:
            stmt = stmt.where(
                (Prediction.created_by_user_id == int(actor.user_id))
                | (Prediction.created_by == actor.username)
            )
        if category and category != "All":
            stmt = stmt.where(Prediction.predicted_category == category)
        stmt = stmt.order_by(Prediction.prediction_id.desc())
        if limit:
            stmt = stmt.limit(int(limit))
        rows = session.execute(stmt).scalars().all()
        return pd.DataFrame([
            {
                "id": p.prediction_id,
                "college_id": p.college_id,
                "student_id": p.student_code,
                "attendance": p.attendance,
                "internal_1": p.internal_1,
                "internal_2": p.internal_2,
                "assignment": p.assignment,
                "practical": p.practical,
                "exam_marks": p.exam_marks,
                "overall_score": p.overall_score,
                "predicted_final_marks": p.predicted_final_marks,
                "category": p.predicted_category,
                "ml_category": p.ml_category,
                "confidence": p.confidence,
                "main_reason": p.main_reason,
                "created_by": p.created_by,
                "created_at": p.created_at,
            }
            for p in rows
        ])


def clear_predictions(auth_ctx: AuthContext, db_url: str | None = None):
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        log_audit(
            session,
            actor.user_id,
            actor.college_id,
            "CLEAR_PREDICTIONS_BLOCKED",
            f"role={normalize_role(actor.role)}",
        )
        raise PermissionError("Clearing prediction history is disabled to preserve institutional audit records.")


def get_audit_logs_df(auth_ctx: AuthContext, limit: int = 200, db_url: str | None = None) -> pd.DataFrame:
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        role = normalize_role(actor.role)
        stmt = (
            select(
                AuditLog.log_id,
                AuditLog.user_id,
                User.username.label("actor_username"),
                AuditLog.college_id,
                College.college_name.label("college_name"),
                AuditLog.action,
                AuditLog.details,
                AuditLog.timestamp,
            )
            .outerjoin(User, User.user_id == AuditLog.user_id)
            .outerjoin(College, College.college_id == AuditLog.college_id)
        )
        if role == "super_admin":
            pass
        elif role == "college_admin":
            stmt = stmt.where(AuditLog.college_id == int(actor.college_id))
        else:
            stmt = stmt.where(AuditLog.college_id == int(actor.college_id or -1), AuditLog.user_id == int(actor.user_id))
        stmt = stmt.order_by(AuditLog.log_id.desc()).limit(int(limit))
        rows = session.execute(stmt).mappings().all()
        return pd.DataFrame([
            {
                "log_id": r["log_id"],
                "user_id": r["user_id"],
                "actor_username": r["actor_username"] or "system",
                "college_id": r["college_id"],
                "college_name": r["college_name"] or "Platform",
                "action": r["action"],
                "details": r["details"] or "",
                "timestamp": r["timestamp"],
            }
            for r in rows
        ])
