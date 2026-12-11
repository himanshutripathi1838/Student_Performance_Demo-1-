"""
Phase G5 Authoritative Model Registry, Lifecycle State Machine, Production Eligibility Gate,
Artifact Integrity Verification, Atomic Activation, Rollback, and Active Model Resolution Service.

Security & Scientific Guarantees:
- Strictly enforces Faculty assignment & academic scope (college + department + subject + session).
- Never activates synthetic demonstration models, unreliable models, revoked datasets, or
  unconfirmed-provenance datasets — regardless of accuracy.
- Uses database-backed atomic transactions (`uq_active_ml_model_scope`) + SHA-256 artifact verification
  to prevent dual-active states, partial swaps, path traversal, or tampered artifact loading.
- Strictly blocks Principal and HOD from performing write/lifecycle mutations (read-only governance).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Callable, Optional

import joblib
import pandas as pd
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError, OperationalError

from config import MODELS_DIR
from backend import ml_pipeline, ml_preprocessing, ml_validation
from backend.db import get_session
from backend.models import (
    AcademicSession,
    ClassGroup,
    CollegeSetting,
    Course,
    Department,
    FacultyAssignment,
    MLModelRegistry,
    MLTrainingDataset,
    ModelActivationHistory,
    Subject,
    TrainingHistory,
    User,
    utcnow_str,
)
from backend.security import (
    AuthContext,
    enforce_college_scope,
    log_audit,
    normalize_role,
    require_roles,
    verify_auth_context,
)


LIFECYCLE_STATUSES: tuple[str, ...] = (
    "Candidate",
    "Eligible",
    "Active",
    "Inactive",
    "Archived",
    "Blocked",
)

# Valid canonical transitions keyed by action -> set of permitted source normalized states
VALID_TRANSITIONS: dict[str, set[str]] = {
    "activate": {"Eligible", "Candidate", "Inactive"},
    "rollback": {"Eligible", "Inactive"},
    "deactivate": {"Active"},
    "archive": {"Candidate", "Eligible", "Inactive", "Blocked"},
    "restore": {"Archived"},
}


def build_scope_key(
    college_id: int,
    department_id: Optional[int],
    subject_id: Optional[int],
    session_id: Optional[int],
) -> str:
    """Construct canonical immutable scope key isolating models by college/department/subject/session."""
    return (
        f"college:{int(college_id)}"
        f"|dept:{int(department_id or 0)}"
        f"|subj:{int(subject_id or 0)}"
        f"|sess:{int(session_id or 0)}"
    )


def _trusted_roots(allowed_models_dir: Optional[str] = None, session: Any = None) -> list[str]:
    roots = [os.path.realpath(MODELS_DIR)]
    if allowed_models_dir:
        roots.append(os.path.realpath(allowed_models_dir))
    if session is not None:
        try:
            db_file = getattr(session.bind.url, "database", None)
            if db_file and db_file != ":memory:":
                real_db_dir = os.path.dirname(os.path.realpath(db_file))
                real_tmp = os.path.realpath(tempfile.gettempdir())
                if os.path.commonpath([real_db_dir, real_tmp]) == real_tmp:
                    roots.append(os.path.join(real_db_dir, "models"))
                    roots.append(real_db_dir)
        except Exception:
            pass
    return roots


def _is_path_within_roots(file_path: str, roots: list[str]) -> bool:
    if not file_path:
        return False
    norm_parts = os.path.normpath(file_path).split(os.sep)
    if ".." in norm_parts:
        return False
    try:
        resolved = os.path.realpath(file_path)
    except Exception:
        return False
    for r in roots:
        try:
            if os.path.commonpath([resolved, r]) == r:
                return True
        except ValueError:
            continue
    return False


def verify_artifact_integrity(
    reg: MLModelRegistry,
    allowed_models_dir: Optional[str] = None,
    load_bundle: bool = True,
    session: Any = None,
) -> dict[str, Any]:
    """
    Validate model artifact containment, presence, byte size, SHA-256 checksum,
    and trusted internal bundle structure. Never executes arbitrary non-contained paths.
    """
    raw_path = str(getattr(reg, "model_file_reference", "") or "").strip()
    if not raw_path:
        return {"valid": False, "reason": "Artifact path missing in registry metadata.", "sha256_match": False}

    roots = _trusted_roots(allowed_models_dir, session=session)
    if not _is_path_within_roots(raw_path, roots):
        return {
            "valid": False,
            "reason": "Blocked potential path traversal: artifact path lies outside trusted model storage.",
            "sha256_match": False,
        }

    resolved_path = os.path.realpath(raw_path)
    if not os.path.isfile(resolved_path):
        return {"valid": False, "reason": f"Model artifact file missing on disk: {os.path.basename(raw_path)}.", "sha256_match": False}

    actual_size = int(os.path.getsize(resolved_path))
    expected_size = getattr(reg, "artifact_size_bytes", None)
    if expected_size is not None and int(expected_size) > 0 and actual_size != int(expected_size):
        return {
            "valid": False,
            "reason": f"Artifact size mismatch (expected {expected_size} bytes, found {actual_size} bytes).",
            "sha256_match": False,
            "actual_size": actual_size,
        }

    with open(resolved_path, "rb") as fh:
        actual_sha = hashlib.sha256(fh.read()).hexdigest()

    expected_sha = str(getattr(reg, "artifact_sha256", "") or "").strip()
    if expected_sha and actual_sha != expected_sha:
        return {
            "valid": False,
            "reason": "Artifact SHA-256 checksum verification failed (corrupted or tampered file).",
            "sha256_match": False,
            "actual_sha256": actual_sha,
            "actual_size": actual_size,
        }

    bundle: Optional[dict[str, Any]] = None
    if load_bundle:
        try:
            loaded = joblib.load(resolved_path)
            if not isinstance(loaded, dict) or "selected_classifier" not in loaded or "feature_cols" not in loaded:
                return {
                    "valid": False,
                    "reason": "Artifact structure invalid or incompatible with EduPredict G3/G5 schema.",
                    "sha256_match": True,
                    "actual_sha256": actual_sha,
                    "actual_size": actual_size,
                }
            bundle = loaded
        except Exception as exc:
            return {
                "valid": False,
                "reason": f"Failed to deserialize model artifact cleanly: {exc}",
                "sha256_match": bool(not expected_sha or actual_sha == expected_sha),
                "actual_sha256": actual_sha,
                "actual_size": actual_size,
            }

    return {
        "valid": True,
        "reason": "Artifact verified cleanly.",
        "sha256_match": True,
        "sha256_recorded": bool(expected_sha),
        "actual_sha256": actual_sha,
        "actual_size": actual_size,
        "bundle": bundle,
    }


def _verify_faculty_scope_permission(session, actor: User, reg: MLModelRegistry) -> None:
    """Enforce Faculty ownership and active department/subject assignment within SISTec-R."""
    role = normalize_role(actor.role)
    if role != "faculty":
        raise PermissionError(f"Role '{actor.role}' is restricted to read-only ML governance.")

    enforce_college_scope(actor, reg.college_id)

    assigns = session.execute(
        select(FacultyAssignment).where(
            FacultyAssignment.college_id == int(actor.college_id),
            FacultyAssignment.faculty_id == int(actor.user_id),
        )
    ).scalars().all()
    assigned_depts: set[int] = set()
    assigned_subjs: set[int] = set()
    for fa in assigns:
        cg = session.get(ClassGroup, int(fa.class_id))
        if cg:
            crs = session.get(Course, int(cg.course_id))
            if crs:
                assigned_depts.add(int(crs.department_id))
        if fa.subject_id is not None:
            assigned_subjs.add(int(fa.subject_id))

    if not assigns:
        raise PermissionError("Access denied: you do not hold any active class or subject assignment.")

    if reg.department_id is not None:
        if int(reg.department_id) not in assigned_depts:
            raise PermissionError("Access denied: your active assignments do not cover this model's department.")

    if reg.subject_id is not None:
        if int(reg.subject_id) not in assigned_subjs:
            raise PermissionError("Access denied: you do not hold an active assignment for this model's subject.")
    elif reg.trained_by_user_id is not None and int(reg.trained_by_user_id) != int(actor.user_id):
        raise PermissionError("Access denied: unscoped model belongs to another faculty member.")


def _compute_eligibility_in_session(
    session,
    reg: MLModelRegistry,
    *,
    allowed_models_dir: Optional[str] = None,
    verify_load: bool = True,
) -> dict[str, Any]:
    """Perform all 15 backend production eligibility checks on a model registry row."""
    blocking_reasons: list[str] = []
    warnings: list[str] = []

    raw_status = str(getattr(reg, "status", "") or "").lower()
    src_type = str(getattr(reg, "dataset_source_type", "") or "").lower()
    is_arch = bool(getattr(reg, "is_archived", False))
    is_act = bool(reg.is_active)

    if is_arch or raw_status == "archived":
        blocking_reasons.append("Model is archived; restore to Inactive/Eligible before activation.")
    if src_type == "synthetic_demo" or raw_status == "synthetic_demo":
        blocking_reasons.append("Blocked: Synthetic demonstration models can never enter production.")
    if raw_status in ("blocked", "unreliable") or not bool(getattr(reg, "acceptance_passed", False)):
        note = str(getattr(reg, "acceptance_notes", "") or "Acceptance gates not satisfied.")
        blocking_reasons.append(f"Model acceptance criteria failed: {note}")

    ds = session.get(MLTrainingDataset, int(reg.training_dataset_id)) if reg.training_dataset_id else None
    if ds is None:
        blocking_reasons.append("Linked historical training dataset record is missing.")
    else:
        if str(ds.source_type or "").lower() == "synthetic_demo":
            blocking_reasons.append("Blocked: Linked dataset has source_type='synthetic_demo'.")
        if not bool(ds.is_active):
            blocking_reasons.append("Blocked: Linked historical dataset was archived or revoked.")
        if not bool(getattr(ds, "provenance_confirmed", False)):
            blocking_reasons.append(
                "Blocked: Authorized Faculty provenance confirmation is required on the dataset before production eligibility."
            )
        if str(ds.validation_status or "").lower() == "failed":
            blocking_reasons.append("Blocked: Linked dataset validation status is 'failed'.")
        if int(ds.valid_row_count or 0) < 45:
            blocking_reasons.append(
                f"Blocked: Dataset has {int(ds.valid_row_count or 0)} valid rows (< 45 required for production eligibility)."
            )

    # Feature schema compatibility (pre-exam inputs only, no final exam leakage)
    try:
        feat_cols = json.loads(reg.feature_schema or "[]")
    except Exception:
        feat_cols = []
    leakage_keys = {"final_marks", "exam_marks", "performance_label", "predicted_category"}
    if not feat_cols or any(str(c).lower() in leakage_keys for c in feat_cols):
        blocking_reasons.append("Feature schema invalid or contains forbidden target/post-exam leakage column.")
    else:
        core_set = set(ml_preprocessing.CORE_NUMERIC_FEATURES)
        if not set(ml_preprocessing.CORE_NUMERIC_FEATURES[:4]).issubset(set(feat_cols)):
            blocking_reasons.append("Feature schema missing mandatory core pre-exam academic indicators.")

    # Target policy compatibility (queried strictly within the same DB session)
    th_rows = (
        session.execute(select(CollegeSetting).where(CollegeSetting.college_id == int(reg.college_id))).scalars().all()
        if reg.college_id
        else []
    )
    th_map = {r.key: float(r.value) for r in th_rows}
    cur_thresholds = {
        "risk_att": th_map.get("risk_att_threshold", 60.0),
        "risk_score": th_map.get("risk_score_threshold", 50.0),
        "good_att": th_map.get("good_att_threshold", 75.0),
        "good_score": th_map.get("good_score_threshold", 75.0),
    }
    expected_policy = ml_pipeline.get_labelling_policy_statement(cur_thresholds)
    expected_pol_ver = hashlib.sha256(expected_policy.encode("utf-8")).hexdigest()[:16]
    stored_pol = str(getattr(reg, "target_definition", "") or "").strip()
    stored_pol_ver = str(getattr(reg, "target_policy_version", "") or "").strip()
    if not stored_pol:
        blocking_reasons.append("Target definition and policy metadata are missing.")
    elif stored_pol != expected_policy or (stored_pol_ver and stored_pol_ver != expected_pol_ver):
        blocking_reasons.append(
            "Target policy mismatch: institutional Good/Average/At-Risk thresholds changed since model training."
        )

    # Evaluation metrics & independent test check
    try:
        eval_meta = json.loads(reg.evaluation_metrics or "{}")
    except Exception:
        eval_meta = {}
    ind = eval_meta.get("independent_test") or {}
    val_m = eval_meta.get("validation") or {}
    if not val_m or val_m.get("macro_f1") is None:
        blocking_reasons.append("Required validation evaluation metrics are unavailable.")
    if not ind or int(ind.get("test_samples") or 0) < 9 or ind.get("macro_f1") is None:
        blocking_reasons.append(
            f"Independent test evaluation missing or insufficient (n={int(ind.get('test_samples') or 0)} < 9 minimum)."
        )
    else:
        ind_pc = ind.get("per_class") or {}
        low_cls = [
            f"{lbl}={int((ind_pc.get(lbl) or {}).get('support') or 0)}"
            for lbl in ("Good", "Average", "At Risk")
            if int((ind_pc.get(lbl) or {}).get("support") or 0) < 2
        ]
        if low_cls:
            blocking_reasons.append(
                "Independent test per-class support insufficient (< 2 samples required for every target class "
                f"Good/Average/At Risk: {', '.join(low_cls)})."
            )

    row_count = int(getattr(ds, "row_count", 0) or 0) if ds is not None else 0
    ind_test_n = int(ind.get("test_samples") or 0) if ind else 0
    if not blocking_reasons and row_count >= 120 and ind_test_n >= 30:
        evidence_tier = "Sufficient Institutional Evidence"
    else:
        evidence_tier = "Limited Institutional Evidence (Pilot / Small Cohort)"
        if not blocking_reasons:
            warnings.append(
                f"Institutional evidence sufficiency notice: cohort rows={row_count} (recommended >=120) and "
                f"independent test n={ind_test_n} (recommended >=30). Technically eligible for pilot/monitored use only."
            )

    if not bool(eval_meta.get("probabilities_calibrated")):
        warnings.append("Calibrated probabilities unavailable for this model; prediction confidence will display as N/A.")

    # Artifact path containment, SHA-256 & load test
    art_chk = verify_artifact_integrity(reg, allowed_models_dir=allowed_models_dir, load_bundle=verify_load, session=session)
    if not art_chk["valid"]:
        blocking_reasons.append(art_chk["reason"])

    if is_arch or raw_status == "archived":
        norm_status = "Archived"
    elif is_act:
        norm_status = "Active"
    elif src_type == "synthetic_demo" or raw_status in ("synthetic_demo", "unreliable", "blocked") or not bool(getattr(reg, "acceptance_passed", False)):
        norm_status = "Blocked"
    elif blocking_reasons:
        # Specifically distinguish Candidate (awaiting provenance only) vs Blocked/Inactive
        only_prov = all("provenance confirmation" in r.lower() for r in blocking_reasons)
        norm_status = "Candidate" if only_prov and raw_status != "inactive" else "Blocked"
    elif raw_status == "inactive":
        norm_status = "Inactive"
    else:
        norm_status = "Eligible"

    return {
        "eligible": len(blocking_reasons) == 0,
        "evidence_tier": evidence_tier,
        "normalized_status": norm_status,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "artifact_integrity": art_chk,
        "eval_meta": eval_meta,
        "dataset": ds,
        "scope_key": getattr(reg, "scope_key", "") or build_scope_key(
            int(reg.college_id or 0), reg.department_id, reg.subject_id, reg.session_id
        ),
    }


def _record_activation_history(
    session,
    *,
    college_id: int,
    model_id: int,
    previous_model_id: Optional[int],
    new_model_id: Optional[int],
    action: str,
    actor: User,
    scope_key: str,
    reason: str,
    operation_result: str = "success",
    failure_reason: str = "",
) -> int:
    hist = ModelActivationHistory(
        college_id=int(college_id),
        model_id=int(model_id),
        previous_model_id=previous_model_id,
        new_model_id=new_model_id,
        action=action,
        actor_user_id=int(actor.user_id),
        actor_role=normalize_role(actor.role),
        scope_key=scope_key,
        operation_result=operation_result,
        failure_reason=str(failure_reason or ""),
        reason=str(reason or "").strip(),
        created_at=utcnow_str(),
    )
    session.add(hist)
    session.flush()
    return int(hist.activation_id)


def _assert_valid_transition(norm_status: str, action: str) -> None:
    allowed = VALID_TRANSITIONS.get(action, set())
    if norm_status not in allowed:
        raise ValueError(
            f"Invalid lifecycle transition: cannot '{action}' a model in '{norm_status}' state "
            f"(allowed from: {', '.join(sorted(allowed))})."
        )


def check_model_eligibility(
    auth_ctx: AuthContext,
    model_id: int,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Public authorized check returning exact eligibility & blocking reasons."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            raise ValueError("Model record not found.")
        enforce_college_scope(actor, reg.college_id)
        role = normalize_role(actor.role)
        if role == "hod" and reg.department_id is not None and int(reg.department_id) != int(actor.department_id):
            raise PermissionError("Access denied: model belongs to another department.")
        chk = _compute_eligibility_in_session(session, reg, allowed_models_dir=allowed_models_dir, verify_load=True)
        return {
            "model_id": int(reg.model_id),
            "model_name": reg.model_name,
            "model_version": reg.model_version,
            "scope_key": chk["scope_key"],
            "eligible": chk["eligible"],
            "evidence_tier": chk["evidence_tier"],
            "normalized_status": chk["normalized_status"],
            "blocking_reasons": chk["blocking_reasons"],
            "warnings": chk["warnings"],
            "sha256_match": chk["artifact_integrity"].get("sha256_match", False),
            "actual_sha256": chk["artifact_integrity"].get("actual_sha256", ""),
            "actual_size": chk["artifact_integrity"].get("actual_size", 0),
        }


def activate_model(
    auth_ctx: AuthContext,
    model_id: int,
    reason: str,
    confirm: bool = True,
    target_session_id: Optional[int] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
    _pre_commit_hook: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """
    Atomically activate an eligible ML model for an exact authorized deployment scope (`deployment_scope_key`)
    without ever mutating the model's historical training `session_id` / `scope_key`.
    """
    clean_reason = str(reason or "").strip()
    if not confirm:
        raise ValueError("Explicit confirmation is required before activating a production model.")
    if not clean_reason:
        raise ValueError("A clear activation reason is required for the audit trail.")

    # Step A: Verify authorization & read rejection diagnostics safely without rolling back audit persistence
    reject_cls: Optional[type[Exception]] = None
    reject_msg: Optional[str] = None
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            raise ValueError("Target model record not found.")
        try:
            _verify_faculty_scope_permission(session, actor, reg)
        except PermissionError as exc:
            _record_activation_history(
                session,
                college_id=int(reg.college_id or actor.college_id),
                model_id=int(reg.model_id),
                previous_model_id=None,
                new_model_id=int(reg.model_id),
                action="rejected_activation",
                actor=actor,
                scope_key=getattr(reg, "scope_key", ""),
                reason=clean_reason,
                operation_result="rejected",
                failure_reason=str(exc),
            )
            reject_cls, reject_msg = PermissionError, str(exc)

        if reject_cls is None:
            chk = _compute_eligibility_in_session(session, reg, allowed_models_dir=allowed_models_dir, verify_load=True)
            norm_st = chk["normalized_status"]
            if not chk["eligible"] or norm_st not in VALID_TRANSITIONS["activate"]:
                fail_msg = "; ".join(chk["blocking_reasons"]) or f"Model status '{norm_st}' cannot be activated."
                _record_activation_history(
                    session,
                    college_id=int(reg.college_id),
                    model_id=int(reg.model_id),
                    previous_model_id=None,
                    new_model_id=int(reg.model_id),
                    action="rejected_activation",
                    actor=actor,
                    scope_key=chk["scope_key"],
                    reason=clean_reason,
                    operation_result="rejected",
                    failure_reason=fail_msg,
                )
                reject_cls, reject_msg = ValueError, fail_msg
    if reject_cls is not None and reject_msg is not None:
        raise reject_cls(reject_msg)

    # Step B: Atomic transaction swap
    now = utcnow_str()
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            reg = session.get(MLModelRegistry, int(model_id))
            if reg is None:
                raise ValueError("Target model record disappeared.")
            _verify_faculty_scope_permission(session, actor, reg)
            chk = _compute_eligibility_in_session(session, reg, allowed_models_dir=allowed_models_dir, verify_load=True)
            if not chk["eligible"]:
                raise ValueError("; ".join(chk["blocking_reasons"]))
            _assert_valid_transition(chk["normalized_status"], "activate")

            # Preserve immutable historical training scope_key, while permitting authorized target deployment session
            train_skey = chk["scope_key"]
            reg.scope_key = train_skey
            eff_deploy_sess = int(target_session_id) if target_session_id is not None else (
                int(reg.session_id) if reg.session_id is not None else 0
            )
            if target_session_id is not None:
                ts_obj = session.get(AcademicSession, int(target_session_id))
                if ts_obj is None or int(ts_obj.college_id) != int(reg.college_id):
                    raise ValueError("Selected deployment academic session does not belong to this institution.")
            deploy_skey = build_scope_key(int(reg.college_id or 0), reg.department_id, reg.subject_id, eff_deploy_sess)

            prev_actives = session.execute(
                select(MLModelRegistry).where(
                    MLModelRegistry.college_id == int(reg.college_id),
                    or_(
                        MLModelRegistry.deployment_scope_key == deploy_skey,
                        MLModelRegistry.scope_key == train_skey,
                    ),
                    MLModelRegistry.is_active == True,
                    MLModelRegistry.model_id != int(reg.model_id),
                )
            ).scalars().all()
            prev_id = int(prev_actives[0].model_id) if prev_actives else None

            for p_mod in prev_actives:
                p_mod.is_active = False
                p_mod.status = "inactive"
                p_mod.deactivated_at = now
            session.flush()

            if _pre_commit_hook is not None:
                _pre_commit_hook()

            reg.deployed_session_id = eff_deploy_sess if eff_deploy_sess > 0 else reg.session_id
            reg.deployment_scope_key = deploy_skey
            reg.is_active = True
            reg.status = "active"
            reg.activated_at = now
            reg.activated_by_user_id = int(actor.user_id)
            session.flush()

            act_id = _record_activation_history(
                session,
                college_id=int(reg.college_id),
                model_id=int(reg.model_id),
                previous_model_id=prev_id,
                new_model_id=int(reg.model_id),
                action="activate",
                actor=actor,
                scope_key=deploy_skey,
                reason=clean_reason,
                operation_result="success",
            )
            log_audit(
                session,
                actor.user_id,
                int(reg.college_id),
                "ACTIVATE_ML_MODEL",
                f"model_id={reg.model_id}, prev_model_id={prev_id}, train_scope={train_skey}, deploy_scope={deploy_skey}, reason={clean_reason}",
            )
            return {
                "activated": True,
                "activation_id": act_id,
                "model_id": int(reg.model_id),
                "previous_model_id": prev_id,
                "scope_key": train_skey,
                "deployment_scope_key": deploy_skey,
                "deployed_session_id": reg.deployed_session_id,
                "activated_at": now,
            }
    except (IntegrityError, OperationalError) as exc:
        raise ValueError(f"Concurrent activation conflict detected for this scope; retry safely ({exc.__class__.__name__}).")


def deploy_model_to_session(
    auth_ctx: AuthContext,
    model_id: int,
    target_session_id: int,
    reason: str,
    confirm: bool = True,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Explicitly deploy an eligible historical model to a target prediction academic session without altering training metadata."""
    return activate_model(
        auth_ctx,
        model_id,
        reason,
        confirm=confirm,
        target_session_id=int(target_session_id),
        allowed_models_dir=allowed_models_dir,
        db_url=db_url,
    )


def rollback_model(
    auth_ctx: AuthContext,
    target_model_id: int,
    reason: str,
    confirm: bool = True,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
    _pre_commit_hook: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    """
    Atomically restore a previously activated, still-eligible historical model
    within the exact same scope (`scope_key`). Preserves existing model on any failure.
    """
    clean_reason = str(reason or "").strip()
    if not confirm:
        raise ValueError("Explicit confirmation is required before rolling back an active model.")
    if not clean_reason:
        raise ValueError("A clear rollback reason is required for the audit trail.")

    reject_cls: Optional[type[Exception]] = None
    reject_msg: Optional[str] = None
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        target = session.get(MLModelRegistry, int(target_model_id))
        if target is None:
            raise ValueError("Rollback target model record not found.")
        try:
            _verify_faculty_scope_permission(session, actor, target)
        except PermissionError as exc:
            _record_activation_history(
                session,
                college_id=int(target.college_id or actor.college_id),
                model_id=int(target.model_id),
                previous_model_id=None,
                new_model_id=int(target.model_id),
                action="rejected_rollback",
                actor=actor,
                scope_key=getattr(target, "scope_key", ""),
                reason=clean_reason,
                operation_result="rejected",
                failure_reason=str(exc),
            )
            reject_cls, reject_msg = PermissionError, str(exc)

        if reject_cls is None:
            skey = getattr(target, "scope_key", "") or build_scope_key(
                int(target.college_id or 0), target.department_id, target.subject_id, target.session_id
            )
            dkey = getattr(target, "deployment_scope_key", "") or skey

            was_activated_before = session.execute(
                select(ModelActivationHistory.activation_id).where(
                    ModelActivationHistory.new_model_id == int(target.model_id),
                    ModelActivationHistory.scope_key.in_([skey, dkey]),
                    ModelActivationHistory.action.in_(["activate", "rollback"]),
                    ModelActivationHistory.operation_result == "success",
                )
            ).first() is not None
            if not was_activated_before:
                fail_msg = "Rollback denied: target model was never previously activated in this exact scope."
                _record_activation_history(
                    session,
                    college_id=int(target.college_id),
                    model_id=int(target.model_id),
                    previous_model_id=None,
                    new_model_id=int(target.model_id),
                    action="rejected_rollback",
                    actor=actor,
                    scope_key=skey,
                    reason=clean_reason,
                    operation_result="rejected",
                    failure_reason=fail_msg,
                )
                reject_cls, reject_msg = ValueError, fail_msg

        if reject_cls is None:
            chk = _compute_eligibility_in_session(session, target, allowed_models_dir=allowed_models_dir, verify_load=True)
            if bool(target.is_active):
                fail_msg = "Target model is already active for this scope."
                _record_activation_history(
                    session,
                    college_id=int(target.college_id),
                    model_id=int(target.model_id),
                    previous_model_id=int(target.model_id),
                    new_model_id=int(target.model_id),
                    action="rejected_rollback",
                    actor=actor,
                    scope_key=skey,
                    reason=clean_reason,
                    operation_result="rejected",
                    failure_reason=fail_msg,
                )
                reject_cls, reject_msg = ValueError, fail_msg
            elif not chk["eligible"] or chk["normalized_status"] not in VALID_TRANSITIONS["rollback"]:
                fail_msg = "; ".join(chk["blocking_reasons"]) or f"Cannot roll back to status '{chk['normalized_status']}'."
                _record_activation_history(
                    session,
                    college_id=int(target.college_id),
                    model_id=int(target.model_id),
                    previous_model_id=None,
                    new_model_id=int(target.model_id),
                    action="rejected_rollback",
                    actor=actor,
                    scope_key=skey,
                    reason=clean_reason,
                    operation_result="rejected",
                    failure_reason=fail_msg,
                )
                reject_cls, reject_msg = ValueError, fail_msg
    if reject_cls is not None and reject_msg is not None:
        raise reject_cls(reject_msg)

    now = utcnow_str()
    try:
        with get_session(db_url) as session:
            actor = verify_auth_context(session, auth_ctx)
            target = session.get(MLModelRegistry, int(target_model_id))
            _verify_faculty_scope_permission(session, actor, target)
            chk = _compute_eligibility_in_session(session, target, allowed_models_dir=allowed_models_dir, verify_load=True)
            if not chk["eligible"]:
                raise ValueError("; ".join(chk["blocking_reasons"]))
            skey = chk["scope_key"]
            target.scope_key = skey
            dkey = getattr(target, "deployment_scope_key", "") or skey
            if not getattr(target, "deployed_session_id", None):
                target.deployed_session_id = target.session_id
            target.deployment_scope_key = dkey

            prev_actives = session.execute(
                select(MLModelRegistry).where(
                    MLModelRegistry.college_id == int(target.college_id),
                    or_(
                        MLModelRegistry.deployment_scope_key == dkey,
                        MLModelRegistry.scope_key == skey,
                    ),
                    MLModelRegistry.is_active == True,
                    MLModelRegistry.model_id != int(target.model_id),
                )
            ).scalars().all()
            prev_id = int(prev_actives[0].model_id) if prev_actives else None

            for p_mod in prev_actives:
                p_mod.is_active = False
                p_mod.status = "inactive"
                p_mod.deactivated_at = now
            session.flush()

            if _pre_commit_hook is not None:
                _pre_commit_hook()

            target.is_active = True
            target.status = "active"
            target.activated_at = now
            target.activated_by_user_id = int(actor.user_id)
            session.flush()

            act_id = _record_activation_history(
                session,
                college_id=int(target.college_id),
                model_id=int(target.model_id),
                previous_model_id=prev_id,
                new_model_id=int(target.model_id),
                action="rollback",
                actor=actor,
                scope_key=dkey,
                reason=clean_reason,
                operation_result="success",
            )
            log_audit(
                session,
                actor.user_id,
                int(target.college_id),
                "ROLLBACK_ML_MODEL",
                f"to_model_id={target.model_id}, from_model_id={prev_id}, scope={dkey}, reason={clean_reason}",
            )
            return {
                "rolled_back": True,
                "activation_id": act_id,
                "model_id": int(target.model_id),
                "previous_model_id": prev_id,
                "scope_key": dkey,
                "activated_at": now,
            }
    except (IntegrityError, OperationalError) as exc:
        raise ValueError(f"Concurrent rollback conflict detected for this scope; retry safely ({exc.__class__.__name__}).")


def deactivate_model(
    auth_ctx: AuthContext,
    model_id: int,
    reason: str,
    confirm: bool = True,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    clean_reason = str(reason or "").strip()
    if not confirm:
        raise ValueError("Confirmation is required to deactivate an active model.")
    if not clean_reason:
        raise ValueError("A reason is required to deactivate an active model.")

    now = utcnow_str()
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            raise ValueError("Model record not found.")
        _verify_faculty_scope_permission(session, actor, reg)
        if not bool(reg.is_active):
            raise ValueError("Model is not currently active.")

        skey = getattr(reg, "scope_key", "") or build_scope_key(
            int(reg.college_id or 0), reg.department_id, reg.subject_id, reg.session_id
        )
        reg.is_active = False
        reg.status = "inactive"
        reg.deactivated_at = now
        session.flush()

        act_id = _record_activation_history(
            session,
            college_id=int(reg.college_id),
            model_id=int(reg.model_id),
            previous_model_id=int(reg.model_id),
            new_model_id=None,
            action="deactivate",
            actor=actor,
            scope_key=skey,
            reason=clean_reason,
            operation_result="success",
        )
        log_audit(
            session,
            actor.user_id,
            int(reg.college_id),
            "DEACTIVATE_ML_MODEL",
            f"model_id={reg.model_id}, scope={skey}, reason={clean_reason}",
        )
        return {"deactivated": True, "activation_id": act_id, "model_id": int(reg.model_id), "scope_key": skey}


def archive_model(
    auth_ctx: AuthContext,
    model_id: int,
    reason: str,
    confirm: bool = True,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    clean_reason = str(reason or "").strip()
    if not confirm or not clean_reason:
        raise ValueError("Confirmation and a clear reason are required to archive a model.")

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            raise ValueError("Model record not found.")
        _verify_faculty_scope_permission(session, actor, reg)
        if bool(reg.is_active):
            raise ValueError("Cannot archive an active model directly. Deactivate the active model first.")
        if bool(getattr(reg, "is_archived", False)):
            raise ValueError("Model is already archived.")

        skey = getattr(reg, "scope_key", "") or build_scope_key(
            int(reg.college_id or 0), reg.department_id, reg.subject_id, reg.session_id
        )
        reg.is_archived = True
        if str(reg.status or "").lower() not in ("synthetic_demo", "unreliable"):
            reg.status = "archived"
        session.flush()

        act_id = _record_activation_history(
            session,
            college_id=int(reg.college_id),
            model_id=int(reg.model_id),
            previous_model_id=None,
            new_model_id=None,
            action="archive",
            actor=actor,
            scope_key=skey,
            reason=clean_reason,
            operation_result="success",
        )
        log_audit(session, actor.user_id, int(reg.college_id), "ARCHIVE_ML_MODEL", f"model_id={reg.model_id}, reason={clean_reason}")
        return {"archived": True, "activation_id": act_id, "model_id": int(reg.model_id)}


def restore_archived_model(
    auth_ctx: AuthContext,
    model_id: int,
    reason: str,
    confirm: bool = True,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Reversibly restore an archived model WITHOUT activating it."""
    clean_reason = str(reason or "").strip()
    if not confirm or not clean_reason:
        raise ValueError("Confirmation and a clear reason are required to restore an archived model.")

    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        reg = session.get(MLModelRegistry, int(model_id))
        if reg is None:
            raise ValueError("Model record not found.")
        _verify_faculty_scope_permission(session, actor, reg)
        if not bool(getattr(reg, "is_archived", False)):
            raise ValueError("Model is not currently archived.")

        skey = getattr(reg, "scope_key", "") or build_scope_key(
            int(reg.college_id or 0), reg.department_id, reg.subject_id, reg.session_id
        )
        reg.is_archived = False
        reg.is_active = False  # Strictly NEVER auto-activate on restore
        if str(reg.dataset_source_type or "").lower() == "synthetic_demo":
            reg.status = "synthetic_demo"
        elif not bool(getattr(reg, "acceptance_passed", False)):
            reg.status = "unreliable"
        else:
            reg.status = "inactive"
        session.flush()

        act_id = _record_activation_history(
            session,
            college_id=int(reg.college_id),
            model_id=int(reg.model_id),
            previous_model_id=None,
            new_model_id=None,
            action="restore",
            actor=actor,
            scope_key=skey,
            reason=clean_reason,
            operation_result="success",
        )
        log_audit(session, actor.user_id, int(reg.college_id), "RESTORE_ML_MODEL", f"model_id={reg.model_id}, reason={clean_reason}")
        return {
            "restored": True,
            "is_active": False,
            "status": reg.status,
            "activation_id": act_id,
            "model_id": int(reg.model_id),
        }


def resolve_active_model_for_scope(
    auth_ctx: AuthContext,
    department_id: Optional[int],
    subject_id: Optional[int],
    session_id: Optional[int] = None,
    allowed_models_dir: Optional[str] = None,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Centralized active model resolution service for Phase G6 prediction integration.
    Strictly verifies actor authorization, assignment scope, exact scope_key match,
    dataset provenance & non-revocation, schema/policy compatibility, and SHA-256 integrity.
    """
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        if session_id is None:
            cur_sess = session.execute(
                select(AcademicSession)
                .where(AcademicSession.college_id == cid)
                .order_by(AcademicSession.is_current.desc(), AcademicSession.session_id.desc())
            ).scalars().first()
            eff_sess_id = int(cur_sess.session_id) if cur_sess else 0
        else:
            eff_sess_id = int(session_id)

        if role == "hod" and department_id is not None and int(department_id) != int(actor.department_id or -1):
            raise PermissionError("Access denied: HOD cannot resolve models for another department.")

        if role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid,
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            if not assigns:
                raise PermissionError("Access denied: Faculty does not hold any active subject/class assignments.")
            fac_depts: set[int] = set()
            fac_subjs: set[int] = set()
            for fa in assigns:
                if fa.subject_id is not None:
                    fac_subjs.add(int(fa.subject_id))
                cg = session.get(ClassGroup, int(fa.class_id))
                if cg:
                    crs = session.get(Course, int(cg.course_id))
                    if crs:
                        fac_depts.add(int(crs.department_id))
            if department_id is not None and int(department_id) not in fac_depts:
                raise PermissionError("Access denied: Faculty is not assigned to this department.")
            if subject_id is not None and int(subject_id) not in fac_subjs:
                raise PermissionError("Access denied: Faculty is not assigned to this subject.")

        exact_key = build_scope_key(cid, department_id, subject_id, eff_sess_id)
        reg = session.execute(
            select(MLModelRegistry).where(
                MLModelRegistry.college_id == cid,
                or_(
                    MLModelRegistry.deployment_scope_key == exact_key,
                    (
                        (MLModelRegistry.deployment_scope_key == "")
                        & (MLModelRegistry.scope_key == exact_key)
                    ),
                ),
                MLModelRegistry.is_active == True,
                MLModelRegistry.is_archived == False,
            )
        ).scalars().first()

        if reg is None:
            return {
                "available": False,
                "bundle": None,
                "model_record": None,
                "scope_key": exact_key,
                "reason": f"No active ML model is registered for exact scope '{exact_key}'.",
                "warnings": [],
            }

        chk = _compute_eligibility_in_session(session, reg, allowed_models_dir=allowed_models_dir, verify_load=True)
        if not chk["eligible"]:
            return {
                "available": False,
                "bundle": None,
                "model_record": {"model_id": int(reg.model_id), "model_version": reg.model_version},
                "scope_key": exact_key,
                "reason": "Active model failed runtime safety verification: " + "; ".join(chk["blocking_reasons"]),
                "warnings": chk["warnings"],
            }

        ds_obj = chk["dataset"]
        eval_meta = chk["eval_meta"]
        try:
            eda_sum = json.loads(getattr(ds_obj, "eda_summary_json", "{}") or "{}") if ds_obj else {}
        except Exception:
            eda_sum = {}
        try:
            f_schema = json.loads(reg.feature_schema or "[]")
        except Exception:
            f_schema = []

        bundle = chk["artifact_integrity"]["bundle"]
        return {
            "available": True,
            "bundle": bundle,
            "model_record": {
                "model_id": int(reg.model_id),
                "model_name": reg.model_name,
                "model_version": reg.model_version,
                "scope_key": exact_key,
                "training_scope_key": chk["scope_key"],
                "deployment_scope_key": getattr(reg, "deployment_scope_key", "") or exact_key,
                "training_session_id": reg.session_id,
                "deployed_session_id": getattr(reg, "deployed_session_id", None) or eff_sess_id,
                "dataset_id": reg.training_dataset_id,
                "dataset_reference": reg.training_dataset_reference,
                "dataset_version": getattr(reg, "training_dataset_version", None) or (ds_obj.dataset_version if ds_obj else 1),
                "dataset_source_type": getattr(reg, "dataset_source_type", "historical_upload"),
                "feature_schema": f_schema,
                "feature_schema_version": getattr(reg, "feature_schema_version", "g3_8feat_v1"),
                "target_definition": getattr(reg, "target_definition", ""),
                "target_policy_version": getattr(reg, "target_policy_version", ""),
                "probabilities_calibrated": bool(eval_meta.get("probabilities_calibrated")),
                "eval_meta": eval_meta,
                "dataset_eda_summary": eda_sum,
                "artifact_sha256": chk["artifact_integrity"]["actual_sha256"],
                "activated_at": reg.activated_at,
            },
            "scope_key": exact_key,
            "reason": f"Resolved active {reg.model_name} ({reg.model_version}) for scope '{exact_key}'.",
            "warnings": chk["warnings"],
        }


def get_registry_inventory(
    auth_ctx: AuthContext,
    allowed_models_dir: Optional[str] = None,
    verify_artifacts: bool = False,
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch complete scoped inventory, KPI counts, active model cards, and blocking diagnostics."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = select(MLModelRegistry).where(MLModelRegistry.college_id == cid).order_by(MLModelRegistry.model_id.desc())
        if role == "hod":
            stmt = stmt.where(MLModelRegistry.department_id == int(actor.department_id or -1))
            models = session.execute(stmt).scalars().all()
        elif role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid,
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            subj_ids = {int(fa.subject_id) for fa in assigns if fa.subject_id is not None}
            dept_ids: set[int] = set()
            for fa in assigns:
                cg = session.get(ClassGroup, int(fa.class_id))
                if cg:
                    crs = session.get(Course, int(cg.course_id))
                    if crs:
                        dept_ids.add(int(crs.department_id))
            rows_all = session.execute(stmt).scalars().all()
            models = [
                r for r in rows_all
                if assigns and (
                    (r.subject_id is not None and int(r.subject_id) in subj_ids)
                    or (
                        r.subject_id is None
                        and r.trained_by_user_id == int(actor.user_id)
                        and (r.department_id is None or int(r.department_id) in dept_ids)
                    )
                )
            ]
        else:
            models = session.execute(stmt).scalars().all()

        # Preload lookup dictionaries cleanly
        depts = {d.department_id: d.department_name for d in session.execute(select(Department).where(Department.college_id == cid)).scalars().all()}
        subjs = {s.subject_id: f"{s.subject_name} ({s.subject_code})" for s in session.execute(select(Subject).where(Subject.college_id == cid)).scalars().all()}
        sess_map = {s.session_id: s.session_name for s in session.execute(select(AcademicSession).where(AcademicSession.college_id == cid)).scalars().all()}
        users = {u.user_id: u.name for u in session.execute(select(User).where(User.college_id == cid)).scalars().all()}
        runs_by_mid = {
            t.model_id: t.training_id
            for t in session.execute(select(TrainingHistory.model_id, TrainingHistory.training_id)).all()
        }

        items: list[dict[str, Any]] = []
        counts = {"total": 0, "eligible": 0, "active": 0, "inactive": 0, "blocked": 0, "archived": 0, "candidate": 0}
        dept_summary: dict[str, dict[str, int]] = {}

        for reg in models:
            chk = _compute_eligibility_in_session(session, reg, allowed_models_dir=allowed_models_dir, verify_load=verify_artifacts)
            ns = chk["normalized_status"]
            counts["total"] += 1
            if ns == "Active":
                counts["active"] += 1
                counts["eligible"] += 1
            elif ns == "Eligible":
                counts["eligible"] += 1
            elif ns == "Inactive":
                counts["inactive"] += 1
                if chk["eligible"]:
                    counts["eligible"] += 1
            elif ns == "Archived":
                counts["archived"] += 1
            elif ns == "Candidate":
                counts["candidate"] += 1
            else:
                counts["blocked"] += 1

            d_lbl = depts.get(reg.department_id, "College / General")
            if d_lbl not in dept_summary:
                dept_summary[d_lbl] = {"Total": 0, "Active": 0, "Eligible": 0, "Blocked": 0, "Archived": 0}
            dept_summary[d_lbl]["Total"] += 1
            if ns == "Active":
                dept_summary[d_lbl]["Active"] += 1
            elif ns in ("Eligible", "Inactive") and chk["eligible"]:
                dept_summary[d_lbl]["Eligible"] += 1
            elif ns == "Archived":
                dept_summary[d_lbl]["Archived"] += 1
            else:
                dept_summary[d_lbl]["Blocked"] += 1

            eval_m = chk["eval_meta"]
            val_m = eval_m.get("validation") or {}
            ind_m = eval_m.get("independent_test") or {}
            ds = chk["dataset"]
            cal_ok = bool(eval_m.get("probabilities_calibrated"))
            try:
                f_schema = json.loads(reg.feature_schema or "[]")
            except Exception:
                f_schema = []

            was_activated = session.execute(
                select(ModelActivationHistory.activation_id).where(
                    ModelActivationHistory.new_model_id == int(reg.model_id),
                    ModelActivationHistory.action.in_(["activate", "rollback"]),
                    ModelActivationHistory.operation_result == "success",
                )
            ).first() is not None

            items.append({
                "model_id": int(reg.model_id),
                "training_id": runs_by_mid.get(reg.model_id),
                "model_name": reg.model_name,
                "model_version": reg.model_version,
                "department_id": reg.department_id,
                "department": d_lbl,
                "subject_id": reg.subject_id,
                "subject": subjs.get(reg.subject_id, ds.subject_name if ds and ds.subject_name else "All"),
                "session_id": reg.session_id,
                "academic_session": sess_map.get(reg.session_id, ds.academic_session if ds and ds.academic_session else "N/A"),
                "deployed_session_id": getattr(reg, "deployed_session_id", None) or reg.session_id,
                "deployed_session": sess_map.get(getattr(reg, "deployed_session_id", None) or reg.session_id, "N/A"),
                "scope_key": chk["scope_key"],
                "deployment_scope_key": getattr(reg, "deployment_scope_key", "") or chk["scope_key"],
                "scope_type": getattr(reg, "scope_type", "subject"),
                "owner_name": users.get(reg.trained_by_user_id, "Faculty"),
                "dataset_id": reg.training_dataset_id,
                "dataset_name": ds.dataset_name if ds else reg.training_dataset_reference,
                "dataset_version": getattr(reg, "training_dataset_version", None) or (ds.dataset_version if ds else 1),
                "dataset_reference": reg.training_dataset_reference,
                "dataset_source_type": getattr(reg, "dataset_source_type", "historical_upload"),
                "provenance_confirmed": bool(getattr(ds, "provenance_confirmed", False)) if ds else False,
                "feature_schema": f_schema,
                "feature_schema_version": getattr(reg, "feature_schema_version", "g3_8feat_v1"),
                "target_definition": getattr(reg, "target_definition", ""),
                "target_policy_version": getattr(reg, "target_policy_version", ""),
                "validation_strategy": reg.validation_strategy,
                "val_macro_f1": val_m.get("macro_f1"),
                "val_balanced_acc": val_m.get("balanced_accuracy"),
                "val_at_risk_recall": val_m.get("at_risk_recall"),
                "test_macro_f1": ind_m.get("macro_f1"),
                "test_accuracy": ind_m.get("accuracy"),
                "test_at_risk_recall": ind_m.get("at_risk_recall"),
                "test_samples": ind_m.get("test_samples", 0),
                "calibration_status": "Available" if cal_ok else "N/A (Uncalibrated)",
                "acceptance_passed": bool(getattr(reg, "acceptance_passed", False)),
                "acceptance_notes": getattr(reg, "acceptance_notes", ""),
                "eligible": chk["eligible"],
                "evidence_tier": chk["evidence_tier"],
                "rollback_eligible": bool(was_activated and not bool(reg.is_active) and chk["eligible"]),
                "blocking_reasons": chk["blocking_reasons"],
                "warnings": chk["warnings"],
                "normalized_status": ns,
                "stored_status": getattr(reg, "status", "candidate"),
                "is_active": bool(reg.is_active),
                "is_archived": bool(getattr(reg, "is_archived", False)),
                "activated_at": getattr(reg, "activated_at", None),
                "activated_by": users.get(getattr(reg, "activated_by_user_id", None), "N/A") if getattr(reg, "activated_by_user_id", None) else "N/A",
                "created_at": reg.created_at,
                "artifact_sha256": chk["artifact_integrity"].get("actual_sha256") or getattr(reg, "artifact_sha256", ""),
                "artifact_size_bytes": chk["artifact_integrity"].get("actual_size") or getattr(reg, "artifact_size_bytes", 0),
                "sha256_match": chk["artifact_integrity"].get("sha256_match", False),
                "artifact_valid": chk["artifact_integrity"].get("valid", False),
                "artifact_reason": chk["artifact_integrity"].get("reason", ""),
                "dependency_versions": json.loads(getattr(reg, "dependency_versions_json", "{}") or "{}"),
            })

        active_items = [it for it in items if it["is_active"]]
        latest_train = items[0]["created_at"] if items else "None"
        active_ver_str = active_items[0]["model_version"] if active_items else "None Active"

        dept_rows = [{"Department": k, **v} for k, v in sorted(dept_summary.items())]

        return {
            "counts": counts,
            "latest_training_date": latest_train,
            "current_active_version": active_ver_str,
            "active_models": active_items,
            "items": items,
            "department_summary_df": pd.DataFrame(dept_rows),
            "inventory_df": pd.DataFrame(items),
        }


def compare_model_versions(
    auth_ctx: AuthContext,
    model_ids: list[int],
    db_url: Optional[str] = None,
) -> dict[str, Any]:
    """Compare selected authorized model versions and explicitly flag cross-dataset/split incomparability."""
    inv = get_registry_inventory(auth_ctx, verify_artifacts=False, db_url=db_url)
    id_set = {int(m) for m in model_ids}
    picked = [it for it in inv["items"] if it["model_id"] in id_set]
    if not picked:
        return {"rows_df": pd.DataFrame(), "directly_comparable": False, "comparability_note": "No matching models selected."}

    ds_sigs = {(it["dataset_id"], it["dataset_version"]) for it in picked}
    split_sigs = {it["validation_strategy"] for it in picked}
    pol_sigs = {it["target_definition"] for it in picked}
    directly_cmp = len(ds_sigs) <= 1 and len(split_sigs) <= 1 and len(pol_sigs) <= 1

    notes: list[str] = []
    if len(ds_sigs) > 1:
        notes.append("Different historical datasets or dataset versions selected")
    if len(split_sigs) > 1:
        notes.append("Different validation split strategies used")
    if len(pol_sigs) > 1:
        notes.append("Different institutional labelling policies used")

    cmp_rows = [
        {
            "Model ID": it["model_id"],
            "Algorithm": it["model_name"],
            "Model Version": it["model_version"],
            "Dataset Version": f"{it['dataset_name']} v{it['dataset_version']}",
            "Schema Version": it["feature_schema_version"],
            "Target Policy": it["target_policy_version"] or "Legacy",
            "Validation Strategy": it["validation_strategy"],
            "Val Macro-F1": it["val_macro_f1"] if it["val_macro_f1"] is not None else "N/A",
            "Balanced Accuracy": it["val_balanced_acc"] if it["val_balanced_acc"] is not None else "N/A",
            "At-Risk Recall": it["val_at_risk_recall"] if it["val_at_risk_recall"] is not None else "N/A",
            "Calibration": it["calibration_status"],
            "Trained At": it["created_at"],
            "Acceptance": "PASSED" if it["acceptance_passed"] else "BLOCKED",
            "Lifecycle Status": it["normalized_status"],
            "Active": it["is_active"],
        }
        for it in picked
    ]
    note_txt = (
        "All selected versions share the same dataset, split strategy, and labelling policy."
        if directly_cmp
        else "NOT DIRECTLY COMPARABLE: " + "; ".join(notes) + ". Interpret cross-cohort metric differences cautiously."
    )
    return {
        "rows_df": pd.DataFrame(cmp_rows),
        "directly_comparable": directly_cmp,
        "comparability_note": note_txt,
    }


def list_activation_history_df(
    auth_ctx: AuthContext,
    db_url: Optional[str] = None,
) -> pd.DataFrame:
    """List scoped activation, deactivation, rollback, archive, restore & rejected events without student PII."""
    with get_session(db_url) as session:
        actor = verify_auth_context(session, auth_ctx)
        require_roles(actor, ["faculty", "hod", "college_admin"])
        cid = int(actor.college_id)
        role = normalize_role(actor.role)

        stmt = (
            select(
                ModelActivationHistory.activation_id,
                ModelActivationHistory.model_id,
                ModelActivationHistory.previous_model_id,
                ModelActivationHistory.new_model_id,
                ModelActivationHistory.action,
                ModelActivationHistory.actor_user_id,
                ModelActivationHistory.actor_role,
                ModelActivationHistory.scope_key,
                ModelActivationHistory.operation_result,
                ModelActivationHistory.failure_reason,
                ModelActivationHistory.reason,
                ModelActivationHistory.created_at,
                MLModelRegistry.model_name,
                MLModelRegistry.model_version,
                MLModelRegistry.department_id,
                MLModelRegistry.subject_id,
                MLModelRegistry.trained_by_user_id,
                User.name.label("actor_name"),
            )
            .join(MLModelRegistry, MLModelRegistry.model_id == ModelActivationHistory.model_id)
            .outerjoin(User, User.user_id == ModelActivationHistory.actor_user_id)
            .where(ModelActivationHistory.college_id == cid)
            .order_by(ModelActivationHistory.activation_id.desc())
        )
        rows = [dict(r) for r in session.execute(stmt).mappings().all()]

        if role == "hod":
            d_id = int(actor.department_id or -1)
            rows = [r for r in rows if r["department_id"] is None or int(r["department_id"]) == d_id]
        elif role == "faculty":
            assigns = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.college_id == cid,
                    FacultyAssignment.faculty_id == int(actor.user_id),
                )
            ).scalars().all()
            subj_ids = {int(fa.subject_id) for fa in assigns if fa.subject_id is not None}
            rows = [
                r for r in rows
                if assigns and (
                    (r["subject_id"] is not None and int(r["subject_id"]) in subj_ids)
                    or (r["subject_id"] is None and r["trained_by_user_id"] == int(actor.user_id))
                )
            ]

        return pd.DataFrame(rows)
