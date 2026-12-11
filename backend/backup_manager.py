"""
Phase G8 Operational Backup, Integrity Verification & Isolated Disaster-Recovery Service.
Covers SQLite online snapshot backup, registered ML artifacts under `models/`, and
HMAC anonymization key + fingerprint continuity (never alters production secrets silently).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import sqlite3
from typing import Any, Optional

import config
from backend.db import reset_engine_cache


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_path_from_url(db_url: Optional[str]) -> Optional[str]:
    url = str(db_url or config.get_database_url()).strip()
    if url.startswith("sqlite:///"):
        return os.path.abspath(url[len("sqlite:///"):])
    return None


def _sqlite_integrity_ok(db_path: str) -> tuple[bool, str]:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        res = str(row[0]) if row else "unknown"
        return res.lower() == "ok", res
    finally:
        conn.close()


def create_system_backup(
    backup_root: str,
    *,
    db_url: Optional[str] = None,
    models_dir: Optional[str] = None,
    key_path: Optional[str] = None,
    label: str = "manual",
) -> dict[str, Any]:
    """
    Create a self-contained timestamped backup bundle containing:
    1. Consistent SQLite database snapshot via sqlite3 online backup API + PRAGMA integrity_check
    2. Registered ML artifacts under models_dir
    3. HMAC anonymization key file + .fingerprint (when stored on filesystem)
    4. SHA-256 manifest.json covering every backed-up file
    """
    db_path = _sqlite_path_from_url(db_url)
    if not db_path:
        raise ValueError(
            "Online Python backup helper supports SQLite URLs; for PostgreSQL deployments use pg_dump alongside artifact & key backups."
        )
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Source database does not exist: {db_path}")

    eff_models_dir = os.path.abspath(models_dir or config.MODELS_DIR)
    eff_key_path = os.path.abspath(key_path or config.DEFAULT_ANON_KEY_PATH)
    eff_fp_path = eff_key_path + ".fingerprint"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_lbl = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(label or "manual"))[:32]
    bundle_dir = os.path.abspath(os.path.join(backup_root, f"backup_{ts}_{safe_lbl}"))
    os.makedirs(bundle_dir, exist_ok=True)

    # 1. Atomic SQLite online snapshot
    snap_db = os.path.join(bundle_dir, "database.db")
    src_conn = sqlite3.connect(db_path)
    dst_conn = sqlite3.connect(snap_db)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    ok_int, int_msg = _sqlite_integrity_ok(snap_db)
    if not ok_int:
        raise RuntimeError(f"Backup snapshot failed PRAGMA integrity_check: {int_msg}")

    # Collect core table row counts from snapshot for verification
    row_counts: dict[str, int] = {}
    s_conn = sqlite3.connect(snap_db)
    try:
        for tbl in ("colleges", "departments", "users", "students", "ml_models", "predictions", "interventions", "actual_results"):
            try:
                cnt = s_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                row_counts[tbl] = int(cnt)
            except sqlite3.OperationalError:
                pass
    finally:
        s_conn.close()

    files_meta: dict[str, dict[str, Any]] = {
        "database.db": {
            "sha256": _sha256_file(snap_db),
            "bytes": os.path.getsize(snap_db),
        }
    }

    # 2. ML model artifacts
    dst_models = os.path.join(bundle_dir, "models")
    os.makedirs(dst_models, exist_ok=True)
    if os.path.isdir(eff_models_dir):
        for root, _, fnames in os.walk(eff_models_dir):
            rel_root = os.path.relpath(root, eff_models_dir)
            out_root = dst_models if rel_root == "." else os.path.join(dst_models, rel_root)
            os.makedirs(out_root, exist_ok=True)
            for fn in fnames:
                src_f = os.path.join(root, fn)
                dst_f = os.path.join(out_root, fn)
                shutil.copy2(src_f, dst_f)
                rel_key = os.path.relpath(dst_f, bundle_dir).replace("\\", "/")
                files_meta[rel_key] = {
                    "sha256": _sha256_file(dst_f),
                    "bytes": os.path.getsize(dst_f),
                }

    # 3. Anonymization HMAC key & fingerprint
    dst_secrets = os.path.join(bundle_dir, "secrets")
    os.makedirs(dst_secrets, exist_ok=True)
    key_backed_up = False
    if os.path.isfile(eff_key_path):
        dst_k = os.path.join(dst_secrets, "student_anon.key")
        shutil.copy2(eff_key_path, dst_k)
        files_meta["secrets/student_anon.key"] = {"sha256": _sha256_file(dst_k), "bytes": os.path.getsize(dst_k)}
        key_backed_up = True
    if os.path.isfile(eff_fp_path):
        dst_fp = os.path.join(dst_secrets, "student_anon.key.fingerprint")
        shutil.copy2(eff_fp_path, dst_fp)
        files_meta["secrets/student_anon.key.fingerprint"] = {"sha256": _sha256_file(dst_fp), "bytes": os.path.getsize(dst_fp)}

    manifest = {
        "created_at_utc": ts,
        "label": safe_lbl,
        "source_db_path": db_path,
        "key_backed_up": key_backed_up,
        "integrity_check": int_msg,
        "row_counts": row_counts,
        "files": files_meta,
    }
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {
        "backup_dir": bundle_dir,
        "manifest_path": manifest_path,
        "integrity_check": int_msg,
        "file_count": len(files_meta),
        "row_counts": row_counts,
        "key_backed_up": key_backed_up,
    }


def verify_backup_integrity(backup_dir: str) -> dict[str, Any]:
    """Verify manifest SHA-256 digests, SQLite snapshot integrity, and key presence."""
    manifest_path = os.path.join(backup_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return {"valid": False, "reason": f"Missing backup manifest: {manifest_path}", "mismatches": []}

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    files_meta = manifest.get("files") or {}
    mismatches: list[str] = []
    for rel_path, meta in files_meta.items():
        abs_p = os.path.join(backup_dir, rel_path.replace("/", os.sep))
        if not os.path.isfile(abs_p):
            mismatches.append(f"Missing file: {rel_path}")
            continue
        if _sha256_file(abs_p) != meta.get("sha256"):
            mismatches.append(f"SHA-256 mismatch: {rel_path}")

    snap_db = os.path.join(backup_dir, "database.db")
    ok_int, int_msg = (False, "missing database.db") if not os.path.isfile(snap_db) else _sqlite_integrity_ok(snap_db)
    if not ok_int:
        mismatches.append(f"SQLite PRAGMA integrity_check failed: {int_msg}")

    return {
        "valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "integrity_check": int_msg,
        "file_count": len(files_meta),
        "row_counts": manifest.get("row_counts") or {},
    }


def restore_system_backup(
    backup_dir: str,
    *,
    target_db_path: str,
    target_models_dir: str,
    target_key_path: str,
    verify_first: bool = True,
) -> dict[str, Any]:
    """
    Restore a verified backup bundle into the supplied target database, models, and secret key paths.
    Refuses corrupted bundles and verifies anonymization key consistency post-restore.
    """
    if verify_first:
        v = verify_backup_integrity(backup_dir)
        if not v["valid"]:
            raise ValueError("Refusing to restore corrupted backup: " + "; ".join(v["mismatches"]))

    abs_db = os.path.abspath(target_db_path)
    abs_models = os.path.abspath(target_models_dir)
    abs_key = os.path.abspath(target_key_path)
    os.makedirs(os.path.dirname(abs_db), exist_ok=True)
    os.makedirs(abs_models, exist_ok=True)
    os.makedirs(os.path.dirname(abs_key), exist_ok=True)

    reset_engine_cache()

    src_db = os.path.join(backup_dir, "database.db")
    src_conn = sqlite3.connect(src_db)
    dst_conn = sqlite3.connect(abs_db)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    ok_int, int_msg = _sqlite_integrity_ok(abs_db)
    if not ok_int:
        raise RuntimeError(f"Restored database failed PRAGMA integrity_check: {int_msg}")

    src_models = os.path.join(backup_dir, "models")
    if os.path.isdir(src_models):
        for root, _, fnames in os.walk(src_models):
            rel_root = os.path.relpath(root, src_models)
            out_root = abs_models if rel_root == "." else os.path.join(abs_models, rel_root)
            os.makedirs(out_root, exist_ok=True)
            for fn in fnames:
                shutil.copy2(os.path.join(root, fn), os.path.join(out_root, fn))

    src_key = os.path.join(backup_dir, "secrets", "student_anon.key")
    src_fp = os.path.join(backup_dir, "secrets", "student_anon.key.fingerprint")
    if os.path.isfile(src_key):
        shutil.copy2(src_key, abs_key)
    if os.path.isfile(src_fp):
        shutil.copy2(src_fp, abs_key + ".fingerprint")

    restored_url = "sqlite:///" + abs_db.replace("\\", "/")
    key_chk = config.verify_anonymization_key_consistency(key_file_path=abs_key, db_url=restored_url)
    return {
        "restored": True,
        "target_db_path": abs_db,
        "integrity_check": int_msg,
        "key_consistent": bool(key_chk.get("consistent")),
        "key_fingerprint": key_chk.get("fingerprint"),
    }
