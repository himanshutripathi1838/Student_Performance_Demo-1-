import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SQLITE_PATH = os.path.join(BASE_DIR, "data", "streamlit_edupredict.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ANON_SECRET_ENV_VAR = "EDUPREDICT_ANON_SECRET_KEY"
ANON_KEY_FILE_ENV_VAR = "EDUPREDICT_ANON_KEY_FILE"
DEFAULT_ANON_KEY_PATH = os.path.join(os.path.dirname(DEFAULT_SQLITE_PATH), ".secrets", "student_anon.key")


def get_database_url(db_path: str | None = None) -> str:
    """Resolve database URL from DATABASE_URL env var or fallback to local SQLite file."""
    if db_path:
        norm = os.path.abspath(db_path).replace("\\", "/")
        return f"sqlite:///{norm}"
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        # Handle Heroku/cloud postgres:// shorthand if provided
        if env_url.startswith("postgres://"):
            return env_url.replace("postgres://", "postgresql+psycopg2://", 1)
        return env_url
    norm_default = DEFAULT_SQLITE_PATH.replace("\\", "/")
    return f"sqlite:///{norm_default}"


def get_auth_secret() -> str:
    """Resolve secret key from environment variable without hardcoding production credentials."""
    return os.environ.get("EDUPREDICT_SECRET_KEY", "dev-local-only-change-in-production")


def _db_has_modern_pseudonymous_records(db_url: str | None = None) -> bool:
    """Return True if target DB already holds keyed 128-bit S-<32HEX> student identifiers."""
    import re
    import sqlite3

    url = (db_url or get_database_url()).strip()
    if not url.startswith("sqlite:///"):
        return False
    db_file = url[len("sqlite:///"):]
    if not db_file or not os.path.exists(db_file):
        return False

    mod_re = re.compile(r"^S-[0-9A-F]{32}$")
    checks = [
        ("students", "student_code"),
        ("ml_training_records", "student_identifier_hash"),
        ("predictions", "student_code"),
        ("attendance_logs", "student_id"),
        ("marks_logs", "student_id"),
        ("interventions", "student_id"),
    ]
    try:
        conn = sqlite3.connect(db_file, timeout=2.0)
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tbl, col in checks:
                if tbl not in tbls:
                    continue
                for (val,) in conn.execute(f"SELECT DISTINCT {col} FROM {tbl}").fetchall():
                    if mod_re.match(str(val or "").strip()):
                        return True
        finally:
            conn.close()
    except Exception:
        return False
    return False


def _compute_key_fingerprint(secret_bytes: bytes) -> str:
    import hashlib
    import hmac

    return hmac.new(secret_bytes, b"EDUPREDICT_KEY_FINGERPRINT_V1", hashlib.sha256).hexdigest()[:16].upper()


def verify_anonymization_key_consistency(
    key_file_path: str | None = None,
    db_url: str | None = None,
) -> dict:
    """Verify external secret key presence, permissions, and consistency against recorded non-secret fingerprint."""
    secret_bytes = get_anonymization_secret(key_file_path=key_file_path, db_url=db_url)
    fp = _compute_key_fingerprint(secret_bytes)
    resolved_path = os.path.abspath(
        key_file_path
        or os.environ.get(ANON_KEY_FILE_ENV_VAR, "").strip()
        or DEFAULT_ANON_KEY_PATH
    )
    fp_path = resolved_path + ".fingerprint"
    recorded_fp = None
    if os.path.exists(fp_path):
        with open(fp_path, "r", encoding="utf-8") as fh:
            recorded_fp = fh.read().strip()
        if recorded_fp and recorded_fp != fp:
            return {
                "consistent": False,
                "fingerprint": fp,
                "recorded_fingerprint": recorded_fp,
                "reason": "Anonymization secret key mismatch against persisted deployment fingerprint.",
            }
    return {
        "consistent": True,
        "fingerprint": fp,
        "recorded_fingerprint": recorded_fp or fp,
        "key_source": "env" if any(os.environ.get(k, "").strip() for k in (ANON_SECRET_ENV_VAR, "STUDENT_ANON_SECRET_KEY")) else resolved_path,
    }


def get_anonymization_secret(
    key_file_path: str | None = None,
    db_url: str | None = None,
) -> bytes:
    """
    Resolve the HMAC-SHA-256 secret key for student identifier anonymization from outside source code:
    1) Environment variable EDUPREDICT_ANON_SECRET_KEY (or STUDENT_ANON_SECRET_KEY),
    2) External persisted 256-bit key file (EDUPREDICT_ANON_KEY_FILE or data/.secrets/student_anon.key).
    Refuses silent key regeneration when the database already depends on keyed 128-bit identifiers.
    """
    import secrets

    for env_name in (ANON_SECRET_ENV_VAR, "STUDENT_ANON_SECRET_KEY"):
        env_secret = os.environ.get(env_name, "").strip()
        if env_secret:
            if len(env_secret.encode("utf-8")) < 16:
                raise ValueError(f"{env_name} must be at least 16 bytes for HMAC-SHA-256 anonymization.")
            return env_secret.encode("utf-8")

    resolved_path = os.path.abspath(
        key_file_path
        or os.environ.get(ANON_KEY_FILE_ENV_VAR, "").strip()
        or DEFAULT_ANON_KEY_PATH
    )
    fp_path = resolved_path + ".fingerprint"
    if os.path.exists(resolved_path):
        with open(resolved_path, "r", encoding="utf-8") as fh:
            raw_key = fh.read().strip()
        if len(raw_key.encode("utf-8")) >= 32:
            sec_b = raw_key.encode("utf-8")
            if os.path.exists(fp_path):
                with open(fp_path, "r", encoding="utf-8") as fhf:
                    rec_fp = fhf.read().strip()
                if rec_fp and rec_fp != _compute_key_fingerprint(sec_b):
                    raise RuntimeError(
                        "Anonymization key file does not match persisted key fingerprint. Refusing silent drift."
                    )
            return sec_b
        raise ValueError(f"Persisted anonymization key file '{resolved_path}' is corrupted or too short.")

    # Never silently provision a brand new key when existing DB rows already depend on an earlier HMAC key
    if _db_has_modern_pseudonymous_records(db_url=db_url):
        raise RuntimeError(
            "Anonymization secret key is missing while database already contains keyed 128-bit pseudonymous student records. "
            "Refusing silent key regeneration to prevent splitting existing student identities. "
            f"Restore '{resolved_path}' from backup or set {ANON_SECRET_ENV_VAR}."
        )

    os.makedirs(os.path.dirname(resolved_path), exist_ok=True)
    generated = secrets.token_hex(32)  # 256-bit cryptographically strong secret
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(resolved_path, flags, 0o600)
        try:
            os.write(fd, (generated + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        try:
            os.chmod(resolved_path, 0o600)
        except OSError:
            pass
        sec_b = generated.encode("utf-8")
        if not os.path.exists(fp_path):
            try:
                with open(fp_path, "w", encoding="utf-8") as fhf:
                    fhf.write(_compute_key_fingerprint(sec_b) + "\n")
            except OSError:
                pass
        return sec_b
    except FileExistsError:
        with open(resolved_path, "r", encoding="utf-8") as fh:
            raw_key = fh.read().strip()
        if len(raw_key.encode("utf-8")) >= 32:
            return raw_key.encode("utf-8")
        raise ValueError(f"Existing anonymization key file '{resolved_path}' is invalid.")
