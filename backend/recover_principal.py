"""
Server-side CLI utility for emergency Principal (college_admin) account recovery.
Never exposed via the web UI; requires direct local host / database access.

Usage:
    python -m backend.recover_principal --username Ayra
"""
import argparse
import getpass
from sqlalchemy import select
from backend.db import get_session
from backend.models import User
from backend.security import hash_password, log_audit, normalize_role


def recover_principal_account(
    username: str,
    new_password: str,
    reactivate: bool = False,
    db_url: str | None = None,
) -> tuple[bool, str]:
    """
    Reset the password (and optionally reactivate) an existing Principal (`college_admin`) account.
    Rejects non-Principal roles so HOD, Faculty, and deactivated Super Admin accounts cannot be escalated.
    """
    clean_user = str(username or "").strip()
    if not clean_user:
        return False, "Principal username is required."
    if not new_password or len(new_password) < 8:
        return False, "New password must be at least 8 characters long."

    with get_session(db_url) as session:
        user = session.execute(select(User).where(User.username == clean_user)).scalar_one_or_none()
        if user is None:
            return False, f"Account '{clean_user}' not found."

        if normalize_role(user.role) != "college_admin":
            return False, f"Recovery refused: account '{clean_user}' is not a Principal (college_admin) account."

        if user.status != "active" and not reactivate:
            return False, f"Account '{clean_user}' is inactive. Re-run with --reactivate only if intended."

        user.password_hash = hash_password(new_password)
        if reactivate and user.status != "active":
            user.status = "active"

        log_audit(
            session,
            user.user_id,
            user.college_id,
            "PRINCIPAL_CLI_RECOVERY",
            f"target={user.username}, reactivated={bool(reactivate)}",
        )
        return True, f"Recovered Principal account '{user.username}' successfully."


def main():
    parser = argparse.ArgumentParser(description="SISTec-R Principal Account CLI Recovery")
    parser.add_argument("--username", required=True, help="Existing Principal (college_admin) username")
    parser.add_argument("--reactivate", action="store_true", help="Also set status back to active if inactive")
    parser.add_argument("--db-url", default=None, help="Optional database URL override")
    args = parser.parse_args()

    p1 = getpass.getpass("Enter new Principal password (min 8 chars): ")
    p2 = getpass.getpass("Confirm new Principal password: ")
    if p1 != p2:
        raise SystemExit("Error: passwords do not match.")

    ok, msg = recover_principal_account(args.username, p1, reactivate=args.reactivate, db_url=args.db_url)
    print(msg)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
