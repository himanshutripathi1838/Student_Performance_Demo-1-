import os
import py_compile
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import repositories as repo
from backend.migrations import run_migrations
from backend.security import AuthContext


class TestPhase3Portals(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p3_")
        self.db_path = os.path.join(self.tmp_dir, "phase3_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compile_ui_and_root_modules(self):
        for rel in [
            "app.py",
            os.path.join("backend", "repositories.py"),
            os.path.join("ui", "__init__.py"),
            os.path.join("ui", "shared.py"),
            os.path.join("ui", "super_admin_views.py"),
            os.path.join("ui", "college_admin_views.py"),
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_super_admin_bootstrap_and_college_admin_isolation(self):
        self.assertFalse(repo.has_super_admin(db_url=self.db_url))

        sa, err = repo.bootstrap_first_super_admin(
            "root_sa", "StrongSA!99", "Main Super Admin", email="root@platform.edu", db_url=self.db_url
        )
        self.assertIsNone(err)
        self.assertTrue(repo.has_super_admin(db_url=self.db_url))
        sa_ctx = repo.auth_context_from_user_dict(sa)

        # Second bootstrap attempt MUST fail cleanly
        sa2, err2 = repo.bootstrap_first_super_admin(
            "rogue_sa", "StrongSA!99", "Rogue SA", db_url=self.db_url
        )
        self.assertIsNone(sa2)
        self.assertIn("already exists", err2.lower())

        # Create 2 colleges + admins
        c_a = repo.create_college(sa_ctx, "College One", "COL1", email="one@edu.in", address="City 1", db_url=self.db_url)
        c_b = repo.create_college(sa_ctx, "College Two", "COL2", email="two@edu.in", address="City 2", status="pending", db_url=self.db_url)

        adm_a = repo.create_college_admin(sa_ctx, c_a["college_id"], "adm1", "AdmPass123", "Admin One", db_url=self.db_url)
        adm_b = repo.create_college_admin(sa_ctx, c_b["college_id"], "adm2", "AdmPass123", "Admin Two", db_url=self.db_url)
        ctx_a = repo.auth_context_from_user_dict(adm_a)
        ctx_b = repo.auth_context_from_user_dict(adm_b)

        # Pending college B cannot log in until Super Admin activates it
        b_login, b_err = repo.authenticate_user("adm2", "AdmPass123", db_url=self.db_url)
        self.assertIsNone(b_login)
        self.assertIn("pending", b_err.lower())

        repo.update_college_status(sa_ctx, c_b["college_id"], "active", db_url=self.db_url)
        b_login2, b_err2 = repo.authenticate_user("adm2", "AdmPass123", db_url=self.db_url)
        self.assertIsNotNone(b_login2)
        self.assertIsNone(b_err2)

        # College A Admin updates own college profile only
        upd_a = repo.update_own_college_profile(ctx_a, "College One Updated", "newone@edu.in", "Campus A", db_url=self.db_url)
        self.assertEqual(upd_a["college_name"], "College One Updated")

        # College B Admin still sees College Two (completely isolated)
        prof_b = repo.get_college_profile(ctx_b, db_url=self.db_url)
        self.assertEqual(prof_b["college_name"], "College Two")

        # Super Admin aggregate view & audit logs
        agg = repo.get_platform_college_aggregates_df(sa_ctx, db_url=self.db_url)
        self.assertEqual(len(agg), 2)
        admins_df = repo.list_college_admins_df(sa_ctx, db_url=self.db_url)
        self.assertEqual(len(admins_df), 2)
        health = repo.get_platform_health_info(sa_ctx, db_url=self.db_url)
        self.assertEqual(health["db_dialect"], "SQLITE")

        # Cross-college profile update attempt blocked
        d_a = repo.create_department(ctx_a, "CSE", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(ctx_a, "hoda", "HodPass123", "hod", "HOD A", department_id=d_a, db_url=self.db_url)
        ok_cross, msg_cross = repo.update_college_user_profile(ctx_b, hod_a["user_id"], "Hacked Name", None, db_url=self.db_url)
        self.assertFalse(ok_cross)
        self.assertIn("different college", msg_cross.lower())

        # Audit log scoping: College A Admin only sees College A logs; Super Admin sees all
        logs_a = repo.get_audit_logs_df(ctx_a, db_url=self.db_url)
        self.assertTrue((logs_a["college_id"] == c_a["college_id"]).all())
        logs_sa = repo.get_audit_logs_df(sa_ctx, db_url=self.db_url)
        self.assertGreater(len(logs_sa), len(logs_a))

    def test_register_principal_account_single_college(self):
        # On a fresh database, one-time Principal setup initializes active SISTec-R college and Principal account
        self.assertFalse(repo.has_college_admin(db_url=self.db_url))
        p1, err1 = repo.register_principal_account(
            "principal_1", "PassPrincipal1", "Dr. Principal One", email="p1@sistecr.ac.in", db_url=self.db_url
        )
        self.assertIsNone(err1)
        self.assertIsNotNone(p1)
        self.assertEqual(p1["role"], "admin")
        self.assertEqual(p1["college_name"], "SISTec-R")
        self.assertTrue(repo.has_college_admin(db_url=self.db_url))

        # Authenticating under expected_role="admin" succeeds cleanly
        auth_u, auth_err = repo.authenticate_user("principal_1", "PassPrincipal1", expected_role="admin", db_url=self.db_url)
        self.assertIsNone(auth_err)
        self.assertEqual(auth_u["username"], "principal_1")

        # Second public self-registration attempt MUST be blocked once Principal exists
        p2, err2 = repo.register_principal_account(
            "principal_2", "PassPrincipal2", "Dr. Principal Two", email="p2@sistecr.ac.in", db_url=self.db_url
        )
        self.assertIsNone(p2)
        self.assertIn("complete", err2.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
