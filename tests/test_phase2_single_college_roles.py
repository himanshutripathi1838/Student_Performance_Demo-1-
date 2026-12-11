import os
import py_compile
import shutil
import sqlite3
import sys
import tempfile
import unittest
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import repositories as repo
from backend.migrations import migrate_to_single_college_sistecr, run_migrations
from backend.security import AuthContext, SINGLE_COLLEGE_MODE
import ml_engine


class TestPhase2SingleCollegeRoles(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_sc_p2_")
        self.db_path = os.path.join(self.tmp_dir, "sistecr_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compile_all_phase2_modules(self):
        for rel in [
            "app.py",
            "database.py",
            os.path.join("backend", "models.py"),
            os.path.join("backend", "security.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "repositories.py"),
            os.path.join("backend", "ml_pipeline.py"),
            os.path.join("ui", "college_admin_views.py"),
            os.path.join("ui", "hod_views.py"),
            os.path.join("ui", "ml_training_views.py"),
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_three_role_hierarchy_permissions_and_escalation_blocks(self):
        self.assertTrue(SINGLE_COLLEGE_MODE)

        # 1. One-time initial Principal setup
        principal, err_p = repo.register_principal_account(
            "ayra_principal", "PrincipalPass1!", "Ayra Singh", db_url=self.db_url
        )
        self.assertIsNone(err_p)
        p_ctx = repo.auth_context_from_user_dict(principal)

        # Second public registration must fail
        dup_p, dup_err = repo.register_principal_account(
            "rogue_principal", "RoguePass1!", "Rogue Admin", db_url=self.db_url
        )
        self.assertIsNone(dup_p)
        self.assertIn("already complete", dup_err.lower())

        # Create 2 departments, courses, session; HODs create classes & subjects inside their depts
        d_ai = repo.create_department(p_ctx, "CSE-AIML", db_url=self.db_url)
        d_me = repo.create_department(p_ctx, "Mechanical", db_url=self.db_url)
        c_ai = repo.create_course(p_ctx, d_ai, "BTech AIML", db_url=self.db_url)
        c_me = repo.create_course(p_ctx, d_me, "BTech ME", db_url=self.db_url)
        sess = repo.create_academic_session(p_ctx, "2026-27", db_url=self.db_url)

        # 2. Principal creates HODs (must have valid department)
        bad_hod, bad_err = repo.create_college_user(
            p_ctx, "hod_nodept", "HodPass123", "hod", "No Dept HOD", db_url=self.db_url
        )
        self.assertIsNone(bad_hod)
        self.assertIn("department", bad_err.lower())

        hod_ai, h_err = repo.create_college_user(
            p_ctx, "hod_aiml", "HodPass123", "hod", "Dr. HOD AIML", department_id=d_ai, db_url=self.db_url
        )
        self.assertIsNone(h_err)
        self.assertEqual(hod_ai["role"], "hod")
        self.assertEqual(hod_ai["department_id"], d_ai)

        hod_me, hm_err = repo.create_college_user(
            p_ctx, "hod_me", "HodPass123", "hod", "Dr. HOD ME", department_id=d_me, db_url=self.db_url
        )
        self.assertIsNone(hm_err)
        h_me_ctx = repo.auth_context_from_user_dict(hod_me)

        # Re-authenticate HOD cleanly
        hod_login, hl_err = repo.authenticate_user("hod_aiml", "HodPass123", expected_role="hod", db_url=self.db_url)
        self.assertIsNone(hl_err)
        self.assertEqual(hod_login["department_name"], "CSE-AIML")
        h_ctx = repo.auth_context_from_user_dict(hod_login)

        cls_ai = repo.create_class_group(h_ctx, c_ai, "5th", "A", sess, "AIML-5A", db_url=self.db_url)
        cls_me = repo.create_class_group(h_me_ctx, c_me, "5th", "A", sess, "ME-5A", db_url=self.db_url)
        sub_ai = repo.create_subject(h_ctx, c_ai, "5th", "DBMS", "AL-501", db_url=self.db_url)
        sub_me = repo.create_subject(h_me_ctx, c_me, "5th", "Thermodynamics", "ME-501", db_url=self.db_url)

        # Principal cannot bypass HOD to create Faculty or Classes/Subjects
        with self.assertRaises(PermissionError):
            repo.create_class_group(p_ctx, c_ai, "5th", "B", sess, "AIML-5B", db_url=self.db_url)
        bad_fac_p, bad_fac_p_err = repo.create_college_user(
            p_ctx, "fac_direct", "FacPass123", "faculty", "Direct Fac", department_id=d_ai, db_url=self.db_url
        )
        self.assertIsNone(bad_fac_p)
        self.assertIn("hod", (bad_fac_p_err or "").lower())

        # HOD creates Faculty inside OWN department cleanly
        fac_ai, f_err = repo.create_college_user(
            h_ctx, "fac_aiml", "FacPass123", "faculty", "Prof. Priyanka", department_id=d_ai, db_url=self.db_url
        )
        self.assertIsNone(f_err)
        f_ctx = repo.auth_context_from_user_dict(fac_ai)

        # Privilege escalation & cross-department blocks for HOD
        esc_hod, esc_err = repo.create_college_user(
            h_ctx, "evil_principal", "EvilPass123", "college_admin", "Evil", db_url=self.db_url
        )
        self.assertIsNone(esc_hod)
        self.assertIn("only create faculty", esc_err.lower())

        cross_fac, cross_err = repo.create_college_user(
            h_ctx, "fac_me_try", "FacPass123", "faculty", "ME Fac", department_id=d_me, db_url=self.db_url
        )
        self.assertIsNone(cross_fac)
        self.assertIn("outside", cross_err.lower())

        # Faculty cannot create accounts at all
        fac_try, ft_err = repo.create_college_user(f_ctx, "rogue_f", "Pass1234", "faculty", "Rogue", db_url=self.db_url)
        self.assertIsNone(fac_try)
        self.assertIn("denied", ft_err.lower())

        # HOD manages ONLY own department assignments & records
        repo.assign_faculty(h_ctx, fac_ai["user_id"], cls_ai, sub_ai, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.assign_faculty(h_ctx, fac_ai["user_id"], cls_me, sub_me, db_url=self.db_url)

        # Verify HOD department lists strictly exclude Mechanical department
        hod_depts = repo.list_departments_df(h_ctx, db_url=self.db_url)
        self.assertEqual(hod_depts["department_name"].tolist(), ["CSE-AIML"])
        hod_classes = repo.list_class_groups_df(h_ctx, db_url=self.db_url)
        self.assertEqual(hod_classes["class_name"].tolist(), ["AIML-5A"])

        # Spoofed department_id in AuthContext must be rejected
        spoof_h_ctx = AuthContext(
            user_id=h_ctx.user_id,
            username=h_ctx.username,
            role="hod",
            college_id=h_ctx.college_id,
            department_id=d_me,
        )
        with self.assertRaises(PermissionError):
            repo.get_hod_portal_overview_data(spoof_h_ctx, db_url=self.db_url)

        # Department overview & cross-department HOD isolation checks
        fac_me, _ = repo.create_college_user(
            h_me_ctx, "fac_me", "FacPass123", "faculty", "Prof. ME", department_id=d_me, db_url=self.db_url
        )
        repo.assign_faculty(h_me_ctx, fac_me["user_id"], cls_me, sub_me, db_url=self.db_url)
        # HOD AIML cannot deactivate ME faculty
        with self.assertRaises(PermissionError):
            repo.update_user_status(h_ctx, fac_me["user_id"], "inactive", db_url=self.db_url)

        # Faculty upload & HOD visibility
        sample_df = pd.DataFrame([{
            "student_id": "230101",
            "attendance": 52.0,
            "internal_1": 9.0,
            "internal_2": 14.0,
            "assignment": 4.0,
            "practical": 20.0,
            "exam_marks": 0.0,
            "overall_score": 42.0,
            "category": "At Risk",
            "main_reason": "Low attendance",
            "recovery_plan": "Remedial mentoring",
        }])
        repo.save_uploaded_class_records(
            f_ctx, "aiml.csv", "AIML-5A", "DBMS", "5th", sample_df, class_id=cls_ai, subject_id=sub_ai, db_url=self.db_url
        )
        ov = repo.get_hod_portal_overview_data(h_ctx, db_url=self.db_url)
        self.assertEqual(ov["department_name"], "CSE-AIML")
        self.assertEqual(ov["total_records"], 1)
        self.assertEqual(ov["risk_count"], 1)

    def test_single_college_migration_preserves_data_and_blocks_super_admin_login(self):
        # Seed legacy-style college 'SISTec', active super_admin, active Principal & Faculty
        sa, sa_err = repo.bootstrap_first_super_admin("legacy_sa", "LegacyPass!1", "Legacy SA", db_url=self.db_url)
        self.assertIsNone(sa_err)
        sa_ctx = repo.auth_context_from_user_dict(sa)
        col = repo.create_college(sa_ctx, "SISTec", "01", db_url=self.db_url)
        adm = repo.create_college_admin(sa_ctx, col["college_id"], "ayra", "AyraPass123", "Ayra Singh", db_url=self.db_url)
        adm_ctx = repo.auth_context_from_user_dict(adm)
        d_legacy = repo.create_department(adm_ctx, "CSE", db_url=self.db_url)
        hod_legacy, _ = repo.create_college_user(adm_ctx, "hod_leg", "HodPass123", "hod", "HOD Legacy", department_id=d_legacy, db_url=self.db_url)
        hod_leg_ctx = repo.auth_context_from_user_dict(hod_legacy)
        fac, _ = repo.create_college_user(hod_leg_ctx, "priyanka", "PriPass123", "faculty", "Priyanka", db_url=self.db_url)

        # In single-college mode, super_admin authentication must be blocked
        sa_login, sa_msg = repo.authenticate_user("legacy_sa", "LegacyPass!1", db_url=self.db_url)
        self.assertIsNone(sa_login)
        self.assertIn("disabled", sa_msg.lower())

        res = migrate_to_single_college_sistecr(db_url=self.db_url, deactivate_legacy_super_admin=True)
        self.assertTrue(res["renamed_college"])
        self.assertEqual(res["college_name"], "SISTec-R")
        self.assertEqual(res["deactivated_super_admins"], ["legacy_sa"])

        # Existing Principal & Faculty keep working untouched with existing passwords & IDs
        ayra_u, ayra_err = repo.authenticate_user("ayra", "AyraPass123", expected_role="admin", db_url=self.db_url)
        self.assertIsNone(ayra_err)
        self.assertEqual(ayra_u["user_id"], adm["user_id"])
        self.assertEqual(ayra_u["college_name"], "SISTec-R")

        pri_u, pri_err = repo.authenticate_user("priyanka", "PriPass123", expected_role="faculty", db_url=self.db_url)
        self.assertIsNone(pri_err)
        self.assertEqual(pri_u["user_id"], fac["user_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
