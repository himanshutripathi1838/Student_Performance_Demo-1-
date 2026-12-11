import os
import py_compile
import shutil
import sys
import tempfile
import unittest
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import repositories as repo
from backend.migrations import run_migrations
from backend.models import Base, College, User, utcnow_str
from backend.security import AuthContext, hash_password


class TestPhase2MultiTenant(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p2_")
        self.test_db_path = os.path.join(self.tmp_dir, "test_multitenant.db")
        self.db_url = f"sqlite:///{self.test_db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        # Bootstrap a Super Admin explicitly for test environment
        with backend_db.get_session(self.db_url) as session:
            sa = User(
                college_id=None,
                username="superadmin",
                name="Platform Super Admin",
                email="superadmin@platform.edu",
                password_hash=hash_password("SuperPass!2026"),
                role="super_admin",
                status="active",
                created_at=utcnow_str(),
            )
            session.add(sa)
            session.flush()
            self.super_ctx = AuthContext(
                user_id=sa.user_id,
                username=sa.username,
                role="super_admin",
                college_id=None,
                name=sa.name,
            )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compile_all_python_modules(self):
        files = [
            "config.py",
            "database.py",
            "ml_engine.py",
            "app.py",
            os.path.join("backend", "__init__.py"),
            os.path.join("backend", "db.py"),
            os.path.join("backend", "models.py"),
            os.path.join("backend", "security.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "repositories.py"),
        ]
        for rel in files:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_safe_migration_of_backup_database(self):
        bak_db = os.path.join(ROOT_DIR, "backups", "pre_phase2_20261203", "data", "streamlit_edupredict.db")
        self.assertTrue(os.path.exists(bak_db), "Pre-Phase 2 backup DB must exist")
        mig_path = os.path.join(self.tmp_dir, "migrated_copy.db")
        shutil.copy2(bak_db, mig_path)
        mig_url = f"sqlite:///{mig_path.replace(os.sep, '/')}"

        run_migrations(mig_url)
        # Idempotency second call
        run_migrations(mig_url)

        with backend_db.get_session(mig_url) as session:
            from sqlalchemy import inspect as sa_inspect
            tables = set(sa_inspect(session.bind).get_table_names())
            for req_tbl in [
                "colleges", "users", "departments", "courses", "academic_sessions",
                "classes", "subjects", "students", "faculty_assignments", "uploads",
                "academic_records", "actual_results", "predictions", "ml_models",
                "training_history", "audit_logs", "college_settings",
            ]:
                self.assertIn(req_tbl, tables)
            for t in tables:
                self.assertFalse(t.startswith("_legacy_"), f"Stale staging table {t} left behind")

            colleges = session.query(College).all()
            self.assertEqual(len(colleges), 1)
            users = session.query(User).all()
            usernames = {u.username for u in users}
            self.assertEqual(usernames, {"admin", "shivani", "Priyanka"})

        # Verify Priyanka can log in and only see her migrated 99 records
        # Look up Priyanka's user row directly to build verified AuthContext
        with backend_db.get_session(mig_url) as session:
            pri = session.query(User).filter_by(username="Priyanka").one()
            pri_ctx = AuthContext(
                user_id=pri.user_id,
                username=pri.username,
                role="faculty",
                college_id=pri.college_id,
                name=pri.name,
            )
            adm = session.query(User).filter_by(username="admin").one()
            adm_ctx = AuthContext(
                user_id=adm.user_id,
                username=adm.username,
                role="college_admin",
                college_id=adm.college_id,
                name=adm.name,
            )

        pri_ups = repo.get_uploads_df(pri_ctx, db_url=mig_url)
        self.assertEqual(len(pri_ups), 1)
        self.assertEqual(int(pri_ups.iloc[0]["row_count"]), 99)

        pri_recs = repo.get_academic_records_df(pri_ctx, db_url=mig_url)
        self.assertEqual(len(pri_recs), 99)

        adm_preds = repo.get_predictions_df(adm_ctx, db_url=mig_url)
        self.assertEqual(len(adm_preds), 1)

    def _sample_cleaned_df(self, ids: list[str], high: bool = True) -> pd.DataFrame:
        rows = []
        for idx, raw_id in enumerate(ids):
            att = 88.0 - idx * 3 if high else 52.0 + idx * 4
            ovr = 82.0 - idx * 2 if high else 46.0 + idx * 5
            cat = "Good" if att >= 75 and ovr >= 75 else ("At Risk" if att < 60 or ovr < 50 else "Average")
            rows.append({
                "student_id": raw_id,
                "attendance": att,
                "internal_1": 22.0 if high else 10.0,
                "internal_2": 34.0 if high else 16.0,
                "assignment": 8.5 if high else 5.0,
                "practical": 42.0 if high else 24.0,
                "exam_marks": ovr,
                "overall_score": ovr,
                "category": cat,
                "main_reason": "Demo synthetic test record",
                "recovery_plan": "Demo synthetic plan",
            })
        return pd.DataFrame(rows)

    def test_two_college_isolation_and_rbac(self):
        # 1. Super Admin registers College A and College B
        col_a = repo.create_college(self.super_ctx, "Demo Alpha College", "ALPHA", db_url=self.db_url)
        col_b = repo.create_college(self.super_ctx, "Demo Beta Institute", "BETA", db_url=self.db_url)

        admin_a = repo.create_college_admin(self.super_ctx, col_a["college_id"], "admin_a", "AlphaAdmin123", "Admin A", db_url=self.db_url)
        admin_b = repo.create_college_admin(self.super_ctx, col_b["college_id"], "admin_b", "BetaAdmin123", "Admin B", db_url=self.db_url)
        ctx_admin_a = repo.auth_context_from_user_dict(admin_a)
        ctx_admin_b = repo.auth_context_from_user_dict(admin_b)

        # College Admin CANNOT call Super Admin operations
        with self.assertRaises(PermissionError):
            repo.create_college(ctx_admin_a, "Rogue College", "ROGUE", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_platform_summary(ctx_admin_a, db_url=self.db_url)

        # 2. College A Admin sets up Dept, Course, Session, HOD -> HOD sets up 2 Classes, 2 Subjects, 2 Faculty
        dept_a = repo.create_department(ctx_admin_a, "CSE", db_url=self.db_url)
        course_a = repo.create_course(ctx_admin_a, dept_a, "BTech CSE", db_url=self.db_url)
        sess_a = repo.create_academic_session(ctx_admin_a, "2026-27", db_url=self.db_url)
        hod_a, eh_a = repo.create_college_user(ctx_admin_a, "hod_a2", "HodPass123", "hod", "HOD A", department_id=dept_a, db_url=self.db_url)
        self.assertIsNone(eh_a)
        ctx_hod_a = repo.auth_context_from_user_dict(hod_a)

        fac_a1, err1 = repo.create_college_user(ctx_hod_a, "fac_a1", "FacPass123", "faculty", "Faculty A1", db_url=self.db_url)
        fac_a2, err2 = repo.create_college_user(ctx_hod_a, "fac_a2", "FacPass123", "faculty", "Faculty A2", db_url=self.db_url)
        self.assertIsNone(err1)
        self.assertIsNone(err2)
        ctx_fac_a1 = repo.auth_context_from_user_dict(fac_a1)
        ctx_fac_a2 = repo.auth_context_from_user_dict(fac_a2)

        cls_a1 = repo.create_class_group(ctx_hod_a, course_a, "5th Sem", "A", sess_a, "CSE-5A", db_url=self.db_url)
        cls_a2 = repo.create_class_group(ctx_hod_a, course_a, "5th Sem", "B", sess_a, "CSE-5B", db_url=self.db_url)
        subj_a1 = repo.create_subject(ctx_hod_a, course_a, "5th Sem", "Machine Learning", "CS501", db_url=self.db_url)
        subj_a2 = repo.create_subject(ctx_hod_a, course_a, "5th Sem", "Database Systems", "CS502", db_url=self.db_url)

        repo.assign_faculty(ctx_hod_a, fac_a1["user_id"], cls_a1, subj_a1, db_url=self.db_url)
        repo.assign_faculty(ctx_hod_a, fac_a2["user_id"], cls_a2, subj_a2, db_url=self.db_url)

        # 3. College B Admin sets up Dept, Course, Session, HOD -> HOD sets up Class, Subject, Faculty B1
        dept_b = repo.create_department(ctx_admin_b, "IT", db_url=self.db_url)
        course_b = repo.create_course(ctx_admin_b, dept_b, "BTech IT", db_url=self.db_url)
        sess_b = repo.create_academic_session(ctx_admin_b, "2026-27", db_url=self.db_url)
        hod_b, eh_b = repo.create_college_user(ctx_admin_b, "hod_b2", "HodPass123", "hod", "HOD B", department_id=dept_b, db_url=self.db_url)
        self.assertIsNone(eh_b)
        ctx_hod_b = repo.auth_context_from_user_dict(hod_b)

        fac_b1, errb = repo.create_college_user(ctx_hod_b, "fac_b1", "FacPass123", "faculty", "Faculty B1", db_url=self.db_url)
        self.assertIsNone(errb)
        ctx_fac_b1 = repo.auth_context_from_user_dict(fac_b1)

        cls_b1 = repo.create_class_group(ctx_hod_b, course_b, "5th Sem", "A", sess_b, "IT-5A", db_url=self.db_url)
        subj_b1 = repo.create_subject(ctx_hod_b, course_b, "5th Sem", "Operating Systems", "IT501", db_url=self.db_url)
        repo.assign_faculty(ctx_hod_b, fac_b1["user_id"], cls_b1, subj_b1, db_url=self.db_url)

        # 4. Cross-college assignment must fail!
        with self.assertRaises(PermissionError):
            repo.assign_faculty(ctx_hod_a, fac_b1["user_id"], cls_a1, subj_a1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.assign_faculty(ctx_hod_a, fac_a1["user_id"], cls_b1, subj_b1, db_url=self.db_url)

        # 5. Uploads per assigned class
        up_a1 = repo.save_uploaded_class_records(
            ctx_fac_a1, "a1.csv", "CSE-5A", "Machine Learning", "5th Sem",
            self._sample_cleaned_df(["A101", "A102", "A103"], high=True),
            class_id=cls_a1, subject_id=subj_a1, db_url=self.db_url,
        )
        up_a2 = repo.save_uploaded_class_records(
            ctx_fac_a2, "a2.csv", "CSE-5B", "Database Systems", "5th Sem",
            self._sample_cleaned_df(["A201", "A202"], high=False),
            class_id=cls_a2, subject_id=subj_a2, db_url=self.db_url,
        )
        up_b1 = repo.save_uploaded_class_records(
            ctx_fac_b1, "b1.csv", "IT-5A", "Operating Systems", "5th Sem",
            self._sample_cleaned_df(["B101", "B102", "B103", "B104"], high=True),
            class_id=cls_b1, subject_id=subj_b1, db_url=self.db_url,
        )

        # 6. Verify strict college & assignment scoping
        self.assertEqual(len(repo.get_academic_records_df(ctx_admin_a, db_url=self.db_url)), 5)
        self.assertEqual(len(repo.get_academic_records_df(ctx_admin_b, db_url=self.db_url)), 4)
        self.assertEqual(len(repo.get_academic_records_df(ctx_fac_a1, db_url=self.db_url)), 3)
        self.assertEqual(len(repo.get_academic_records_df(ctx_fac_a2, db_url=self.db_url)), 2)
        self.assertEqual(len(repo.get_academic_records_df(ctx_fac_b1, db_url=self.db_url)), 4)

        # Cross-college ID access blocked
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(ctx_admin_a, upload_id=up_b1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(ctx_fac_b1, upload_id=up_a1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.delete_upload(ctx_admin_b, up_a1, db_url=self.db_url)

        # Unassigned class access within SAME college blocked for Faculty
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(ctx_fac_a1, upload_id=up_a2, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.save_uploaded_class_records(
                ctx_fac_a1, "rogue.csv", "CSE-5B", "Database Systems", "5th Sem",
                self._sample_cleaned_df(["X01"], high=True),
                class_id=cls_a2, subject_id=subj_a2, db_url=self.db_url,
            )

        # 7. Spoofed frontend AuthContext blocked
        spoofed_college = AuthContext(
            user_id=ctx_admin_a.user_id,
            username=ctx_admin_a.username,
            role="college_admin",
            college_id=col_b["college_id"],
        )
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(spoofed_college, db_url=self.db_url)

        spoofed_role = AuthContext(
            user_id=ctx_fac_a1.user_id,
            username=ctx_fac_a1.username,
            role="super_admin",
            college_id=None,
        )
        with self.assertRaises(PermissionError):
            repo.list_colleges(spoofed_role, db_url=self.db_url)

        # 8. Account deactivation (by HOD) and College deactivation checks
        ok_deact, _ = repo.update_user_status(ctx_hod_a, fac_a2["user_id"], "inactive", db_url=self.db_url)
        self.assertTrue(ok_deact)
        u_res, u_err = repo.authenticate_user("fac_a2", "FacPass123", db_url=self.db_url)
        self.assertIsNone(u_res)
        self.assertIn("deactivated", u_err.lower())
        with self.assertRaises(PermissionError):
            repo.get_uploads_df(ctx_fac_a2, db_url=self.db_url)

        repo.update_college_status(self.super_ctx, col_b["college_id"], "inactive", db_url=self.db_url)
        b_res, b_err = repo.authenticate_user("admin_b", "BetaAdmin123", db_url=self.db_url)
        self.assertIsNone(b_res)
        self.assertIn("inactive", b_err.lower())

        # 9. Predictions isolation & Super Admin summary check
        # (5 batch predictions from A1+A2 + 1 simulator prediction = 6 in A; 4 batch predictions in B)
        repo.insert_prediction(
            ctx_fac_a1, "A101", 88.0, 22.0, 34.0, 8.5, 42.0, 82.0, 82.0, 82.0,
            "Good", "Good", 91.0, "High performance", db_url=self.db_url,
        )
        preds_a = repo.get_predictions_df(ctx_admin_a, db_url=self.db_url)
        self.assertEqual(len(preds_a), 6)
        self.assertTrue((preds_a["college_id"] == col_a["college_id"]).all())

        # Re-activate B briefly to check it sees ONLY its own 4 predictions (0 from A)
        repo.update_college_status(self.super_ctx, col_b["college_id"], "active", db_url=self.db_url)
        preds_b = repo.get_predictions_df(ctx_admin_b, db_url=self.db_url)
        self.assertEqual(len(preds_b), 4)
        self.assertTrue((preds_b["college_id"] == col_b["college_id"]).all())

        summary = repo.get_platform_summary(self.super_ctx, db_url=self.db_url)
        self.assertEqual(summary["total_colleges"], 2)
        self.assertEqual(summary["total_faculty"], 3)
        self.assertEqual(summary["total_students"], 9)
        self.assertEqual(summary["total_uploads"], 3)
        self.assertEqual(summary["total_predictions"], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
