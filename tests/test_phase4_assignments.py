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


class TestPhase4Assignments(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p4_")
        self.db_path = os.path.join(self.tmp_dir, "phase4_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa4", "SuperPass44", "Super Admin 4", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa)
        c1 = repo.create_college(self.sa_ctx, "Institute A", "INSTA", db_url=self.db_url)
        c2 = repo.create_college(self.sa_ctx, "Institute B", "INSTB", db_url=self.db_url)
        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, c1["college_id"], "adm_a4", "PassA44", "Admin A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, c2["college_id"], "adm_b4", "PassB44", "Admin B", db_url=self.db_url)
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_academic_hierarchy_listings_and_revoke(self):
        py_compile.compile(os.path.join(ROOT_DIR, "app.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "ui", "college_admin_views.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "backend", "repositories.py"), doraise=True)

        dept_id = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        course_id = repo.create_course(self.adm_a, dept_id, "B.Tech CSE", db_url=self.db_url)
        sess_id = repo.create_academic_session(self.adm_a, "2026-27", "2026-07-01", "2027-06-30", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a4", "PassHod4", "hod", "HOD CSE", department_id=dept_id, db_url=self.db_url)
        ctx_hod_a = repo.auth_context_from_user_dict(hod_a)

        fac_a1, _ = repo.create_college_user(ctx_hod_a, "faca1_4", "PassFac1", "faculty", "Prof One", db_url=self.db_url)
        fac_a2, _ = repo.create_college_user(ctx_hod_a, "faca2_4", "PassFac2", "faculty", "Prof Two", db_url=self.db_url)
        ctx_f1 = repo.auth_context_from_user_dict(fac_a1)
        ctx_f2 = repo.auth_context_from_user_dict(fac_a2)

        cls1 = repo.create_class_group(ctx_hod_a, course_id, "5th", "A", sess_id, "CSE-5A", db_url=self.db_url)
        cls2 = repo.create_class_group(ctx_hod_a, course_id, "5th", "B", sess_id, "CSE-5B", db_url=self.db_url)
        sub1 = repo.create_subject(ctx_hod_a, course_id, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        sub2 = repo.create_subject(ctx_hod_a, course_id, "5th", "Cloud Computing", "CS502", db_url=self.db_url)

        self.assertEqual(len(repo.list_departments_df(self.adm_a, db_url=self.db_url)), 1)
        self.assertEqual(len(repo.list_courses_df(self.adm_a, db_url=self.db_url)), 1)
        self.assertEqual(len(repo.list_academic_sessions_df(self.adm_a, db_url=self.db_url)), 1)
        self.assertEqual(len(repo.list_class_groups_df(self.adm_a, db_url=self.db_url)), 2)
        self.assertEqual(len(repo.list_subjects_df(self.adm_a, db_url=self.db_url)), 2)

        # College B Admin sees 0 of College A's academic structure
        self.assertTrue(repo.list_departments_df(self.adm_b, db_url=self.db_url).empty)
        self.assertTrue(repo.list_class_groups_df(self.adm_b, db_url=self.db_url).empty)

        asg1 = repo.assign_faculty(ctx_hod_a, fac_a1["user_id"], cls1, sub1, db_url=self.db_url)
        _ = repo.assign_faculty(ctx_hod_a, fac_a2["user_id"], cls2, sub2, db_url=self.db_url)

        # Faculty 1 sees only assignment 1 with full session/course/dept hierarchy
        f1_df = repo.list_accessible_assignments_df(ctx_f1, db_url=self.db_url)
        self.assertEqual(len(f1_df), 1)
        self.assertEqual(f1_df.iloc[0]["class_name"], "CSE-5A")
        self.assertEqual(f1_df.iloc[0]["subject_name"], "Machine Learning")
        self.assertEqual(f1_df.iloc[0]["session_name"], "2026-27")
        self.assertEqual(f1_df.iloc[0]["course_name"], "B.Tech CSE")

        # Inactive faculty cannot be assigned
        repo.update_user_status(ctx_hod_a, fac_a2["user_id"], "inactive", db_url=self.db_url)
        with self.assertRaises(ValueError):
            repo.assign_faculty(ctx_hod_a, fac_a2["user_id"], cls1, sub1, db_url=self.db_url)

        # Cross-college & Principal operational revoke blocked
        dept_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b4", "PassHod4", "hod", "HOD IT", department_id=dept_b, db_url=self.db_url)
        ctx_hod_b = repo.auth_context_from_user_dict(hod_b)
        with self.assertRaises(PermissionError):
            repo.revoke_faculty_assignment(ctx_hod_b, asg1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.revoke_faculty_assignment(self.adm_a, asg1, db_url=self.db_url)

        # College A HOD revokes assignment -> Faculty 1 now sees 0 assignments
        self.assertTrue(repo.revoke_faculty_assignment(ctx_hod_a, asg1, db_url=self.db_url))
        self.assertTrue(repo.list_accessible_assignments_df(ctx_f1, db_url=self.db_url).empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
