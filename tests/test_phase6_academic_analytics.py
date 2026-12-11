import os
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
from backend import upload_validator
from backend.migrations import run_migrations
from backend.security import AuthContext
import ml_engine


class TestPhase6AcademicAnalytics(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p6_ana_")
        self.db_path = os.path.join(self.tmpdir, "phase6_ana.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa6a", "SuperPass66", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        col_a = repo.create_college(self.sa_ctx, "Analytics College A", "ACA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "Analytics College B", "ACB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a6", "Pass@123", "Adm A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b6", "Pass@123", "Adm B", db_url=self.db_url)
        )

        # College A hierarchy across 2 sessions & 2 courses/semesters
        dept_cs = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        crs_btech = repo.create_course(self.adm_a, dept_cs, "B.Tech CSE", db_url=self.db_url)
        crs_mtech = repo.create_course(self.adm_a, dept_cs, "M.Tech AI", db_url=self.db_url)
        s_25 = repo.create_academic_session(self.adm_a, "2025-26", db_url=self.db_url)
        s_26 = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a6", "Pass@123", "hod", "HOD A", department_id=dept_cs, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a)

        d_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        c_b = repo.create_course(self.adm_b, d_b, "B.Tech IT", db_url=self.db_url)
        s_b = repo.create_academic_session(self.adm_b, "2026-27", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b6", "Pass@123", "hod", "HOD B", department_id=d_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b)

        f1, _ = repo.create_college_user(self.hod_a, "fac_a1", "Pass@123", "faculty", "Fac A1", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_a, "fac_a2", "Pass@123", "faculty", "Fac A2", db_url=self.db_url)
        fb, _ = repo.create_college_user(self.hod_b, "fac_b1", "Pass@123", "faculty", "Fac B1", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f1)
        self.fac_a2 = repo.auth_context_from_user_dict(f2)
        self.fac_b1 = repo.auth_context_from_user_dict(fb)

        self.cls_ug = repo.create_class_group(self.hod_a, crs_btech, "Sem 3", "A", s_25, "UG-3A", db_url=self.db_url)
        self.cls_pg = repo.create_class_group(self.hod_a, crs_mtech, "Sem 5", "A", s_26, "PG-5A", db_url=self.db_url)
        self.cls_unassigned = repo.create_class_group(self.hod_a, crs_btech, "Sem 7", "B", s_26, "UG-7B", db_url=self.db_url)

        self.sub_ds = repo.create_subject(self.hod_a, crs_btech, "Sem 3", "Data Structures", "CS301", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_a, crs_mtech, "Sem 5", "Deep Learning", "AI501", db_url=self.db_url)
        self.sub_sec = repo.create_subject(self.hod_a, crs_btech, "Sem 7", "Cyber Security", "CS701", db_url=self.db_url)

        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls_ug, self.sub_ds, db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls_pg, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a2.user_id, self.cls_unassigned, self.sub_sec, db_url=self.db_url)

        # College B assignment
        cls_b = repo.create_class_group(self.hod_b, c_b, "Sem 3", "A", s_b, "IT-3A", db_url=self.db_url)
        sub_b = repo.create_subject(self.hod_b, c_b, "Sem 3", "Web Tech", "IT301", db_url=self.db_url)
        repo.assign_faculty(self.hod_b, self.fac_b1.user_id, cls_b, sub_b, db_url=self.db_url)

        def _up(fac_ctx, cid, cls_id, sub_id, fname, cname, sname, sem, rows, replace=False):
            df = pd.DataFrame(rows)
            cmap = upload_validator.detect_column_mapping(df.columns.tolist())
            vr = upload_validator.validate_and_prepare_records(
                df, cmap, ml_engine.classify_student_record,
                auth_ctx=fac_ctx, expected_college_id=cid,
                expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
            )
            self.assertTrue(vr["is_valid"], vr.get("errors"))
            return repo.save_uploaded_class_records(
                fac_ctx, fname, cname, sname, sem, vr["valid_df"],
                replace_existing=replace, class_id=cls_id, subject_id=sub_id, db_url=self.db_url,
            )

        # Two chronological uploads for UG-3A (to verify progress trends + latest deduplication)
        _up(self.fac_a1, self.col_a, self.cls_ug, self.sub_ds, "ug1.csv", "UG-3A", "Data Structures", "Sem 3", [
            {"Student_ID": "UG01", "Attendance": 80.0, "Internal_1": 20.0, "Internal_2": 30.0, "Assignment": 8.0, "Practical": 40.0},
            {"Student_ID": "UG02", "Attendance": 52.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0},
        ])
        _up(self.fac_a1, self.col_a, self.cls_ug, self.sub_ds, "ug2.csv", "UG-3A", "Data Structures", "Sem 3", [
            {"Student_ID": "UG01", "Attendance": 90.0, "Internal_1": 24.0, "Internal_2": 34.0, "Assignment": 9.0, "Practical": 44.0},
            {"Student_ID": "UG02", "Attendance": 68.0, "Internal_1": 16.0, "Internal_2": 24.0, "Assignment": 7.0, "Practical": 32.0},
        ])

        # PG-5A upload
        _up(self.fac_a1, self.col_a, self.cls_pg, self.sub_ml, "pg1.csv", "PG-5A", "Deep Learning", "Sem 5", [
            {"Student_ID": "PG01", "Attendance": 92.0, "Internal_1": 26.0, "Internal_2": 38.0, "Assignment": 9.0, "Practical": 46.0},
        ])

        # Unassigned fac_a2 and College B uploads (must NEVER appear for fac_a1)
        _up(self.fac_a2, self.col_a, self.cls_unassigned, self.sub_sec, "sec1.csv", "UG-7B", "Cyber Security", "Sem 7", [
            {"Student_ID": "SEC01", "Attendance": 40.0, "Internal_1": 8.0, "Internal_2": 10.0, "Assignment": 3.0, "Practical": 15.0},
        ])
        _up(self.fac_b1, self.col_b, cls_b, sub_b, "it1.csv", "IT-3A", "Web Tech", "Sem 3", [
            {"Student_ID": "IT01", "Attendance": 95.0, "Internal_1": 27.0, "Internal_2": 39.0, "Assignment": 10.0, "Practical": 48.0},
        ])

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_cascading_filters_progress_trends_and_deduplication(self):
        full = repo.get_faculty_academic_analytics_data(self.fac_a1, db_url=self.db_url)
        opts = full["filter_options"]
        self.assertEqual(set(opts["sessions"]), {"All Sessions", "2026-27", "2025-26"})
        self.assertEqual(set(opts["courses"]), {"All Courses", "B.Tech CSE", "M.Tech AI"})
        self.assertEqual(set(opts["semesters"]), {"All Semesters", "Sem 3", "Sem 5"})
        self.assertEqual(set(opts["classes"]), {"All Classes", "UG-3A", "PG-5A"})
        self.assertEqual(set(opts["subjects"]), {"All Subjects", "Data Structures", "Deep Learning"})

        # Latest records deduplicated: 2 (UG-3A) + 1 (PG-5A) = 3; historical uploads: 4 + 1 = 5
        self.assertEqual(full["summary"]["total_records"], 3)
        self.assertEqual(len(full["history_records_df"]), 5)
        self.assertEqual(set(full["latest_records_df"]["subject"]), {"Data Structures", "Deep Learning"})

        # Narrow by Course + Semester + Class + Subject
        narrow = repo.get_faculty_academic_analytics_data(
            self.fac_a1,
            session_filter="2025-26",
            course_filter="B.Tech CSE",
            semester_filter="Sem 3",
            class_filter="UG-3A",
            subject_filter="Data Structures",
            db_url=self.db_url,
        )
        self.assertEqual(narrow["summary"]["total_records"], 2)
        self.assertEqual(len(narrow["history_records_df"]), 4)
        self.assertEqual(set(narrow["latest_records_df"]["class_name"]), {"UG-3A"})

    def test_multitenant_and_assignment_security_on_analytics(self):
        res_a1 = repo.get_faculty_academic_analytics_data(self.fac_a1, db_url=self.db_url)
        self.assertNotIn("Cyber Security", set(res_a1["latest_records_df"]["subject"]))
        self.assertNotIn("Web Tech", set(res_a1["latest_records_df"]["subject"]))

        res_b1 = repo.get_faculty_academic_analytics_data(self.fac_b1, db_url=self.db_url)
        self.assertEqual(res_b1["summary"]["total_records"], 1)
        self.assertEqual(set(res_b1["latest_records_df"]["subject"]), {"Web Tech"})

        with self.assertRaises(PermissionError):
            repo.get_faculty_academic_analytics_data(self.sa_ctx, db_url=self.db_url)

        spoofed = AuthContext(
            user_id=self.fac_a1.user_id, username="fac_a1", role="faculty", college_id=self.col_b, name="Spoof"
        )
        with self.assertRaises(PermissionError):
            repo.get_faculty_academic_analytics_data(spoofed, db_url=self.db_url)


if __name__ == "__main__":
    unittest.main()
