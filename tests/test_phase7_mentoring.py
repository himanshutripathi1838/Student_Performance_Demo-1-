import os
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
from backend import upload_validator
from backend.migrations import run_migrations
from backend.security import AuthContext, anonymize_student_code
import ml_engine


class TestPhase7Mentoring(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p7_ment_")
        self.db_path = os.path.join(self.tmpdir, "phase7_ment.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa7m", "SuperPass77", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        col_a = repo.create_college(self.sa_ctx, "Mentoring College A", "MCA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "Mentoring College B", "MCB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a7", "Pass@123", "Adm A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b7", "Pass@123", "Adm B", db_url=self.db_url)
        )

        dept = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm_a, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a7m", "Pass@123", "hod", "HOD A", department_id=dept, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a)

        dept_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b7m", "Pass@123", "hod", "HOD B", department_id=dept_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b)

        f1, _ = repo.create_college_user(self.hod_a, "fac_a1", "Pass@123", "faculty", "Prof. Meera", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_a, "fac_a2", "Pass@123", "faculty", "Prof. Karan", db_url=self.db_url)
        fb, _ = repo.create_college_user(self.hod_b, "fac_b1", "Pass@123", "faculty", "Prof. Other", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f1)
        self.fac_a2 = repo.auth_context_from_user_dict(f2)
        self.fac_b1 = repo.auth_context_from_user_dict(fb)

        self.cls1 = repo.create_class_group(self.hod_a, crs, "Sem 4", "A", sess, "CS-4A", db_url=self.db_url)
        self.sub1 = repo.create_subject(self.hod_a, crs, "Sem 4", "Theory of Computation", "CS402", db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls1, self.sub1, db_url=self.db_url)

        df = pd.DataFrame([
            {"Student_ID": "TOC-101", "Attendance": 90.0, "Internal_1": 25.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0},
            {"Student_ID": "TOC-102", "Attendance": 52.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0},
        ])
        cmap = upload_validator.detect_column_mapping(df.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            df, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a1, expected_college_id=self.col_a,
            expected_class_id=self.cls1, expected_subject_id=self.sub1, db_url=self.db_url,
        )
        self.up1 = repo.save_uploaded_class_records(
            self.fac_a1, "toc.csv", "CS-4A", "Theory of Computation", "Sem 4",
            vr["valid_df"], class_id=self.cls1, subject_id=self.sub1, db_url=self.db_url,
        )
        self.anon_102 = anonymize_student_code("TOC-102")

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_closed_loop_mentoring_lifecycle_and_progress_comparison(self):
        # 1. Review queue flags TOC-102 as At Risk without an active plan initially
        ws0 = repo.get_mentoring_workspace_data(self.fac_a1, db_url=self.db_url)
        rev = ws0["review_queue_df"]
        self.assertEqual(len(rev), 1)
        self.assertEqual(rev.iloc[0]["student_id"], self.anon_102)
        self.assertFalse(bool(rev.iloc[0]["has_active_plan"]))

        # 2. Create rich mentoring plan
        plan_id = repo.create_mentoring_plan(
            self.fac_a1,
            student_code=self.anon_102,
            class_id=self.cls1,
            subject_id=self.sub1,
            action_plan="Schedule 2 remedial tutorials and daily attendance check",
            reason_for_intervention="Low attendance (<60%) and weak Internal 1/2",
            suggested_support="Increase attendance to >=75% and complete extra tutorial sheet",
            action_taken="Initial 1-on-1 counseling held",
            follow_up_date="2026-03-15",
            status="Open",
            upload_id=self.up1,
            db_url=self.db_url,
        )

        ws1 = repo.get_mentoring_workspace_data(self.fac_a1, db_url=self.db_url)
        self.assertEqual(ws1["summary"]["open_count"], 1)
        self.assertTrue(bool(ws1["review_queue_df"].iloc[0]["has_active_plan"]))

        # 3. Improve student's attendance & marks, then update mentoring outcome to Completed
        repo.record_bulk_attendance(
            self.fac_a1, self.up1, "2026-03-10",
            [(self.anon_102, "Present")], ml_engine.classify_student_record, db_url=self.db_url,
        )
        repo.update_student_marks(
            self.fac_a1, self.up1, self.anon_102,
            20.0, 28.0, 8.0, 36.0, 0.0, ml_engine.classify_student_record, db_url=self.db_url,
        )

        upd = repo.update_mentoring_plan(
            self.fac_a1,
            plan_id,
            status="Completed",
            action_taken="Conducted 2 tutorials & attendance follow-ups",
            follow_up_date="2026-03-20",
            follow_up_outcome="Student improved test performance and attendance",
            db_url=self.db_url,
        )
        self.assertEqual(upd["status"], "Completed")
        self.assertGreater(upd["overall_delta"], 0.0)
        self.assertGreater(upd["attendance_delta"], 0.0)

        ws2 = repo.get_mentoring_workspace_data(self.fac_a1, status_filter="Completed", db_url=self.db_url)
        self.assertEqual(ws2["summary"]["completed_count"], 1)
        self.assertEqual(ws2["summary"]["improved_count"], 1)
        self.assertEqual(ws2["interventions_df"].iloc[0]["follow_up_outcome"], "Student improved test performance and attendance")

        # 4. Security isolation: other faculty or college B cannot view or modify plan_id
        with self.assertRaises(PermissionError):
            repo.update_mentoring_plan(self.fac_a2, plan_id, status="Completed", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_mentoring_plan(self.fac_b1, plan_id, status="Completed", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_mentoring_plan(
                self.fac_a2, self.anon_102, self.cls1, self.sub1, "Unauthorized plan", db_url=self.db_url
            )

    def test_incremental_migration_on_older_interventions_table(self):
        # Verify run_migrations cleanly alters a pre-Phase-7 interventions table without data loss
        pre_path = os.path.join(self.tmpdir, "pre_p7.db")
        pre_url = f"sqlite:///{pre_path.replace(os.sep, '/')}"
        con = sqlite3.connect(pre_path)
        con.execute("CREATE TABLE colleges (college_id INTEGER PRIMARY KEY, college_name TEXT, college_code TEXT, email TEXT, address TEXT, status TEXT, created_at TEXT)")
        con.execute("CREATE TABLE interventions (id INTEGER PRIMARY KEY AUTOINCREMENT, college_id INTEGER NOT NULL, dataset_id INTEGER, student_id TEXT NOT NULL, subject TEXT NOT NULL, faculty_name TEXT NOT NULL, faculty_id INTEGER, action_plan TEXT NOT NULL, status TEXT NOT NULL, baseline_overall REAL NOT NULL, latest_overall REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
        con.execute("INSERT INTO colleges VALUES (1, 'Legacy Col', 'LEG', NULL, NULL, 'active', '2026-01-01')")
        con.execute("INSERT INTO interventions (college_id, dataset_id, student_id, subject, faculty_name, faculty_id, action_plan, status, baseline_overall, latest_overall, created_at, updated_at) VALUES (1, NULL, 'S-001', 'Math', 'Prof', NULL, 'Tutor', 'Pending', 40.0, 45.0, '2026-01-01', '2026-01-02')")
        con.commit()
        con.close()

        run_migrations(pre_url)
        con2 = sqlite3.connect(pre_path)
        cols = {r[1] for r in con2.execute("PRAGMA table_info(interventions)").fetchall()}
        count = con2.execute("SELECT COUNT(*) FROM interventions").fetchone()[0]
        con2.close()
        self.assertIn("reason_for_intervention", cols)
        self.assertIn("follow_up_outcome", cols)
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
