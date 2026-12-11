import io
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
from backend import upload_validator
from backend.migrations import run_migrations
import ml_engine


class TestPhase5Validation(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p5_")
        self.db_path = os.path.join(self.tmp_dir, "phase5_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa5", "SuperPass55", "SA 5", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa)
        col = repo.create_college(self.sa_ctx, "Validation College", "VALC", db_url=self.db_url)
        self.cid = col["college_id"]
        self.adm = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.cid, "adm5", "PassAdm55", "Adm 5", db_url=self.db_url)
        )
        dept = repo.create_department(self.adm, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm, "2026-27", db_url=self.db_url)
        hod, _ = repo.create_college_user(self.adm, "hod5", "PassHod55", "hod", "HOD 5", department_id=dept, db_url=self.db_url)
        self.hod = repo.auth_context_from_user_dict(hod)
        fac, _ = repo.create_college_user(self.hod, "fac5", "PassFac55", "faculty", "Fac 5", db_url=self.db_url)
        self.fac = repo.auth_context_from_user_dict(fac)

        self.cls1 = repo.create_class_group(self.hod, crs, "5th", "A", sess, "CSE-5A", db_url=self.db_url)
        self.cls2 = repo.create_class_group(self.hod, crs, "5th", "B", sess, "CSE-5B", db_url=self.db_url)
        self.sub1 = repo.create_subject(self.hod, crs, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.sub2 = repo.create_subject(self.hod, crs, "5th", "DBMS", "CS502", db_url=self.db_url)
        repo.assign_faculty(self.hod, fac["user_id"], self.cls1, self.sub1, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sample_templates_and_compile(self):
        py_compile.compile(os.path.join(ROOT_DIR, "backend", "upload_validator.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "ui", "upload_views.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "app.py"), doraise=True)

        csv_bytes = upload_validator.get_sample_template_bytes("csv")
        xlsx_bytes = upload_validator.get_sample_template_bytes("xlsx")
        df_csv = pd.read_csv(io.BytesIO(csv_bytes))
        df_xlsx = pd.read_excel(io.BytesIO(xlsx_bytes))
        self.assertEqual(len(df_csv), 3)
        self.assertEqual(len(df_xlsx), 3)

        col_map = upload_validator.detect_column_mapping(df_csv.columns.tolist())
        res = upload_validator.validate_and_prepare_records(
            df_csv,
            col_map,
            ml_engine.classify_student_record,
            auth_ctx=self.fac,
            expected_college_id=self.cid,
            expected_class_id=self.cls1,
            expected_subject_id=self.sub1,
            db_url=self.db_url,
        )
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["stats"]["valid_rows"], 3)
        self.assertEqual(res["stats"]["failed_rows"], 0)

    def test_all_validation_failure_categories(self):
        # 1. Missing required columns check
        bad_cols_df = pd.DataFrame([{"Student_ID": "STU01", "Attendance": 80}])
        bad_map = upload_validator.detect_column_mapping(bad_cols_df.columns.tolist())
        res_missing_cols = upload_validator.validate_and_prepare_records(
            bad_cols_df, bad_map, ml_engine.classify_student_record, db_url=self.db_url
        )
        self.assertFalse(res_missing_cols["is_valid"])
        self.assertGreaterEqual(len(res_missing_cols["missing_required_columns"]), 4)

        # 2. Row-level failures across all rules without silent discard
        dirty_df = pd.DataFrame([
            # Valid baseline row (row 2)
            {"Student_ID": "STU-101", "Attendance": 85, "Internal_1": 24, "Internal_2": 36, "Assignment": 9, "Practical": 45, "Previous_Performance": 78, "Previous_Backlogs": 0, "Class": "CSE-5A", "Subject": "CS501", "College": "VALC"},
            # Missing value & out-of-range attendance (row 3)
            {"Student_ID": "STU-102", "Attendance": 115, "Internal_1": None, "Internal_2": 20, "Assignment": 7, "Practical": 30, "Previous_Performance": 60, "Previous_Backlogs": 0, "Class": "CSE-5A", "Subject": "CS501", "College": "VALC"},
            # Bad data types & invalid marks & fractional backlogs (row 4)
            {"Student_ID": "STU-103", "Attendance": "N/A", "Internal_1": 35, "Internal_2": -5, "Assignment": 12, "Practical": 30, "Previous_Performance": 55, "Previous_Backlogs": 1.5, "Class": "CSE-5A", "Subject": "CS501", "College": "VALC"},
            # Duplicate Student ID (row 5)
            {"Student_ID": "STU-101", "Attendance": 80, "Internal_1": 20, "Internal_2": 30, "Assignment": 8, "Practical": 40, "Previous_Performance": 70, "Previous_Backlogs": 0, "Class": "CSE-5A", "Subject": "CS501", "College": "VALC"},
            # Invalid Student ID & wrong subject/class/college mapping (row 6)
            {"Student_ID": "!", "Attendance": 75, "Internal_1": 18, "Internal_2": 28, "Assignment": 8, "Practical": 35, "Previous_Performance": 65, "Previous_Backlogs": 0, "Class": "CSE-5B", "Subject": "CS502", "College": "OTHER"},
        ])
        col_map = upload_validator.detect_column_mapping(dirty_df.columns.tolist())
        res = upload_validator.validate_and_prepare_records(
            dirty_df,
            col_map,
            ml_engine.classify_student_record,
            auth_ctx=self.fac,
            expected_college_id=self.cid,
            expected_class_id=self.cls1,
            expected_subject_id=self.sub1,
            db_url=self.db_url,
        )
        self.assertFalse(res["is_valid"])
        self.assertEqual(res["stats"]["total_rows"], 5)
        self.assertEqual(res["stats"]["valid_rows"], 1)
        self.assertEqual(res["stats"]["failed_rows"], 4)
        self.assertEqual(res["stats"]["duplicate_rows"], 1)

        issues = set(res["errors_df"]["issue_category"].tolist())
        self.assertIn("Missing Value", issues)
        self.assertIn("Attendance Out of Range", issues)
        self.assertIn("Incorrect Data Type", issues)
        self.assertIn("Invalid Marks", issues)
        self.assertIn("Duplicate Record", issues)
        self.assertIn("Invalid Student ID", issues)
        self.assertIn("Class Mapping Mismatch", issues)
        self.assertIn("Subject Mapping Mismatch", issues)
        self.assertIn("Unauthorized Record", issues)

        # 3. Uploading to unassigned class/subject triggers authorization error
        res_unauth = upload_validator.validate_and_prepare_records(
            upload_validator.generate_sample_template_df(),
            upload_validator.detect_column_mapping(upload_validator.CANONICAL_SAMPLE_COLUMNS),
            ml_engine.classify_student_record,
            auth_ctx=self.fac,
            expected_college_id=self.cid,
            expected_class_id=self.cls2,
            expected_subject_id=self.sub2,
            db_url=self.db_url,
        )
        self.assertFalse(res_unauth["is_valid"])
        self.assertTrue(len(res_unauth["authorization_errors"]) > 0)

        # 4. Log failed upload attempt persists validation_failed status cleanly
        up_fail_id = repo.record_failed_upload_attempt(
            self.fac, "dirty.csv", self.cls1, self.sub1, 5, "failed=4", db_url=self.db_url
        )
        self.assertGreater(up_fail_id, 0)
        # Must NOT pollute processed uploads listing
        self.assertTrue(repo.get_uploads_df(self.fac, db_url=self.db_url).empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
