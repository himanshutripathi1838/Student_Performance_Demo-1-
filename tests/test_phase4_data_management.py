import io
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
from backend import ml_pipeline
from backend import repositories as repo
from backend import upload_validator
from backend.migrations import run_migrations
from backend.models import Prediction, TrainingHistory
from backend.security import anonymize_student_code
import ml_engine


class TestPhase4DataManagement(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p4_dm_")
        self.db_path = os.path.join(self.tmpdir, "phase4_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa4", "SuperPass44", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)
        col_a = repo.create_college(self.sa_ctx, "College A", "COLA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "College B", "COLB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a", "Pass@123", "Adm A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b", "Pass@123", "Adm B", db_url=self.db_url)
        )
        dept = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm_a, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a4d", "Pass@123", "hod", "HOD A", department_id=dept, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a)

        dept_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b4d", "Pass@123", "hod", "HOD B", department_id=dept_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b)

        f1, _ = repo.create_college_user(self.hod_a, "fac_a1", "Pass@123", "faculty", "Fac A1", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_a, "fac_a2", "Pass@123", "faculty", "Fac A2", db_url=self.db_url)
        fb, _ = repo.create_college_user(self.hod_b, "fac_b1", "Pass@123", "faculty", "Fac B1", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f1)
        self.fac_a2 = repo.auth_context_from_user_dict(f2)
        self.fac_b1 = repo.auth_context_from_user_dict(fb)

        self.cls1 = repo.create_class_group(self.hod_a, crs, "Sem 4", "A", sess, "CS-4A", db_url=self.db_url)
        self.sub1 = repo.create_subject(self.hod_a, crs, "Sem 4", "Operating Systems", "CS401", db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls1, self.sub1, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_separated_save_and_generate_predictions_no_auto_training(self):
        raw = pd.DataFrame([
            {"Student_ID": "OS-101", "Attendance": 90.0, "Internal_1": 25.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 44.0, "Previous_Performance": 80.0, "Previous_Backlogs": 0},
            {"Student_ID": "OS-102", "Attendance": 54.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0, "Previous_Performance": 45.0, "Previous_Backlogs": 2},
        ])
        cmap = upload_validator.detect_column_mapping(raw.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            raw, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a1, expected_college_id=self.col_a,
            expected_class_id=self.cls1, expected_subject_id=self.sub1, db_url=self.db_url,
        )
        self.assertTrue(vr["is_valid"])

        # Step 1: Save academic data ONLY (generate_predictions=False)
        up_id = repo.save_uploaded_class_records(
            self.fac_a1, "os_sem4.csv", "CS-4A", "Operating Systems", "Sem 4",
            vr["valid_df"], class_id=self.cls1, subject_id=self.sub1,
            generate_predictions=False, db_url=self.db_url,
        )

        # Must NOT auto-write predictions or trigger supervised ML training
        with backend_db.get_session(self.db_url) as s:
            self.assertEqual(s.query(Prediction).count(), 0)
            self.assertEqual(s.query(TrainingHistory).count(), 0)

        hist_before = repo.get_faculty_upload_history_df(self.fac_a1, db_url=self.db_url)
        self.assertEqual(hist_before.iloc[0]["prediction_status"], "Not Generated")

        # Step 2: Generate predictions explicitly
        pred_res = repo.generate_predictions_for_upload(
            self.fac_a1, up_id, ml_pipeline.apply_active_model_or_policy, db_url=self.db_url
        )
        self.assertEqual(pred_res["count"], 2)

        with backend_db.get_session(self.db_url) as s:
            self.assertEqual(s.query(Prediction).count(), 2)
            self.assertEqual(s.query(TrainingHistory).count(), 0)

        hist_after = repo.get_faculty_upload_history_df(self.fac_a1, db_url=self.db_url)
        self.assertEqual(hist_after.iloc[0]["prediction_status"], "Generated")
        self.assertEqual(int(hist_after.iloc[0]["prediction_count"]), 2)

        # Security: unassigned faculty or cross-college faculty cannot generate predictions on up_id
        with self.assertRaises(PermissionError):
            repo.generate_predictions_for_upload(
                self.fac_a2, up_id, ml_pipeline.apply_active_model_or_policy, db_url=self.db_url
            )
        with self.assertRaises(PermissionError):
            repo.generate_predictions_for_upload(
                self.fac_b1, up_id, ml_pipeline.apply_active_model_or_policy, db_url=self.db_url
            )

    def test_attendance_import_validation_and_templates(self):
        # Verify new attendance template bytes parse cleanly
        att_csv = pd.read_csv(io.BytesIO(upload_validator.get_attendance_template_bytes("csv")))
        self.assertIn("Student_ID", att_csv.columns)
        self.assertEqual(len(att_csv), 3)

        raw = pd.DataFrame([
            {"Student_ID": "OS-201", "Attendance": 80.0, "Internal_1": 22.0, "Internal_2": 32.0, "Assignment": 8.0, "Practical": 40.0},
            {"Student_ID": "OS-202", "Attendance": 70.0, "Internal_1": 20.0, "Internal_2": 30.0, "Assignment": 7.0, "Practical": 35.0},
        ])
        cmap = upload_validator.detect_column_mapping(raw.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            raw, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a1, expected_college_id=self.col_a,
            expected_class_id=self.cls1, expected_subject_id=self.sub1, db_url=self.db_url,
        )
        up_id = repo.save_uploaded_class_records(
            self.fac_a1, "os_att.csv", "CS-4A", "Operating Systems", "Sem 4",
            vr["valid_df"], class_id=self.cls1, subject_id=self.sub1,
            generate_predictions=False, db_url=self.db_url,
        )

        # Import mixed valid + invalid attendance sheet
        imp_df = pd.DataFrame([
            {"Student_ID": "OS-201", "Attendance": 88.0},
            {"Student_ID": "OS-202", "Status": "Absent"},
            {"Student_ID": "OS-202", "Attendance": 145.0},  # Invalid range
            {"Student_ID": "UNKNOWN-99", "Attendance": 90.0},  # Not in class
        ])
        res = repo.import_bulk_attendance_sheet(
            self.fac_a1, up_id, "2026-03-05", imp_df, ml_engine.classify_student_record, db_url=self.db_url
        )
        self.assertEqual(res["updated"], 2)
        self.assertEqual(res["failed"], 2)
        self.assertEqual(len(res["errors_df"]), 2)

        recs = repo.get_academic_records_df(self.fac_a1, upload_id=up_id, db_url=self.db_url)
        att_201 = float(recs[recs["student_id"] == anonymize_student_code("OS-201")].iloc[0]["attendance"])
        self.assertAlmostEqual(att_201, 88.0)

        with self.assertRaises(PermissionError):
            repo.import_bulk_attendance_sheet(
                self.fac_b1, up_id, "2026-03-05", imp_df, ml_engine.classify_student_record, db_url=self.db_url
            )


if __name__ == "__main__":
    unittest.main()
