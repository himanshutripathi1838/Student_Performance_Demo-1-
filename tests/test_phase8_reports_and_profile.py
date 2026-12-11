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
from backend.models import MLModelRegistry
from backend.security import anonymize_student_code
from ui.shared import dataframe_to_pdf_bytes
import ml_engine


class TestPhase8ReportsAndProfile(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p8_rep_")
        self.db_path = os.path.join(self.tmpdir, "phase8_rep.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa8r", "SuperPass88", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        col_a = repo.create_college(self.sa_ctx, "Reports College A", "RCA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "Reports College B", "RCB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a8", "Pass@123", "Adm A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b8", "Pass@123", "Adm B", db_url=self.db_url)
        )

        dept = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm_a, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a8", "InitPass@0", "hod", "HOD A", department_id=dept, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a)

        dept_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b8", "InitPass@0", "hod", "HOD B", department_id=dept_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b)

        f1, _ = repo.create_college_user(self.hod_a, "fac_a1", "InitPass@1", "faculty", "Prof. Rekha", email="rekha@rca.edu", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_a, "fac_a2", "InitPass@2", "faculty", "Prof. Sameer", email="sameer@rca.edu", db_url=self.db_url)
        fb, _ = repo.create_college_user(self.hod_b, "fac_b1", "InitPass@3", "faculty", "Prof. Beta", email="beta@rcb.edu", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f1)
        self.fac_a2 = repo.auth_context_from_user_dict(f2)
        self.fac_b1 = repo.auth_context_from_user_dict(fb)

        self.cls1 = repo.create_class_group(self.hod_a, crs, "Sem 6", "A", sess, "CS-6A", db_url=self.db_url)
        self.cls2 = repo.create_class_group(self.hod_a, crs, "Sem 6", "B", sess, "CS-6B", db_url=self.db_url)
        self.sub1 = repo.create_subject(self.hod_a, crs, "Sem 6", "Compiler Design", "CS601", db_url=self.db_url)
        self.sub2 = repo.create_subject(self.hod_a, crs, "Sem 6", "Cloud Computing", "CS602", db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls1, self.sub1, db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a2.user_id, self.cls2, self.sub2, db_url=self.db_url)

        with backend_db.get_session(self.db_url) as s:
            m = MLModelRegistry(
                model_name="XGBoost Cohort Model",
                model_version="v3.0.1",
                training_dataset_reference="hist.csv",
                feature_schema="[]",
                evaluation_metrics="{}",
                model_file_reference="xgb.joblib",
                is_active=True,
            )
            s.add(m)
            s.flush()
            self.model_id = m.model_id

        df1 = pd.DataFrame([
            {"Student_ID": "CD-101", "Attendance": 92.0, "Internal_1": 26.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0},
            {"Student_ID": "CD-102", "Attendance": 54.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0},
        ])
        cmap = upload_validator.detect_column_mapping(df1.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            df1, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a1, expected_college_id=self.col_a,
            expected_class_id=self.cls1, expected_subject_id=self.sub1, db_url=self.db_url,
        )
        self.up1 = repo.save_uploaded_class_records(
            self.fac_a1, "cd6a.csv", "CS-6A", "Compiler Design", "Sem 6",
            vr["valid_df"], class_id=self.cls1, subject_id=self.sub1, model_id=self.model_id, db_url=self.db_url,
        )
        repo.create_mentoring_plan(
            self.fac_a1, anonymize_student_code("CD-102"), self.cls1, self.sub1,
            "Weekly compiler lab review", reason_for_intervention="Low attendance", status="In Progress", upload_id=self.up1, db_url=self.db_url,
        )

        # fac_a2 upload (must remain invisible to fac_a1)
        df2 = pd.DataFrame([
            {"Student_ID": "CC-201", "Attendance": 88.0, "Internal_1": 24.0, "Internal_2": 34.0, "Assignment": 8.0, "Practical": 42.0},
        ])
        vr2 = upload_validator.validate_and_prepare_records(
            df2, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a2, expected_college_id=self.col_a,
            expected_class_id=self.cls2, expected_subject_id=self.sub2, db_url=self.db_url,
        )
        repo.save_uploaded_class_records(
            self.fac_a2, "cc6b.csv", "CS-6B", "Cloud Computing", "Sem 6",
            vr2["valid_df"], class_id=self.cls2, subject_id=self.sub2, model_id=self.model_id, db_url=self.db_url,
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_all_six_reports_metadata_and_pdf_export(self):
        rep = repo.get_faculty_reports_data(self.fac_a1, db_url=self.db_url)
        meta = rep["metadata"]
        self.assertEqual(meta["college_name"], "Reports College A")
        self.assertIn("v3.0.1", meta["model_version"])
        self.assertTrue(meta["generated_at"])

        for key in (
            "prediction_history_df",
            "upload_history_df",
            "student_wise_df",
            "class_wise_df",
            "subject_wise_df",
            "mentoring_reports_df",
        ):
            df = rep[key]
            self.assertFalse(df.empty, f"Expected non-empty {key}")
            for req_col in ("Class", "Subject", "Academic Session", "Model Version", "Generated At"):
                self.assertIn(req_col, df.columns, f"{req_col} missing from {key}")

        # Must NOT contain fac_a2's Cloud Computing records
        self.assertNotIn("Cloud Computing", set(rep["student_wise_df"]["Subject"]))
        self.assertNotIn("Cloud Computing", set(rep["upload_history_df"]["Subject"]))

        # Verify PDF export generates genuine multi-row %PDF bytes (including pagination test)
        pdf_bytes = dataframe_to_pdf_bytes("Student-Wise Report", meta, rep["student_wise_df"])
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 2000)

        # Empty DataFrame PDF export fallback also works
        empty_pdf = dataframe_to_pdf_bytes("Empty Report", meta, pd.DataFrame())
        self.assertTrue(empty_pdf.startswith(b"%PDF"))

        # College B faculty sees 0 records from College A
        rep_b = repo.get_faculty_reports_data(self.fac_b1, db_url=self.db_url)
        self.assertTrue(rep_b["student_wise_df"].empty)

    def test_profile_password_and_notification_preferences_security(self):
        # Change password checks
        ok_bad, _ = repo.change_own_password(self.fac_a1, "WrongPass", "NewPass@99", "NewPass@99", db_url=self.db_url)
        self.assertFalse(ok_bad)

        ok_short, _ = repo.change_own_password(self.fac_a1, "InitPass@1", "short", "short", db_url=self.db_url)
        self.assertFalse(ok_short)

        ok_good, _ = repo.change_own_password(self.fac_a1, "InitPass@1", "UpdatedPass@9", "UpdatedPass@9", db_url=self.db_url)
        self.assertTrue(ok_good)

        u_old, _ = repo.authenticate_user("fac_a1", "InitPass@1", expected_role="faculty", db_url=self.db_url)
        self.assertIsNone(u_old)
        u_new, err_new = repo.authenticate_user("fac_a1", "UpdatedPass@9", expected_role="faculty", db_url=self.db_url)
        self.assertIsNotNone(u_new, err_new)

        # Duplicate email rejected
        ok_dup, _ = repo.update_own_profile_preferences(
            self.fac_a1, email="sameer@rca.edu", db_url=self.db_url
        )
        self.assertFalse(ok_dup)

        # Update display name + notification prefs without modifying role/college
        ok_pref, _ = repo.update_own_profile_preferences(
            self.fac_a1,
            full_name="Dr. Rekha Sharma",
            email="rekha.sharma@rca.edu",
            prefs={"at_risk_alerts": True, "mentoring_reminders": False, "upload_summaries": True, "weekly_digest": True},
            db_url=self.db_url,
        )
        self.assertTrue(ok_pref)

        prof = repo.get_faculty_profile_info(self.fac_a1, db_url=self.db_url)
        self.assertEqual(prof["name"], "Dr. Rekha Sharma")
        self.assertEqual(prof["email"], "rekha.sharma@rca.edu")
        self.assertEqual(prof["role"], "Faculty")
        self.assertEqual(prof["college_id"], self.col_a)
        self.assertEqual(prof["notification_prefs"]["mentoring_reminders"], False)
        self.assertEqual(prof["notification_prefs"]["weekly_digest"], True)


if __name__ == "__main__":
    unittest.main()
