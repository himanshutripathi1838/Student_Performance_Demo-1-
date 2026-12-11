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
from backend import ml_pipeline
from backend import repositories as repo
from backend import upload_validator
from backend.migrations import run_migrations
import ml_engine
from ui import faculty_dashboard_views, hod_views, principal_views
from ui.shared import dataframe_to_excel_bytes, dataframe_to_pdf_bytes


class TestPhase4PrincipalPortal(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p4p_")
        self.db_path = os.path.join(self.tmp_dir, "phase4_principal.db")
        self.models_dir = os.path.join(self.tmp_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_navigation_sections_and_compilation(self):
        for rel in [
            "app.py",
            os.path.join("ui", "principal_views.py"),
            os.path.join("ui", "hod_views.py"),
            os.path.join("ui", "faculty_dashboard_views.py"),
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        self.assertEqual(
            principal_views.PRINCIPAL_SECTIONS,
            [
                "Executive Dashboard",
                "Department Management",
                "HOD Management",
                "Academic Configuration",
                "College Analytics",
                "AI & Predictive Insights",
                "Reports & Insights",
                "Audit & Activity Logs",
                "Settings",
            ],
        )
        self.assertEqual(
            hod_views.HOD_SECTIONS,
            [
                "Department Dashboard",
                "Faculty Management",
                "Class & Subjects",
                "Student Management",
                "Dept Analytics",
                "At-Risk Monitoring",
                "Department Reports",
            ],
        )
        self.assertEqual(len(faculty_dashboard_views.FACULTY_SECTIONS), 9)

    def test_end_to_end_sistecr_principal_hod_faculty_ml_workflow(self):
        # 1. Principal one-time setup for SISTec-R
        principal, err = repo.register_principal_account(
            "ayra_p", "PrincipalPass1!", "Ayra Singh", db_url=self.db_url
        )
        self.assertIsNone(err)
        p_ctx = repo.auth_context_from_user_dict(principal)

        # 2. Principal sets up Department, Course, Session -> creates HOD & Faculty
        dept_id = repo.create_department(p_ctx, "CSE-AIML", department_code="AIML", db_url=self.db_url)
        crs_id = repo.create_course(p_ctx, dept_id, "BTech CSE-AIML", db_url=self.db_url)
        sess_id = repo.create_academic_session(p_ctx, "2026-27", db_url=self.db_url)

        hod_u, h_err = repo.create_college_user(
            p_ctx, "hod_aiml", "HodPass1!", "hod", "Dr. HOD AIML", department_id=dept_id, db_url=self.db_url
        )
        self.assertIsNone(h_err)
        h_ctx = repo.auth_context_from_user_dict(hod_u)

        # 3. HOD creates Class & Subject, creates Faculty, assigns Faculty
        cls_id = repo.create_class_group(h_ctx, crs_id, "5th", "A", sess_id, "AIML-5A", db_url=self.db_url)
        sub_id = repo.create_subject(h_ctx, crs_id, "5th", "Machine Learning", "AL-501", db_url=self.db_url)
        fac_u, f_err = repo.create_college_user(
            h_ctx, "priyanka_f", "FacPass1!", "faculty", "Priyanka Saxena", department_id=dept_id, db_url=self.db_url
        )
        self.assertIsNone(f_err)
        f_ctx = repo.auth_context_from_user_dict(fac_u)
        repo.assign_faculty(h_ctx, fac_u["user_id"], cls_id, sub_id, db_url=self.db_url)

        # 4. Assigned Faculty ingests historical dataset & trains model (Principal & HOD blocked)
        hist_rows = []
        for i in range(8):
            hist_rows.append({"Student_ID": f"HG{i}", "Attendance": 90.0, "Internal_1": 24.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 84.0, "Previous_Backlogs": 0, "Final_Marks": 86.0, "Performance_Label": "Good"})
            hist_rows.append({"Student_ID": f"HA{i}", "Attendance": 72.0, "Internal_1": 16.0, "Internal_2": 25.0, "Assignment": 7.0, "Practical": 34.0, "Previous_Performance": 63.0, "Previous_Backlogs": 0, "Final_Marks": 64.0, "Performance_Label": "Average"})
            hist_rows.append({"Student_ID": f"HR{i}", "Attendance": 48.0, "Internal_1": 8.0, "Internal_2": 13.0, "Assignment": 4.0, "Practical": 20.0, "Previous_Performance": 44.0, "Previous_Backlogs": 2, "Final_Marks": 39.0, "Performance_Label": "At Risk"})
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                p_ctx, "sistecr_hist.csv", pd.DataFrame(hist_rows), dataset_label="Blocked", db_url=self.db_url
            )
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            f_ctx, "sistecr_hist.csv", pd.DataFrame(hist_rows), dataset_label="SISTec-R Batch", db_url=self.db_url
        )
        self.assertTrue(ing["saved"])
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(p_ctx, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(h_ctx, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url)
        bundle, msg = ml_pipeline.train_historical_models(
            f_ctx, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)
        self.assertEqual(len(bundle["validation_metrics"]), 10)
        self.assertFalse(bundle["is_active"])

        # 5. Faculty validates & uploads current unlabelled pre-exam sheet -> scored by candidate ML bundle override
        cur_df = pd.DataFrame([
            {"Student_ID": "0191AL231001", "Attendance": 91.0, "Internal_1": 24.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 82.0, "Previous_Backlogs": 0},
            {"Student_ID": "0191AL231002", "Attendance": 49.0, "Internal_1": 9.0, "Internal_2": 13.0, "Assignment": 4.0, "Practical": 21.0, "Previous_Performance": 43.0, "Previous_Backlogs": 2},
        ])
        cmap = upload_validator.detect_column_mapping(cur_df.columns.tolist())
        val = upload_validator.validate_and_prepare_records(
            cur_df, cmap, ml_engine.classify_student_record,
            auth_ctx=f_ctx, expected_college_id=principal["college_id"],
            expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
        )
        self.assertTrue(val["is_valid"])
        scored, mod_id, _ = ml_pipeline.apply_active_model_or_policy(
            val["valid_df"], college_id=principal["college_id"], models_dir=self.models_dir, db_url=self.db_url, bundle_override=bundle
        )
        self.assertIsNotNone(mod_id)
        up_id = repo.save_uploaded_class_records(
            f_ctx, "aiml_5a_midterm.csv", "AIML-5A", "Machine Learning", "5th",
            scored, class_id=cls_id, subject_id=sub_id, model_id=mod_id, db_url=self.db_url,
        )
        self.assertGreater(up_id, 0)

        # 6. Verify HOD sees dept metrics + At Risk flag, and Principal generates PDF/Excel/Audit reports
        hod_ov = repo.get_hod_portal_overview_data(h_ctx, db_url=self.db_url)
        self.assertEqual(hod_ov["total_records"], 2)
        self.assertEqual(hod_ov["risk_count"], 1)

        all_recs = repo.get_academic_records_df(p_ctx, db_url=self.db_url)
        self.assertEqual(len(all_recs), 2)
        meta = {
            "session": "2026-27",
            "class_name": "AIML-5A",
            "subject": "Machine Learning",
            "model_version": f"{bundle['selected_model_name']} ({bundle['model_version']})",
            "generated_at": repo.utcnow_str(),
        }
        pdf_b = dataframe_to_pdf_bytes("SISTec-R Executive Report", meta, all_recs[["student_id", "category", "overall_score"]])
        xlsx_b = dataframe_to_excel_bytes(all_recs[["student_id", "category", "overall_score"]], "Summary")
        self.assertTrue(pdf_b.startswith(b"%PDF"))
        self.assertGreater(len(xlsx_b), 100)

        logs_df = repo.get_audit_logs_df(p_ctx, db_url=self.db_url)
        self.assertTrue({"CREATE_DEPARTMENT", "ASSIGN_FACULTY", "TRAIN_ML_G3_MODELS"}.issubset(set(logs_df["action"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
