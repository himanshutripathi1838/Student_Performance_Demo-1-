import os
import shutil
import sys
import tempfile
import unittest
import joblib
import numpy as np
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


class TestPhase5PredictionUI(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p5_pred_")
        self.db_path = os.path.join(self.tmpdir, "phase5_pred.db")
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa5p", "SuperPass55", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)
        col_a = repo.create_college(self.sa_ctx, "Predict College A", "PCA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "Predict College B", "PCB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a5", "Pass@123", "Admin A", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b5", "Pass@123", "Admin B", db_url=self.db_url)
        )
        dept = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm_a, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a, _ = repo.create_college_user(self.adm_a, "hod_a5p", "Pass@123", "hod", "HOD A", department_id=dept, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a)

        dept_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        hod_b, _ = repo.create_college_user(self.adm_b, "hod_b5p", "Pass@123", "hod", "HOD B", department_id=dept_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b)

        f1, _ = repo.create_college_user(self.hod_a, "fac_a1", "Pass@123", "faculty", "Fac A1", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_a, "fac_a2", "Pass@123", "faculty", "Fac A2", db_url=self.db_url)
        fb, _ = repo.create_college_user(self.hod_b, "fac_b1", "Pass@123", "faculty", "Fac B1", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f1)
        self.fac_a2 = repo.auth_context_from_user_dict(f2)
        self.fac_b1 = repo.auth_context_from_user_dict(fb)

        self.cls1 = repo.create_class_group(self.hod_a, crs, "Sem 5", "A", sess, "CS-5A", db_url=self.db_url)
        self.sub1 = repo.create_subject(self.hod_a, crs, "Sem 5", "Computer Networks", "CS501", db_url=self.db_url)
        repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls1, self.sub1, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _historical_df(self) -> pd.DataFrame:
        rows = []
        for i in range(36):
            tier = i % 3
            if tier == 0:
                att, i1, i2, asn, prac, prev_p, bk, fin = 92, 25, 36, 9, 45, 84, 0, 86
            elif tier == 1:
                att, i1, i2, asn, prac, prev_p, bk, fin = 72, 16, 25, 7, 33, 62, 0, 64
            else:
                att, i1, i2, asn, prac, prev_p, bk, fin = 48, 9, 13, 4, 18, 42, 2, 38
            rows.append({
                "Student_ID": f"HIST-{i+1:03d}",
                "Attendance": att + (i % 4),
                "Internal_1": i1,
                "Internal_2": i2,
                "Assignment": asn,
                "Practical": prac,
                "Previous_Performance": prev_p,
                "Previous_Backlogs": bk,
                "Final_Exam_Marks": fin,
            })
        return pd.DataFrame(rows)

    def test_calibrated_probabilities_shap_and_uncalibrated_suppression(self):
        # 1. Without historical trained model -> policy baseline hides probabilities
        base_res = ml_engine.predict_single(
            52.0, 10.0, 14.0, 4.0, 20.0,
            college_id=self.col_a, previous_performance=46.0, previous_backlogs=2,
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(base_res["has_trained_model"])
        self.assertFalse(base_res["probabilities_calibrated"])
        self.assertEqual(base_res["probabilities"], {})
        self.assertEqual(base_res["confidence"], 0.0)
        self.assertTrue(base_res["prediction_timestamp"])

        # 2. Train calibrated historical model (Faculty-only)
        ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_a1, "hist.csv", self._historical_df(), dataset_label="Hist 36", db_url=self.db_url
        )
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac_a1, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)

        # Before vs After hypothetical improvement via pre-exam sliders (testing saved candidate bundle)
        before = ml_engine.predict_single(
            48.0, 9.0, 13.0, 4.0, 18.0,
            college_id=self.col_a, previous_performance=42.0, previous_backlogs=2,
            models_dir=self.models_dir, db_url=self.db_url, bundle_override=bundle,
        )
        after = ml_engine.predict_single(
            92.0, 25.0, 36.0, 9.0, 45.0,
            college_id=self.col_a, previous_performance=42.0, previous_backlogs=2,
            models_dir=self.models_dir, db_url=self.db_url, bundle_override=bundle,
        )
        self.assertTrue(after["has_trained_model"])
        self.assertTrue(after["probabilities_calibrated"])
        self.assertEqual(set(after["probabilities"].keys()), {"Good", "Average", "At Risk"})
        self.assertGreater(after["confidence"], 0.0)
        self.assertGreater(after["predicted_final_marks"], before["predicted_final_marks"])
        self.assertEqual(len(after["factors"]), 8)
        self.assertTrue(any(abs(f["shap_value"]) > 0.0 for f in after["factors"]))

        # 3. Simulate an uncalibrated candidate bundle -> probabilities must be suppressed
        uncal_bundle = dict(bundle)
        uncal_bundle["probabilities_calibrated"] = False

        uncal = ml_engine.predict_single(
            92.0, 25.0, 36.0, 9.0, 45.0,
            college_id=self.col_a, previous_performance=42.0, previous_backlogs=2,
            models_dir=self.models_dir, db_url=self.db_url, bundle_override=uncal_bundle,
        )
        self.assertTrue(uncal["has_trained_model"])
        self.assertFalse(uncal["probabilities_calibrated"])
        self.assertEqual(uncal["probabilities"], {})
        self.assertEqual(uncal["confidence"], 0.0)

    def test_prediction_lookup_and_assignment_security(self):
        raw = pd.DataFrame([
            {"Student_ID": "CN-101", "Attendance": 86.0, "Internal_1": 24.0, "Internal_2": 34.0, "Assignment": 9.0, "Practical": 43.0},
        ])
        cmap = upload_validator.detect_column_mapping(raw.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            raw, cmap, ml_engine.classify_student_record,
            auth_ctx=self.fac_a1, expected_college_id=self.col_a,
            expected_class_id=self.cls1, expected_subject_id=self.sub1, db_url=self.db_url,
        )
        up_id = repo.save_uploaded_class_records(
            self.fac_a1, "cn.csv", "CS-5A", "Computer Networks", "Sem 5",
            vr["valid_df"], class_id=self.cls1, subject_id=self.sub1, db_url=self.db_url,
        )
        recs = repo.get_academic_records_df(self.fac_a1, upload_id=up_id, db_url=self.db_url)
        rec_id = int(recs.iloc[0]["record_id"])

        saved_pred = repo.get_latest_prediction_for_record(self.fac_a1, rec_id, db_url=self.db_url)
        self.assertIsNotNone(saved_pred)

        # Unassigned faculty & other college faculty cannot read or save against rec_id
        with self.assertRaises(PermissionError):
            repo.get_latest_prediction_for_record(self.fac_a2, rec_id, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_latest_prediction_for_record(self.fac_b1, rec_id, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.insert_prediction(
                self.fac_a2, "CN-101", 86.0, 24.0, 34.0, 9.0, 43.0, 0.0, 82.0, 82.0,
                "Good", "Good", 0.0, "Spoof", record_id=rec_id, db_url=self.db_url,
            )


if __name__ == "__main__":
    unittest.main()
