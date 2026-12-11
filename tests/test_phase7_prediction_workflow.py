import json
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


class TestPhase7PredictionWorkflow(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p7_")
        self.db_path = os.path.join(self.tmp_dir, "phase7_test.db")
        self.models_dir = os.path.join(self.tmp_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa7", "SuperPass77", "SA 7", db_url=self.db_url)
        sa_ctx = repo.auth_context_from_user_dict(sa)
        col = repo.create_college(sa_ctx, "Inference College", "INFC", db_url=self.db_url)
        self.cid = col["college_id"]
        self.adm = repo.auth_context_from_user_dict(
            repo.create_college_admin(sa_ctx, self.cid, "adm7", "PassAdm77", "Admin 7", db_url=self.db_url)
        )
        dept = repo.create_department(self.adm, "CSE", db_url=self.db_url)
        crs = repo.create_course(self.adm, dept, "B.Tech CSE", db_url=self.db_url)
        sess = repo.create_academic_session(self.adm, "2026-27", db_url=self.db_url)
        hod, _ = repo.create_college_user(self.adm, "hod7", "PassHod77", "hod", "HOD 7", department_id=dept, db_url=self.db_url)
        self.hod = repo.auth_context_from_user_dict(hod)
        fac, _ = repo.create_college_user(self.hod, "fac7", "PassFac77", "faculty", "Fac 7", db_url=self.db_url)
        self.fac = repo.auth_context_from_user_dict(fac)

        self.cls_id = repo.create_class_group(self.hod, crs, "5th", "A", sess, "CSE-5A", db_url=self.db_url)
        self.sub_id = repo.create_subject(self.hod, crs, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        repo.assign_faculty(self.hod, fac["user_id"], self.cls_id, self.sub_id, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _historical_df(self):
        rows = []
        for i in range(10):
            rows.append({"Student_ID": f"HG-{i}", "Attendance": 88.0, "Internal_1": 24.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 82.0, "Previous_Backlogs": 0, "Final_Marks": 84.0, "Performance_Label": "Good"})
            rows.append({"Student_ID": f"HA-{i}", "Attendance": 70.0, "Internal_1": 16.0, "Internal_2": 25.0, "Assignment": 7.0, "Practical": 34.0, "Previous_Performance": 62.0, "Previous_Backlogs": 0, "Final_Marks": 63.0, "Performance_Label": "Average"})
            rows.append({"Student_ID": f"HR-{i}", "Attendance": 48.0, "Internal_1": 8.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0, "Previous_Performance": 44.0, "Previous_Backlogs": 2, "Final_Marks": 39.0, "Performance_Label": "At Risk"})
        return pd.DataFrame(rows)

    def test_batch_prediction_lifecycle_policy_then_ml_and_bulk_attendance(self):
        py_compile.compile(os.path.join(ROOT_DIR, "app.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "ml_engine.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "backend", "ml_pipeline.py"), doraise=True)

        # Create 40-student current unlabelled sheet (>30 to verify no bulk attendance cap)
        cur_rows = []
        for i in range(40):
            att = 90.0 if i % 3 == 0 else (71.0 if i % 3 == 1 else 45.0)
            i1 = 24.0 if i % 3 == 0 else (16.0 if i % 3 == 1 else 8.0)
            i2 = 36.0 if i % 3 == 0 else (24.0 if i % 3 == 1 else 13.0)
            cur_rows.append({
                "Student_ID": f"CUR-5A-{i+1:03d}",
                "Attendance": att,
                "Internal_1": i1,
                "Internal_2": i2,
                "Assignment": 9.0 if i % 3 == 0 else 5.0,
                "Practical": 44.0 if i % 3 == 0 else 22.0,
                "Previous_Performance": 80.0 if i % 3 == 0 else 48.0,
                "Previous_Backlogs": 0 if i % 3 != 2 else 2,
            })
        cur_raw = pd.DataFrame(cur_rows)
        col_map = upload_validator.detect_column_mapping(cur_raw.columns.tolist())
        val_res = upload_validator.validate_and_prepare_records(
            cur_raw, col_map, ml_engine.classify_student_record,
            auth_ctx=self.fac, expected_college_id=self.cid,
            expected_class_id=self.cls_id, expected_subject_id=self.sub_id, db_url=self.db_url,
        )
        self.assertTrue(val_res["is_valid"])

        # Step A: Before any historical model trained -> honest Policy Baseline
        scored_base, mod_id_base, bun_base = ml_pipeline.apply_active_model_or_policy(
            val_res["valid_df"], college_id=self.cid, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNone(mod_id_base)
        self.assertIsNone(bun_base)
        up1 = repo.save_uploaded_class_records(
            self.fac, "batch_cur_v1.csv", "CSE-5A", "Machine Learning", "5th",
            scored_base, class_id=self.cls_id, subject_id=self.sub_id, model_id=mod_id_base, db_url=self.db_url,
        )

        recs_base = repo.get_academic_records_df(self.fac, upload_id=up1, db_url=self.db_url)
        self.assertEqual(len(recs_base), 40)
        self.assertEqual(recs_base.iloc[0]["model_version"], "Policy Baseline")
        self.assertEqual(float(recs_base.iloc[0]["confidence"]), 0.0)

        # Step B: Bulk attendance across ALL 40 students works (no 30-row cap)
        att_records = [(sid, "Present") for sid in recs_base["student_id"].tolist()]
        upd_cnt = repo.record_bulk_attendance(
            self.fac, up1, "2026-12-03", att_records, ml_engine.classify_student_record, db_url=self.db_url
        )
        self.assertEqual(upd_cnt, 40)

        # Step C: Assigned Faculty trains Historical ML Model -> re-score new upload with versioned model_id & probabilities
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac, "hist30.csv", self._historical_df(), dataset_label="Hist 30", db_url=self.db_url
        )
        self.assertTrue(ing["saved"])
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)

        scored_ml, mod_id_ml, bun_ml = ml_pipeline.apply_active_model_or_policy(
            val_res["valid_df"], college_id=self.cid, models_dir=self.models_dir, db_url=self.db_url, bundle_override=bundle
        )
        self.assertIsNotNone(mod_id_ml)
        self.assertIsNotNone(bun_ml)
        up2 = repo.save_uploaded_class_records(
            self.fac, "batch_cur_v2.csv", "CSE-5A", "Machine Learning", "5th",
            scored_ml, class_id=self.cls_id, subject_id=self.sub_id, model_id=mod_id_ml, db_url=self.db_url,
        )
        recs_ml = repo.get_academic_records_df(self.fac, upload_id=up2, db_url=self.db_url)
        self.assertEqual(len(recs_ml), 40)
        self.assertNotEqual(recs_ml.iloc[0]["model_version"], "Policy Baseline")
        self.assertGreater(float(recs_ml.iloc[0]["confidence"]), 0.0)
        probs_parsed = json.loads(recs_ml.iloc[0]["prediction_probabilities"])
        self.assertEqual(set(probs_parsed.keys()), {"At Risk", "Average", "Good"})

        # Verify Prediction rows recorded for both batches cleanly in predictions table
        preds_df = repo.get_predictions_df(self.fac, db_url=self.db_url)
        self.assertGreaterEqual(len(preds_df), 40)

    def test_predict_single_pre_exam_interface(self):
        # Verify single simulator returns 6 pre-exam factors & non-None fields
        res = ml_engine.predict_single(
            attendance=55.0,
            internal_1=11.0,
            internal_2=16.0,
            assignment=5.5,
            practical=24.0,
            exam_marks=None,
            college_id=None,
            previous_performance=49.0,
            previous_backlogs=2,
        )
        self.assertIn(res["category"], ("Good", "Average", "At Risk"))
        self.assertEqual(len(res["factors"]), 6)
        factor_names = [f["name"] for f in res["factors"]]
        self.assertIn("Previous Performance", factor_names)
        self.assertIn("Previous Backlogs", factor_names)
        self.assertNotIn("Exam Benchmark", factor_names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
