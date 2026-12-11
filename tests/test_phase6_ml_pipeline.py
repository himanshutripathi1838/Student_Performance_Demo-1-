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
from backend import ml_pipeline, ml_preprocessing, ml_trainer
from backend import repositories as repo
from backend.migrations import run_migrations


class TestPhase6MLPipeline(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p6_")
        self.db_path = os.path.join(self.tmp_dir, "phase6_test.db")
        self.models_dir = os.path.join(self.tmp_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa6", "SuperPass66", "SA 6", db_url=self.db_url)
        sa_ctx = repo.auth_context_from_user_dict(sa)
        col = repo.create_college(sa_ctx, "ML Test College", "MLC", db_url=self.db_url)
        self.cid = col["college_id"]
        self.adm = repo.auth_context_from_user_dict(
            repo.create_college_admin(sa_ctx, self.cid, "adm6", "PassAdm66", "Admin 6", db_url=self.db_url)
        )
        d_id = repo.create_department(self.adm, "CSE", db_url=self.db_url)
        c_id = repo.create_course(self.adm, d_id, "B.Tech CSE", db_url=self.db_url)
        s_id = repo.create_academic_session(self.adm, "2026-27", db_url=self.db_url)
        hod_u, _ = repo.create_college_user(self.adm, "hod6", "PassHod66", "hod", "HOD 6", department_id=d_id, db_url=self.db_url)
        self.hod = repo.auth_context_from_user_dict(hod_u)
        self.cls_id = repo.create_class_group(self.hod, c_id, "5th", "A", s_id, "CSE-5A", db_url=self.db_url)
        self.sub_id = repo.create_subject(self.hod, c_id, "5th", "ML", "CS501", db_url=self.db_url)
        fac_u, _ = repo.create_college_user(self.hod, "fac6", "PassFac66", "faculty", "Fac 6", db_url=self.db_url)
        self.fac = repo.auth_context_from_user_dict(fac_u)
        repo.assign_faculty(self.hod, self.fac.user_id, self.cls_id, self.sub_id, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _build_historical_demo_df(self) -> pd.DataFrame:
        rows = []
        # 12 Good, 12 Average, 12 At Risk = 36 historical labelled records
        for i in range(12):
            rows.append({
                "Student_ID": f"HIST-G-{i+1:02d}",
                "Attendance": 82.0 + (i % 15),
                "Internal_1": 23.0 + (i % 5),
                "Internal_2": 35.0 + (i % 6),
                "Assignment": 9.0,
                "Practical": 43.0 + (i % 6),
                "Previous_Performance": 78.0 + (i % 12),
                "Previous_Backlogs": 0,
                "Final_Marks": 80.0 + (i % 15),
                "Performance_Label": "Good",
            })
            rows.append({
                "Student_ID": f"HIST-A-{i+1:02d}",
                "Attendance": 66.0 + (i % 8),
                "Internal_1": 15.0 + (i % 5),
                "Internal_2": 24.0 + (i % 6),
                "Assignment": 7.0,
                "Practical": 32.0 + (i % 5),
                "Previous_Performance": 60.0 + (i % 10),
                "Previous_Backlogs": i % 2,
                "Final_Marks": 60.0 + (i % 12),
                "Performance_Label": "Average",
            })
            rows.append({
                "Student_ID": f"HIST-R-{i+1:02d}",
                "Attendance": 44.0 + (i % 13),
                "Internal_1": 8.0 + (i % 4),
                "Internal_2": 12.0 + (i % 6),
                "Assignment": 4.0,
                "Practical": 19.0 + (i % 6),
                "Previous_Performance": 42.0 + (i % 10),
                "Previous_Backlogs": 1 + (i % 3),
                "Final_Marks": 36.0 + (i % 11),
                "Performance_Label": "At Risk",
            })
        return pd.DataFrame(rows)

    def test_compile_phase6_modules(self):
        for rel in [
            os.path.join("backend", "ml_pipeline.py"),
            os.path.join("ui", "ml_training_views.py"),
            os.path.join("ui", "upload_views.py"),
            "app.py",
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_separated_historical_training_and_pre_exam_inference(self):
        # 1. Verify current unlabelled uploads alone CANNOT trigger supervised training
        unlabelled_df = pd.DataFrame([
            {
                "student_id": f"CUR-{i}",
                "attendance": 80.0,
                "internal_1": 20.0,
                "internal_2": 30.0,
                "assignment": 8.0,
                "practical": 40.0,
                "previous_performance": 70.0,
                "previous_backlogs": 0,
                "exam_marks": 75.0,
                "overall_score": 75.0,
                "category": "Good",
                "main_reason": "Policy rule",
                "recovery_plan": "Maintain",
            }
            for i in range(20)
        ])
        up_id = repo.save_uploaded_class_records(
            self.fac, "cur.csv", "CSE-5A", "ML", "5th", unlabelled_df,
            class_id=self.cls_id, subject_id=self.sub_id, db_url=self.db_url,
        )
        self.assertGreater(up_id, 0)

        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(
                self.adm, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
            )
        bundle_empty, msg_empty = ml_pipeline.train_historical_models(
            self.fac, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNone(bundle_empty)
        self.assertIn("insufficient", msg_empty.lower())

        # 2. Verify templates export cleanly
        csv_b = ml_pipeline.get_historical_template_bytes("csv")
        xlsx_b = ml_pipeline.get_historical_template_bytes("xlsx")
        self.assertEqual(len(pd.read_csv(io.BytesIO(csv_b))), 4)
        self.assertEqual(len(pd.read_excel(io.BytesIO(xlsx_b))), 4)

        # 3. Ingest 36 historical labelled records into isolated ml_training_datasets
        hist_in = self._build_historical_demo_df()
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac, "batch2025.csv", hist_in, dataset_label="Batch 2025", db_url=self.db_url
        )
        self.assertTrue(ing["saved"])
        self.assertEqual(ing["valid_count"], 36)

        # Historical batch must NOT clutter processed current class uploads
        cur_ups = repo.get_uploads_df(self.adm, db_url=self.db_url)
        self.assertEqual(len(cur_ups), 1)
        self.assertEqual(int(cur_ups.iloc[0]["id"]), up_id)

        # 4. Record ActualResult for one existing current record -> brings historical total to 37
        cur_recs = repo.get_academic_records_df(self.adm, upload_id=up_id, db_url=self.db_url)
        act_res = ml_pipeline.record_actual_result_for_record(
            self.fac, int(cur_recs.iloc[0]["record_id"]), 84.0, db_url=self.db_url
        )
        self.assertEqual(act_res["performance_label"], "Good")

        # 5. Train models strictly on historical pre-exam features (no auto-activation in Phase G3)
        bundle, train_msg = ml_pipeline.train_historical_models(
            self.fac, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, train_msg)
        self.assertEqual(bundle["feature_cols"], ml_preprocessing.CORE_NUMERIC_FEATURES)
        self.assertNotIn("exam_marks", bundle["feature_cols"])
        self.assertNotIn("final_marks", bundle["feature_cols"])
        self.assertTrue(bundle["probabilities_calibrated"])
        self.assertFalse(bundle["is_active"])
        self.assertIn("Decision Tree", bundle["validation_metrics"])
        self.assertIn("Random Forest", bundle["validation_metrics"])
        self.assertIn("XGBoost", bundle["validation_metrics"])
        self.assertIn("CatBoost", bundle["validation_metrics"])
        self.assertIn("LightGBM", bundle["validation_metrics"])
        self.assertIn("At Risk", bundle["validation_metrics"]["Random Forest"]["per_class"])
        self.assertIsNone(ml_pipeline.load_active_historical_bundle(models_dir=self.models_dir))

        # 6. Verify ml_models and training_history recorded in DB as non-active candidate
        mods = ml_pipeline.list_registered_models_df(self.adm, db_url=self.db_url)
        th = ml_pipeline.list_training_history_df(self.adm, db_url=self.db_url)
        self.assertEqual(len(mods), 1)
        self.assertFalse(bool(mods.iloc[0]["is_active"]))
        self.assertEqual(len(th), 1)
        self.assertEqual(th.iloc[0]["training_status"], "completed")

        # 7. Run pre-exam inference & SHAP explainer check from saved candidate bundle
        loaded = ml_trainer.load_candidate_model_bundle(self.fac, bundle["model_id"], db_url=self.db_url)
        pred_df = ml_pipeline.predict_pre_exam_dataframe(cur_recs.head(3), loaded)
        self.assertIn("ml_predicted_category", pred_df.columns)
        self.assertIn("ml_estimated_final_marks", pred_df.columns)
        self.assertIn("ml_probabilities", pred_df.columns)
        self.assertEqual(len(pred_df), 3)

        shap_vals, exp_name, _ = ml_pipeline.compute_aligned_shap_contributions(loaded, cur_recs.head(1), target_cls_idx=0)
        self.assertEqual(len(shap_vals), 8)
        self.assertTrue(bool(exp_name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
