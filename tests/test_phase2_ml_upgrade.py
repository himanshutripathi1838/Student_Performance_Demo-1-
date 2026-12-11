import os
import py_compile
import shutil
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import ml_pipeline, ml_preprocessing, ml_trainer
from backend import repositories as repo
from backend import upload_validator
from backend.migrations import run_migrations
import ml_engine


class TestPhase2MLUpgrade(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_ml2_")
        self.db_path = os.path.join(self.tmp_dir, "phase2_ml.db")
        self.models_dir = os.path.join(self.tmp_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa_ml2", "SuperPass22", "SA ML2", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa)
        c1 = repo.create_college(self.sa_ctx, "Alpha Tech", "ALPH", db_url=self.db_url)
        c2 = repo.create_college(self.sa_ctx, "Beta Tech", "BETA", db_url=self.db_url)
        self.c1_id = c1["college_id"]
        self.c2_id = c2["college_id"]

        self.adm1 = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.c1_id, "adm_a", "PassAdm11", "Admin Alpha", db_url=self.db_url)
        )
        self.adm2 = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.c2_id, "adm_b", "PassAdm22", "Admin Beta", db_url=self.db_url)
        )
        d1 = repo.create_department(self.adm1, "CSE", department_code="CSE1", db_url=self.db_url)
        d2 = repo.create_department(self.adm2, "CSE", department_code="CSE2", db_url=self.db_url)
        h1_dict, _ = repo.create_college_user(self.adm1, "hod_a", "HodPass@11", "hod", "HOD Alpha", department_id=d1, db_url=self.db_url)
        h2_dict, _ = repo.create_college_user(self.adm2, "hod_b", "HodPass@22", "hod", "HOD Beta", department_id=d2, db_url=self.db_url)
        h1 = repo.auth_context_from_user_dict(h1_dict)
        h2 = repo.auth_context_from_user_dict(h2_dict)
        f1_dict, f1_err = repo.create_college_user(h1, "fac_a", "FacPass@11", "faculty", "Fac Alpha", db_url=self.db_url)
        f2_dict, f2_err = repo.create_college_user(h2, "fac_b", "FacPass@22", "faculty", "Fac Beta", db_url=self.db_url)
        self.assertIsNone(f1_err)
        self.assertIsNone(f2_err)
        self.fac1 = repo.auth_context_from_user_dict(f1_dict)
        self.fac2 = repo.auth_context_from_user_dict(f2_dict)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _build_realistic_historical_df(self, n_per_class: int = 20, seed: int = 42) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        rows = []
        for i in range(n_per_class):
            rows.append({
                "Student_ID": f"G-{i:03d}",
                "Attendance": float(np.clip(rng.normal(89.0, 4.5), 75.0, 99.0)),
                "Internal_1": float(np.clip(rng.normal(24.0, 2.0), 18.0, 28.0)),
                "Internal_2": float(np.clip(rng.normal(35.0, 3.0), 26.0, 42.0)),
                "Assignment": float(np.clip(rng.normal(8.8, 0.7), 7.0, 10.0)),
                "Practical": float(np.clip(rng.normal(44.0, 3.0), 35.0, 50.0)),
                "Previous_Performance": None if i % 4 == 0 else float(np.clip(rng.normal(83.0, 5.0), 68.0, 96.0)),
                "Previous_Backlogs": 0,
                "Final_Marks": float(np.clip(rng.normal(84.0, 5.0), 75.0, 96.0)),
                "Performance_Label": "Good",
            })
            rows.append({
                "Student_ID": f"A-{i:03d}",
                "Attendance": float(np.clip(rng.normal(73.0, 5.0), 60.5, 86.0)),
                "Internal_1": float(np.clip(rng.normal(16.5, 2.5), 11.0, 22.0)),
                "Internal_2": float(np.clip(rng.normal(24.5, 3.0), 17.0, 31.0)),
                "Assignment": float(np.clip(rng.normal(6.5, 1.0), 4.5, 8.5)),
                "Practical": float(np.clip(rng.normal(32.0, 4.0), 24.0, 41.0)),
                "Previous_Performance": None if i % 5 == 0 else float(np.clip(rng.normal(63.0, 5.5), 50.0, 74.0)),
                "Previous_Backlogs": int(i % 2),
                "Final_Marks": float(np.clip(rng.normal(62.0, 5.0), 51.0, 73.0)),
                "Performance_Label": "Average",
            })
            rows.append({
                "Student_ID": f"R-{i:03d}",
                "Attendance": float(np.clip(rng.normal(50.0, 7.0), 32.0, 59.5)),
                "Internal_1": float(np.clip(rng.normal(8.5, 2.5), 3.0, 14.0)),
                "Internal_2": float(np.clip(rng.normal(13.0, 3.5), 5.0, 20.0)),
                "Assignment": float(np.clip(rng.normal(4.0, 1.0), 1.5, 6.5)),
                "Practical": float(np.clip(rng.normal(19.0, 4.0), 10.0, 29.0)),
                "Previous_Performance": None if i % 3 == 0 else float(np.clip(rng.normal(42.0, 5.0), 28.0, 52.0)),
                "Previous_Backlogs": int(1 + (i % 3)),
                "Final_Marks": float(np.clip(rng.normal(37.0, 5.5), 22.0, 48.0)),
                "Performance_Label": "At Risk",
            })
        return pd.DataFrame(rows)

    def test_legacy_leakage_training_disabled(self):
        res, msg = ml_engine.train_models_from_db()
        self.assertIsNone(res)
        self.assertIn("disabled", msg.lower())

    def test_column_mapper_prevents_attendance_viva_collision(self):
        cols = [
            "Enrollment Number",
            "Attendance",
            "Mid Sem 1 (28 Marks)",
            "Mid Sem 2 (42 Marks)",
            "Assignment Marks",
            "Practical Marks",
            "End Viva Marks Based on Attendance (5 Marks)",
            "Total",
        ]
        mapping = upload_validator.detect_column_mapping(cols)
        self.assertEqual(mapping["attendance"], "Attendance")
        self.assertNotIn("End Viva Marks Based on Attendance", mapping["attendance"])
        self.assertIsNone(mapping.get("exam_marks"))

    def test_seven_algorithm_benchmark_cv_calibration_and_reload_consistency(self):
        for rel in ("ml_engine.py", os.path.join("backend", "ml_pipeline.py"), os.path.join("backend", "upload_validator.py")):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        df_hist = self._build_realistic_historical_df(n_per_class=20, seed=42)
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.adm1, "blocked_prin.csv", df_hist, dataset_label="Blocked", db_url=self.db_url
            )
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac1, "hist_c1.csv", df_hist, dataset_label="Alpha 60", db_url=self.db_url
        )
        self.assertTrue(ing["saved"])
        self.assertEqual(ing["valid_count"], 60)

        bundle, msg = ml_pipeline.train_historical_models(
            self.fac1, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)
        expected_algos = set(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS)
        self.assertEqual(set(bundle["validation_metrics"].keys()), expected_algos)
        self.assertTrue(bundle["probabilities_calibrated"])
        self.assertFalse(bundle["is_active"])

        for algo, m in bundle["validation_metrics"].items():
            self.assertEqual(m["status"], "Completed")
            self.assertIn("cv_at_risk_f1", m)
            self.assertIn("cv_macro_f1", m)
            self.assertGreaterEqual(m["cv_folds"], 3)
            self.assertEqual(len(m["confusion_matrix"]), 3)

        # Candidate artifact saved independently without unsafe auto-activation and reloads identically
        self.assertIsNone(ml_pipeline.load_active_historical_bundle(models_dir=self.models_dir, college_id=self.c1_id))
        reloaded = ml_trainer.load_candidate_model_bundle(self.fac1, bundle["model_id"], db_url=self.db_url)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded["selected_model_name"], bundle["selected_model_name"])

        probe_df = pd.DataFrame([{
            "attendance": 52.0,
            "internal_1": 9.0,
            "internal_2": 14.0,
            "assignment": 4.5,
            "practical": 21.0,
            "previous_performance": np.nan,
            "previous_backlogs": 2,
        }])
        p1 = ml_pipeline.predict_pre_exam_dataframe(probe_df, bundle)
        p2 = ml_pipeline.predict_pre_exam_dataframe(probe_df, reloaded)
        self.assertEqual(p1.iloc[0]["ml_predicted_category"], p2.iloc[0]["ml_predicted_category"])
        self.assertEqual(p1.iloc[0]["ml_probabilities"], p2.iloc[0]["ml_probabilities"])

    def test_aligned_shap_across_all_algorithm_families(self):
        df_hist = self._build_realistic_historical_df(n_per_class=16, seed=7)
        ml_pipeline.ingest_historical_labelled_dataset(
            self.fac1, "hist_shap.csv", df_hist, dataset_label="SHAP Cohort", db_url=self.db_url
        )
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac1, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)

        sample_df = pd.DataFrame([{
            "attendance": 54.0,
            "internal_1": 10.0,
            "internal_2": 15.0,
            "assignment": 5.0,
            "practical": 22.0,
            "previous_performance": np.nan,
            "previous_backlogs": 2,
        }])

        for algo_name, base_est in bundle["candidate_estimators"].items():
            test_bundle = dict(bundle)
            test_bundle["selected_model_name"] = algo_name
            test_bundle["selected_classifier"] = base_est
            test_bundle["winner_base_pipeline"] = base_est
            test_bundle.pop("shap_explainer", None)
            test_bundle.pop("shap_explainer_name", None)
            test_bundle.pop("_g3_prep", None)

            shap_vals, exp_name, imp_vals = ml_pipeline.compute_aligned_shap_contributions(
                test_bundle, sample_df, target_cls_idx=0
            )
            self.assertEqual(len(shap_vals), 8, f"{algo_name} returned {len(shap_vals)} SHAP values")
            self.assertEqual(len(imp_vals), 8)
            self.assertIn(algo_name, exp_name)
            self.assertFalse(np.isnan(imp_vals[6]), "Median imputer should fill missing previous_performance")

    def test_college_bundle_isolation_and_continuous_score_preservation(self):
        df1 = self._build_realistic_historical_df(n_per_class=10, seed=11)
        df2 = self._build_realistic_historical_df(n_per_class=10, seed=22)
        ml_pipeline.ingest_historical_labelled_dataset(self.fac1, "c1.csv", df1, dataset_label="C1", db_url=self.db_url)
        b1, _ = ml_pipeline.train_historical_models(self.fac1, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url)
        ml_pipeline.ingest_historical_labelled_dataset(self.fac2, "c2.csv", df2, dataset_label="C2", db_url=self.db_url)
        b2, _ = ml_pipeline.train_historical_models(self.fac2, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url)

        loaded_c1 = ml_trainer.load_candidate_model_bundle(self.fac1, b1["model_id"], db_url=self.db_url)
        loaded_c2 = ml_trainer.load_candidate_model_bundle(self.fac2, b2["model_id"], db_url=self.db_url)
        self.assertEqual(loaded_c1["model_id"], b1["model_id"])
        self.assertEqual(loaded_c2["model_id"], b2["model_id"])
        self.assertNotEqual(loaded_c1["college_id"], loaded_c2["college_id"])
        with self.assertRaises(PermissionError):
            ml_trainer.load_candidate_model_bundle(self.fac1, b2["model_id"], db_url=self.db_url)

        valid_df = pd.DataFrame([{
            "student_id": "STU_101",
            "attendance": 86.0,
            "internal_1": 22.0,
            "internal_2": 34.0,
            "assignment": 8.5,
            "practical": 42.0,
            "previous_performance": 78.0,
            "previous_backlogs": 0,
            "overall_score": 81.4,
            "main_reason": "Policy check",
        }])
        scored, _, _ = ml_pipeline.apply_active_model_or_policy(
            valid_df, college_id=self.c1_id, models_dir=self.models_dir, db_url=self.db_url, bundle_override=loaded_c1
        )
        # Preserve continuous indicator overall_score separately from ML estimated final marks
        self.assertAlmostEqual(float(scored.iloc[0]["overall_score"]), 81.4, places=1)
        self.assertIn("ml_estimated_final_marks", scored.columns)

    def test_all_nan_previous_performance_handled_cleanly(self):
        df = self._build_realistic_historical_df(n_per_class=10, seed=99)
        df["Previous_Performance"] = None
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac1, "all_nan_prev.csv", df, dataset_label="AllNaNPrev", db_url=self.db_url
        )
        self.assertTrue(ing["saved"])
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac1, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, msg)
        self.assertEqual(bundle["shap_background"].shape[1], 8)
        res = ml_engine.predict_single(
            attendance=78.0, internal_1=18.0, internal_2=28.0, assignment=7.5, practical=36.0,
            college_id=self.c1_id, previous_performance=None, previous_backlogs=0,
            models_dir=self.models_dir, db_url=self.db_url, bundle_override=bundle,
        )
        self.assertTrue(res["has_trained_model"])
        self.assertEqual(len(res["factors"]), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
