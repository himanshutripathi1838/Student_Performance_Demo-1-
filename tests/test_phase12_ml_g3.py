import os
import py_compile
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import ml_pipeline, ml_preprocessing, ml_splitter, ml_trainer, ml_validation
from backend import repositories as repo
from backend.migrations import run_migrations
from backend.models import MLAlgorithmEvaluation, MLModelRegistry, TrainingHistory


class TestPhase12MLPhaseG3(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_ml_g3_")
        self.db_path = os.path.join(self.tmpdir, "g3_test.db")
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account(
            "principal_g3", "PrincPass@2026", "Principal G3", db_url=self.db_url
        )
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)
        self.cid = int(self.p_ctx.college_id)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        self.crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)
        self.sess_24 = repo.create_academic_session(self.p_ctx, "2023-24", is_current=False, db_url=self.db_url)
        self.sess_25 = repo.create_academic_session(self.p_ctx, "2024-25", is_current=False, db_url=self.db_url)
        self.sess_26 = repo.create_academic_session(self.p_ctx, "2025-26", is_current=True, db_url=self.db_url)

        h_cse, _ = repo.create_college_user(
            self.p_ctx, "hod_cse_g3", "HodPass@2026", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url
        )
        h_ece, _ = repo.create_college_user(
            self.p_ctx, "hod_ece_g3", "HodPass@2026", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url
        )
        self.hod_cse = repo.auth_context_from_user_dict(h_cse)
        self.hod_ece = repo.auth_context_from_user_dict(h_ece)

        self.cls_cse = repo.create_class_group(self.hod_cse, self.crs_cse, "5th", "A", self.sess_26, "CSE-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.cls_ece = repo.create_class_group(self.hod_ece, self.crs_ece, "5th", "A", self.sess_26, "ECE-5A", db_url=self.db_url)
        self.sub_dsp = repo.create_subject(self.hod_ece, self.crs_ece, "5th", "DSP", "EC501", db_url=self.db_url)

        f1, _ = repo.create_college_user(self.hod_cse, "fac_cse_g3", "FacPass@2026", "faculty", "Prof. Priyanka G3", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_ece, "fac_ece_g3", "FacPass@2026", "faculty", "Prof. ECE G3", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(f1)
        self.fac_ece = repo.auth_context_from_user_dict(f2)
        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_ece, self.fac_ece.user_id, self.cls_ece, self.sub_dsp, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_dataset(self, n_per_class: int = 30, sessions: list[str] | None = None, multi_group: bool = False, seed: int = 42) -> pd.DataFrame:
        sess_list = sessions or ["2025-26"]
        rows = []
        base_df = ml_validation.generate_synthetic_demo_historical_df(
            n_per_class=n_per_class, seed=seed, department="CSE", subject="Machine Learning", semester="5th"
        )
        for idx, row in base_df.iterrows():
            r = dict(row)
            s_val = sess_list[(idx // 3) % len(sess_list)]
            r["Academic_Session"] = s_val
            r["Academic_Year"] = s_val
            if multi_group:
                # 2-3 records per student across multiple semesters/subjects without duplicate (stu, sem, subj)
                tier = "G" if r["Performance_Label"] == "Good" else ("A" if r["Performance_Label"] == "Average" else "R")
                grp_num = (idx // 3) // 2 + 1
                r["Student_ID"] = f"GRP-{tier}-{grp_num:03d}"
                r["Semester"] = "4th" if (idx // 3) % 2 == 0 else "5th"
                r["Subject"] = "DBMS" if (idx // 3) % 2 == 0 else "Machine Learning"
            else:
                r["Student_ID"] = f"0191CS23{idx + 1:04d}"
            rows.append(r)
        return pd.DataFrame(rows)

    def test_modules_compile_and_train_all_10_algorithms_quick_no_auto_activation(self):
        for rel in (
            os.path.join("backend", "models.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "ml_splitter.py"),
            os.path.join("backend", "ml_trainer.py"),
            os.path.join("backend", "ml_pipeline.py"),
            "ml_engine.py",
            os.path.join("ui", "ml_training_views.py"),
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        df = self._make_dataset(n_per_class=30, seed=11)  # 90 rows -> sufficient 3-way 70/15/15 split
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "cse_90_real.csv",
            df,
            dataset_label="CSE 90 Real Format",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing["saved"])

        # Train ALL 10 algorithms in Quick mode
        progress_events = []
        bundle, msg = ml_trainer.run_training_pipeline(
            auth_ctx=self.fac_cse,
            dataset_id=ing["dataset_id"],
            selected_algorithms=ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS,
            training_mode="quick",
            validation_strategy="stratified",
            imbalance_strategy="class_weight",
            models_dir=self.models_dir,
            db_url=self.db_url,
            progress_callback=progress_events.append,
        )
        self.assertIsNotNone(bundle, msg)
        self.assertGreater(len(progress_events), 5)
        self.assertEqual(bundle["completed_count"], 10)
        self.assertEqual(bundle["failed_count"], 0)
        self.assertEqual(bundle["skipped_count"], 0)
        self.assertEqual(set(bundle["validation_metrics"].keys()), set(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS))

        # Verify NO automatic production activation occurred
        self.assertFalse(bundle["is_active"])
        self.assertIsNone(ml_pipeline.load_active_historical_bundle(models_dir=self.models_dir, college_id=self.cid))
        self.assertIsNone(ml_pipeline.get_active_model_record(college_id=self.cid, db_url=self.db_url))
        self.assertTrue(bundle["acceptance_passed"])
        self.assertEqual(bundle["model_status"], "candidate")

        # Verify 3-way split & baseline reference
        self.assertEqual(bundle["validation_strategy"], "stratified_3way_70_15_15")
        sp = bundle["split_info"]
        self.assertGreater(sp["train_count"], 50)
        self.assertGreater(sp["val_count"], 8)
        self.assertGreater(sp["test_count"], 8)
        self.assertGreater(bundle["validation_metrics"][bundle["selected_model_name"]]["macro_f1"], bundle["baseline_macro_f1"])

        # Verify DB persistence across ml_models, training_history, ml_algorithm_evaluations
        runs_df = ml_trainer.list_training_runs_df(self.fac_cse, db_url=self.db_url)
        self.assertEqual(len(runs_df), 1)
        self.assertFalse(bool(runs_df.iloc[0]["is_active"]))
        comp = ml_trainer.get_training_run_comparison(self.fac_cse, bundle["training_id"], db_url=self.db_url)
        self.assertEqual(len(comp["evaluations_df"]), 10)
        self.assertTrue((comp["evaluations_df"]["Status"] == "Completed").all())

        # Verify model artifact loading & exact prediction reproducibility (including missing quiz_marks)
        reloaded = ml_trainer.load_candidate_model_bundle(self.fac_cse, bundle["model_id"], db_url=self.db_url)
        probe = pd.DataFrame([
            {"Attendance": 91.0, "Internal_1": 25.0, "Internal_2": 37.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 84.0, "Previous_Backlogs": 0},
            {"Attendance": 45.0, "Internal_1": 7.0, "Internal_2": 11.0, "Assignment": 3.5, "Practical": 18.0, "Previous_Performance": None, "Previous_Backlogs": 3},
        ])
        p1 = ml_trainer.predict_with_candidate_bundle(bundle, probe)
        p2 = ml_trainer.predict_with_candidate_bundle(reloaded, probe)
        self.assertEqual(p1["ml_predicted_category"].tolist(), p2["ml_predicted_category"].tolist())
        self.assertEqual(p1["ml_probabilities"].tolist(), p2["ml_probabilities"].tolist())

    def test_advanced_tuning_individual_selection_oversampling_and_synthetic_block(self):
        # Upload dataset as Synthetic Demo and verify tuning, subset selection, oversampling, and activation block
        df = self._make_dataset(n_per_class=20, seed=55).drop(columns=["Quiz_Marks", "Final_Marks"])
        ing_synth = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "synth_demo.csv",
            df,
            dataset_label="Synthetic G3 Demo",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="synthetic_demo",
            db_url=self.db_url,
        )
        self.assertTrue(ing_synth["saved"])

        subset = ["Logistic Regression", "Random Forest", "LightGBM", "CatBoost", "Gaussian Naive Bayes"]
        bundle, msg = ml_trainer.run_training_pipeline(
            auth_ctx=self.fac_cse,
            dataset_id=ing_synth["dataset_id"],
            selected_algorithms=subset,
            training_mode="advanced",
            validation_strategy="auto",
            imbalance_strategy="random_oversample",
            tuning_max_iter=3,
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(bundle, msg)
        self.assertEqual(bundle["completed_count"], 5)
        self.assertEqual(bundle["reg_metrics"]["status"], "skipped")
        self.assertIsNone(bundle["regressor_pipeline"])
        self.assertEqual(bundle["model_status"], "synthetic_demo")
        self.assertFalse(bundle["acceptance_passed"])
        self.assertTrue(len(bundle["hyperparameters"]) > 0 or bundle["selected_model_name"] == "Gaussian Naive Bayes")

        # Synthetic model CANNOT pass production activation gate
        elig, elig_reason = ml_trainer.validate_model_activation_eligibility(
            self.fac_cse, bundle["model_id"], db_url=self.db_url
        )
        self.assertFalse(elig)
        self.assertIn("synthetic", elig_reason.lower())

    def test_chronological_and_student_grouped_splitting_prevent_leakage(self):
        # 1. Chronological 3-session cohort (2023-24 -> 2024-25 -> 2025-26)
        df_chron = self._make_dataset(n_per_class=30, sessions=["2023-24", "2024-25", "2025-26"], seed=88)
        ing_c = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "chron.csv",
            df_chron,
            dataset_label="Chron Cohort",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing_c["saved"])
        b_chron, m_c = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing_c["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            validation_strategy="chronological",
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(b_chron, m_c)
        self.assertTrue(b_chron["validation_strategy"].startswith("chronological"))
        self.assertEqual(b_chron["split_info"]["session_overlap_train_test"], 0)

        # 2. Student-grouped cohort (multiple subject rows per anonymized student -> zero shared students across partitions)
        df_grp = self._make_dataset(n_per_class=30, multi_group=True, seed=99)
        ing_g = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "grouped.csv",
            df_grp,
            dataset_label="Grouped Cohort",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=None,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing_g["saved"], ing_g.get("blocking_errors"))
        b_grp, m_g = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing_g["dataset_id"],
            selected_algorithms=["Random Forest", "CatBoost"],
            validation_strategy="student_grouped",
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(b_grp, m_g)
        self.assertTrue(b_grp["validation_strategy"].startswith("student_grouped"))
        self.assertEqual(b_grp["split_info"]["student_overlap_train_val"], 0)
        self.assertEqual(b_grp["split_info"]["student_overlap_train_test"], 0)
        self.assertEqual(b_grp["split_info"]["student_overlap_val_test"], 0)

    def test_authorization_small_dataset_rejection_and_single_algo_failure_resilience(self):
        df_full = self._make_dataset(n_per_class=10, seed=7)  # 30 rows -> small ("limited") dataset
        ing_small = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "small30.csv",
            df_full,
            dataset_label="Small 30",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing_small["saved"])

        # Principal, HOD, and unauthorized cross-department Faculty CANNOT train on CSE dataset
        with self.assertRaises(PermissionError):
            ml_trainer.run_training_pipeline(self.p_ctx, dataset_id=ing_small["dataset_id"], models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_trainer.run_training_pipeline(self.hod_cse, dataset_id=ing_small["dataset_id"], models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_trainer.run_training_pipeline(self.fac_ece, dataset_id=ing_small["dataset_id"], models_dir=self.models_dir, db_url=self.db_url)

        # Explicit chronological request on single-session dataset raises ValueError rather than silent random fallback
        with self.assertRaises(ValueError):
            ml_trainer.run_training_pipeline(
                self.fac_cse, dataset_id=ing_small["dataset_id"], validation_strategy="chronological", models_dir=self.models_dir, db_url=self.db_url
            )

        # Small dataset uses 2-way holdout + CV and blocks production acceptance automatically
        b_small, _ = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing_small["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            validation_strategy="auto",
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(b_small)
        self.assertEqual(b_small["validation_strategy"], "stratified_2way_cv_75_25")
        self.assertFalse(b_small["acceptance_passed"])
        self.assertEqual(b_small["model_status"], "unreliable")

        # Simulated failure in 1 algorithm must NOT abort remaining algorithms
        orig_fit = ml_trainer.G3AlgorithmPipelineEstimator.fit

        def _fail_svm_only(self_est, X, y):
            if self_est.algorithm_name == "SVM (RBF)":
                raise RuntimeError("Simulated SVM solver divergence")
            return orig_fit(self_est, X, y)

        with patch.object(ml_trainer.G3AlgorithmPipelineEstimator, "fit", _fail_svm_only):
            b_resilient, _ = ml_trainer.run_training_pipeline(
                self.fac_cse,
                dataset_id=ing_small["dataset_id"],
                selected_algorithms=["Logistic Regression", "SVM (RBF)", "Decision Tree"],
                validation_strategy="stratified",
                models_dir=self.models_dir,
                db_url=self.db_url,
            )
        self.assertIsNotNone(b_resilient)
        self.assertEqual(b_resilient["completed_count"], 2)
        self.assertEqual(b_resilient["failed_count"], 1)
        self.assertEqual(b_resilient["validation_metrics"]["SVM (RBF)"]["status"], "Failed")
        self.assertIn("Simulated SVM", b_resilient["validation_metrics"]["SVM (RBF)"]["error_message"])

        # Calibration sample floor & confidence suppression verification (<15 refit rows -> uncalibrated + {} probs + 0.0 conf)
        df_tiny = self._make_dataset(n_per_class=5, seed=19)  # 15 rows total -> X_refit = 11 rows (< 15 floor)
        ing_tiny = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "tiny15.csv",
            df_tiny,
            dataset_label="Tiny 15",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing_tiny["saved"])
        b_tiny, tiny_msg = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing_tiny["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            validation_strategy="stratified",
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(b_tiny, tiny_msg)
        self.assertFalse(b_tiny["probabilities_calibrated"])
        tiny_pred = ml_trainer.predict_with_candidate_bundle(
            b_tiny, df_tiny.head(2).drop(columns=["Final_Marks", "Performance_Label"])
        )
        self.assertEqual(tiny_pred["ml_probabilities"].tolist(), [{}, {}])
        self.assertTrue(tiny_pred["confidence"].isna().all())
        self.assertEqual(tiny_pred["confidence_display"].tolist(), ["N/A", "N/A"])
        self.assertTrue(all(len(str(n)) > 5 for n in tiny_pred["confidence_note"].tolist()))

        # Content-based synthetic detection verification: renamed CSV with overwritten Student_IDs
        synth_df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=15)
        synth_df["Student_ID"] = [f"0191CS24{i+1:04d}" for i in range(len(synth_df))]
        ing_renamed_synth = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse,
            "real_department_cohort.csv",
            synth_df,
            dataset_label="Renamed Synthetic Test",
            department_id=self.dept_cse,
            session_id=self.sess_26,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(ing_renamed_synth["saved"])
        self.assertEqual(ing_renamed_synth["source_type"], "synthetic_demo")
        self.assertTrue(ing_renamed_synth["is_synthetic_detected"])
        b_renamed_s, _ = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing_renamed_synth["dataset_id"],
            selected_algorithms=["Logistic Regression"],
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertEqual(b_renamed_s["model_status"], "synthetic_demo")
        elig_r, _ = ml_trainer.validate_model_activation_eligibility(
            self.fac_cse, b_renamed_s["model_id"], db_url=self.db_url
        )
        self.assertFalse(elig_r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
