import io
import os
import py_compile
import shutil
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import ml_pipeline, ml_preprocessing, ml_validation
from backend import repositories as repo
from backend import upload_validator
from backend.migrations import run_migrations
from backend.models import AcademicRecord, ClassGroup, MLTrainingDataset, MLTrainingRecord, Student, Subject, Upload
from ui import faculty_dashboard_views


class TestPhase11MLPhaseG2(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_ml_g2_")
        self.db_path = os.path.join(self.tmpdir, "g2_test.db")
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        p_dict, p_err = repo.register_principal_account(
            "principal_g2", "PrincPass@2026", "Dr. Ayra Principal", db_url=self.db_url
        )
        self.assertIsNone(p_err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)
        self.cid = int(self.p_ctx.college_id)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        self.crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)
        self.sess_id = repo.create_academic_session(self.p_ctx, "2026-27", is_current=True, db_url=self.db_url)

        hod_cse, _ = repo.create_college_user(
            self.p_ctx, "hod_cse_g2", "HodPass@2026", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url
        )
        hod_ece, _ = repo.create_college_user(
            self.p_ctx, "hod_ece_g2", "HodPass@2026", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url
        )
        self.hod_cse = repo.auth_context_from_user_dict(hod_cse)
        self.hod_ece = repo.auth_context_from_user_dict(hod_ece)

        self.cls_cse = repo.create_class_group(self.hod_cse, self.crs_cse, "5th", "A", self.sess_id, "CSE-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.cls_ece = repo.create_class_group(self.hod_ece, self.crs_ece, "5th", "A", self.sess_id, "ECE-5A", db_url=self.db_url)
        self.sub_dsp = repo.create_subject(self.hod_ece, self.crs_ece, "5th", "Digital Signal", "EC501", db_url=self.db_url)

        fac1, _ = repo.create_college_user(self.hod_cse, "fac_cse_g2", "FacPass@2026", "faculty", "Prof. Priyanka", db_url=self.db_url)
        fac2, _ = repo.create_college_user(self.hod_ece, "fac_ece_g2", "FacPass@2026", "faculty", "Prof. ECE", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(fac1)
        self.fac_ece = repo.auth_context_from_user_dict(fac2)
        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_ece, self.fac_ece.user_id, self.cls_ece, self.sub_dsp, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_dependencies_navigation_and_modules_compile(self):
        import catboost
        import lightgbm

        self.assertTrue(hasattr(lightgbm, "LGBMClassifier"))
        self.assertTrue(hasattr(catboost, "CatBoostClassifier"))
        self.assertEqual(
            ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS,
            [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "Gradient Boosting",
                "XGBoost",
                "SVM (RBF)",
                "KNN",
                "Gaussian Naive Bayes",
                "LightGBM",
                "CatBoost",
            ],
        )
        self.assertEqual(
            faculty_dashboard_views.FACULTY_SECTIONS,
            [
                "Dashboard",
                "My Classes",
                "Data Management",
                "Model Training",
                "Performance Prediction",
                "Academic Analytics",
                "Mentoring & Interventions",
                "Reports & History",
                "My Profile & Settings",
            ],
        )
        for rel in (
            os.path.join("backend", "models.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "ml_validation.py"),
            os.path.join("backend", "ml_preprocessing.py"),
            os.path.join("backend", "ml_pipeline.py"),
            os.path.join("backend", "upload_validator.py"),
            os.path.join("ui", "ml_training_views.py"),
            os.path.join("ui", "faculty_dashboard_views.py"),
            os.path.join("ui", "principal_views.py"),
            "app.py",
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_historical_isolation_quiz_separation_and_no_fake_final_marks(self):
        # Classification-only historical cohort (NO Final_Marks column!)
        demo_df = ml_validation.generate_synthetic_demo_historical_df(
            n_per_class=10, seed=101, department="CSE", subject="Machine Learning", semester="5th", academic_session="2026-27"
        )
        class_only_df = demo_df.drop(columns=["Final_Marks"])

        # Quiz must NOT fold into Assignment in either validator
        cmap_cur = upload_validator.detect_column_mapping(list(class_only_df.columns))
        self.assertEqual(cmap_cur["assignment"], "Assignment")
        self.assertEqual(cmap_cur["quiz"], "Quiz_Marks")

        with backend_db.get_session(self.db_url) as s:
            cls_before = s.query(ClassGroup).count()
            subj_before = s.query(Subject).count()
            stu_before = s.query(Student).count()
            up_before = s.query(Upload).count()

        res = ml_pipeline.ingest_historical_labelled_dataset(
            auth_ctx=self.fac_cse,
            file_name="cse_class_only.csv",
            raw_df=class_only_df,
            dataset_label="CSE Class Only",
            department_id=self.dept_cse,
            session_id=self.sess_id,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(res["saved"], res)
        self.assertEqual(res["valid_count"], 30)
        self.assertEqual(res["dataset_version"], 1)

        # Verify operational tables untouched (NO synthetic Archive classes/subjects/students/uploads)
        with backend_db.get_session(self.db_url) as s:
            self.assertEqual(s.query(ClassGroup).count(), cls_before)
            self.assertEqual(s.query(Subject).count(), subj_before)
            self.assertEqual(s.query(Student).count(), stu_before)
            self.assertEqual(s.query(Upload).count(), up_before)
            self.assertEqual(s.query(AcademicRecord).count(), 0)
            self.assertEqual(s.query(MLTrainingDataset).count(), 1)
            self.assertEqual(s.query(MLTrainingRecord).count(), 30)

        # Verify NO 82/62/40 synthetic Final_Marks fabricated; Quiz_Marks preserved separately
        hist_df = ml_pipeline.get_historical_training_dataframe(college_id=self.cid, dataset_id=res["dataset_id"], db_url=self.db_url)
        self.assertEqual(len(hist_df), 30)
        self.assertTrue(hist_df["final_marks"].isna().all())
        self.assertTrue(hist_df["quiz_marks"].notna().all())
        self.assertTrue(hist_df["internal_1"].notna().all())
        self.assertTrue(hist_df["internal_2"].notna().all())

        # Dataset version auto-increments on second upload under same label & flags duplicate hash notice
        res_v2 = ml_pipeline.ingest_historical_labelled_dataset(
            auth_ctx=self.fac_cse,
            file_name="cse_class_only_v2.csv",
            raw_df=class_only_df,
            dataset_label="CSE Class Only",
            department_id=self.dept_cse,
            session_id=self.sess_id,
            subject_id=self.sub_ml,
            source_type="historical_upload",
            db_url=self.db_url,
        )
        self.assertTrue(res_v2["saved"])
        self.assertEqual(res_v2["dataset_version"], 2)
        self.assertTrue(any("duplicate dataset" in w.lower() for w in res_v2["warnings"]))

        # Regression skips cleanly when numerical Final_Marks are absent instead of training on fake placeholders
        bundle, _msg = ml_pipeline.train_historical_models(
            self.fac_cse, college_scope_only=True, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(bundle, _msg)
        self.assertIsNone(bundle["regressor_pipeline"])
        self.assertEqual(bundle["reg_metrics"]["status"], "skipped")

    def test_role_and_department_subject_isolation_for_ml_datasets(self):
        demo_df = ml_validation.generate_synthetic_demo_historical_df(
            n_per_class=8, department="CSE", subject="Machine Learning", academic_session="2026-27"
        )
        # Principal and HOD CANNOT upload historical ML datasets or train models
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.p_ctx, "p.csv", demo_df, dataset_label="Principal Blocked", db_url=self.db_url
            )
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.hod_cse, "h.csv", demo_df, dataset_label="HOD Blocked", db_url=self.db_url
            )
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(self.p_ctx, models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(self.hod_cse, models_dir=self.models_dir, db_url=self.db_url)

        # Faculty assigned only to CSE/ML CANNOT upload to ECE/DSP
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.fac_cse, "wrong_dept.csv", demo_df, department_id=self.dept_ece, db_url=self.db_url
            )
        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.fac_cse, "wrong_subj.csv", demo_df, subject_id=self.sub_dsp, db_url=self.db_url
            )

        # Authorized save -> verify visibility scoping (CSE HOD sees CSE dataset; ECE HOD sees 0; ECE Faculty sees 0)
        ok_res = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "cse_ok.csv", demo_df, dataset_label="CSE Valid",
            department_id=self.dept_cse, session_id=self.sess_id, subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertTrue(ok_res["saved"])

        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.fac_cse, db_url=self.db_url)), 1)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.hod_cse, db_url=self.db_url)), 1)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.p_ctx, db_url=self.db_url)), 1)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.hod_ece, db_url=self.db_url)), 0)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.fac_ece, db_url=self.db_url)), 0)

        # ECE faculty cannot inspect or archive CSE dataset
        with self.assertRaises(PermissionError):
            ml_pipeline.get_ml_training_dataset_details(self.fac_ece, ok_res["dataset_id"], db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_pipeline.set_ml_training_dataset_active(self.fac_ece, ok_res["dataset_id"], False, db_url=self.db_url)

        # Owner can archive and restore dataset cleanly
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ok_res["dataset_id"], False, db_url=self.db_url)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.fac_cse, include_inactive=False, db_url=self.db_url)), 0)
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ok_res["dataset_id"], True, db_url=self.db_url)
        self.assertEqual(len(ml_pipeline.list_ml_training_datasets_df(self.fac_cse, include_inactive=False, db_url=self.db_url)), 1)

    def test_validation_leakage_conflicting_labels_custom_scales_and_templates(self):
        base_df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=8)

        # 1. Target-leakage column rejected explicitly
        leak_df = base_df.copy()
        leak_df["predicted_category"] = "Good"
        res_leak = ml_validation.validate_historical_dataset(leak_df)
        self.assertFalse(res_leak["is_valid"])
        self.assertIn("predicted_category", res_leak["leakage_columns"])
        self.assertTrue(any("leakage" in err.lower() for err in res_leak["blocking_errors"]))

        # 2. Conflicting Performance_Label vs Final_Marks + Attendance detected (NOT overwritten)
        conflict_df = base_df.copy()
        conflict_df.loc[0, "Attendance"] = 92.0
        conflict_df.loc[0, "Final_Marks"] = 88.0
        conflict_df.loc[0, "Performance_Label"] = "At Risk"
        res_conf = ml_validation.validate_historical_dataset(conflict_df)
        self.assertFalse(res_conf["is_valid"])
        self.assertIn("Conflicting Target Label", set(res_conf["errors_df"]["issue_category"]))

        # 3. Custom institutional mark scales (Internal_1 out of 20, Internal_2 out of 30) supported
        custom_df = base_df.copy()
        custom_df["Internal_1"] = (custom_df["Internal_1"] / 28.0) * 20.0
        custom_df["Internal_2"] = (custom_df["Internal_2"] / 42.0) * 30.0
        res_custom = ml_validation.validate_historical_dataset(
            custom_df,
            scale_config={"internal_1_max": 20.0, "internal_2_max": 30.0, "assignment_max": 10.0, "quiz_max": 10.0, "practical_max": 50.0, "final_max": 100.0},
        )
        self.assertTrue(res_custom["is_valid"], res_custom["blocking_errors"])

        # Out-of-scale rejection when marks exceed custom scale
        custom_df_bad = custom_df.copy()
        custom_df_bad.loc[0, "Internal_1"] = 25.0  # > 20 max!
        res_bad_scale = ml_validation.validate_historical_dataset(
            custom_df_bad,
            scale_config={"internal_1_max": 20.0, "internal_2_max": 30.0, "assignment_max": 10.0, "quiz_max": 10.0, "practical_max": 50.0, "final_max": 100.0},
        )
        self.assertFalse(res_bad_scale["is_valid"])
        self.assertIn("Invalid Marks", set(res_bad_scale["errors_df"]["issue_category"]))

        # 4. Templates export cleanly & current prediction template contains zero target columns
        cur_csv = pd.read_csv(io.BytesIO(ml_validation.get_current_prediction_template_bytes("csv")))
        self.assertNotIn("Final_Marks", cur_csv.columns)
        self.assertNotIn("Performance_Label", cur_csv.columns)
        self.assertIn("Quiz_Marks", cur_csv.columns)

        hist_xlsx = pd.read_excel(io.BytesIO(ml_validation.get_historical_training_template_bytes("xlsx")))
        self.assertIn("Quiz_Marks", hist_xlsx.columns)
        self.assertIn("Performance_Label", hist_xlsx.columns)

    def test_all_ten_preprocessing_pipelines_fold_safe_and_missing_optional_fields(self):
        df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=25, seed=77)
        X = ml_preprocessing.prepare_model_input_frame(df, include_context=True)
        y = ml_preprocessing.encode_target_labels(df["Performance_Label"])

        # Simulate split + missing optional quiz_marks & all-NaN previous_performance + unseen categorical at inference
        X_train = X.iloc[:55].copy()
        y_train = y[:55]
        X_test = X.iloc[55:].copy()
        X_test["quiz_pct"] = np.nan
        X_test["previous_performance"] = np.nan
        X_test["department_name"] = "NEW_UNSEEN_DEPT"

        # Fold-only oversampling affects ONLY training fold
        X_res, y_res = ml_preprocessing.apply_fold_resampling(X_train, y_train, strategy="random_oversample", random_state=42)
        self.assertGreaterEqual(len(X_res), len(X_train))

        pipelines = ml_preprocessing.build_all_ten_pipelines(
            n_train_samples=len(X_res),
            n_classes=3,
            categorical_cols=ml_preprocessing.CONTEXT_CATEGORICAL_FEATURES,
        )
        self.assertEqual(len(pipelines), 10)
        for algo_name, pipe in pipelines.items():
            pipe.fit(X_res, y_res)
            probs = pipe.predict_proba(X_test)
            preds = pipe.predict(X_test)
            self.assertEqual(probs.shape, (len(X_test), 3), f"{algo_name} shape mismatch")
            self.assertEqual(len(preds), len(X_test))
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-4), f"{algo_name} probs not normalized")

        # Separate regressor pipeline runs cleanly when numeric Final_Marks exist
        reg_pipe = ml_preprocessing.build_regression_pipeline(categorical_cols=ml_preprocessing.CONTEXT_CATEGORICAL_FEATURES)
        reg_pipe.fit(X_train, df.iloc[:55]["Final_Marks"])
        reg_out = reg_pipe.predict(X_test)
        self.assertEqual(len(reg_out), len(X_test))

        # Native categorical prep works cleanly too
        native_df, cat_cols, med = ml_preprocessing.prepare_native_categorical_frame(
            X_train, categorical_cols=ml_preprocessing.CONTEXT_CATEGORICAL_FEATURES
        )
        self.assertEqual(set(cat_cols), set(ml_preprocessing.CONTEXT_CATEGORICAL_FEATURES))
        self.assertTrue(len(med) == len(ml_preprocessing.CORE_NUMERIC_FEATURES))
        self.assertGreater(ml_preprocessing.compute_feature_completeness_pct(df), 90.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
