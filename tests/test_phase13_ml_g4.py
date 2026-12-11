import io
import os
import py_compile
import shutil
import sys
import tempfile
import unittest

import numpy as np
import openpyxl
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import migrations, ml_evaluation, ml_pipeline, ml_trainer, ml_validation
from backend import repositories as repo
from backend.security import hash_password


class TestPhase13MLPhaseG4(unittest.TestCase):
    """Phase G4 verification: Deep Evaluation, ROC/PR, Calibration Guards, Feature Importance, Groups, Exports & RBAC."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="sp_phase13_g4_")
        self.db_path = os.path.join(self.tmpdir, "test_g4.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        backend_db.reset_engine_cache()
        migrations.run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account(
            "prin_g4", "Pass@123!", "Principal G4", db_url=self.db_url
        )
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)
        self.cid = int(self.p_ctx.college_id)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        crs = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.sess_26 = repo.create_academic_session(self.p_ctx, "2025-26", is_current=True, db_url=self.db_url)

        hod_c, _ = repo.create_college_user(
            self.p_ctx, "hod_cse_g4", "Pass@123!", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url
        )
        self.hod_cse = repo.auth_context_from_user_dict(hod_c)

        fac_c, _ = repo.create_college_user(
            self.hod_cse, "fac_cse_g4", "Pass@123!", "faculty", "Fac CSE", db_url=self.db_url
        )
        self.fac_cse = repo.auth_context_from_user_dict(fac_c)

        hod_e, _ = repo.create_college_user(
            self.p_ctx, "hod_ece_g4", "Pass@123!", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url
        )
        hod_ece_ctx = repo.auth_context_from_user_dict(hod_e)
        fac_e, _ = repo.create_college_user(
            hod_ece_ctx, "fac_ece_g4", "Pass@123!", "faculty", "Fac ECE", db_url=self.db_url
        )
        self.fac_ece = repo.auth_context_from_user_dict(fac_e)

        self.cls_cse = repo.create_class_group(self.hod_cse, crs, "5th", "A", self.sess_26, "CS-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, crs, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _realistic_cohort_df(self, n_per_class: int = 30, sessions: list[str] | None = None, seed: int = 101) -> pd.DataFrame:
        sess_list = sessions or ["2025-26"]
        rng = np.random.RandomState(seed)
        rows = []
        idx = 0
        for i in range(n_per_class):
            for tier_lbl, att_b, i1_b, i2_b, as_b, qz_b, pr_b, pp_b, bk_v, fin_b in (
                ("Good", 88.0, 24.0, 36.0, 9.0, 8.5, 44.0, 82.0, 0, 84.0),
                ("Average", 72.0, 17.0, 26.0, 7.0, 6.5, 33.0, 65.0, 1, 64.0),
                ("At Risk", 49.0, 9.0, 14.0, 4.0, 3.5, 20.0, 44.0, 2, 39.0),
            ):
                idx += 1
                s_val = sess_list[((idx - 1) // 3) % len(sess_list)]
                sem_val = "4th" if (idx % 2 == 0) else "5th"
                rows.append({
                    "Student_ID": f"0191CS23{idx:04d}",
                    "Academic_Year": s_val,
                    "Academic_Session": s_val,
                    "Department": "CSE",
                    "Semester": sem_val,
                    "Subject": "Machine Learning",
                    "Attendance": round(float(np.clip(att_b + rng.normal(0, 3.5), 25, 99)), 1),
                    "Internal_1": round(float(np.clip(i1_b + rng.normal(0, 2.0), 2, 28)), 1),
                    "Internal_2": round(float(np.clip(i2_b + rng.normal(0, 2.8), 3, 42)), 1),
                    "Assignment": round(float(np.clip(as_b + rng.normal(0, 0.9), 1, 10)), 1),
                    "Quiz_Marks": round(float(np.clip(qz_b + rng.normal(0, 0.9), 1, 10)), 1),
                    "Practical": round(float(np.clip(pr_b + rng.normal(0, 3.0), 8, 50)), 1),
                    "Previous_Performance": round(float(np.clip(pp_b + rng.normal(0, 5.0), 30, 96)), 1),
                    "Previous_Backlogs": bk_v,
                    "Final_Marks": round(float(np.clip(fin_b + rng.normal(0, 3.0), 15, 98)), 1),
                    "Performance_Label": tier_lbl,
                })
        return pd.DataFrame(rows)

    def test_compile_and_g4_evaluation_curves_importance_groups_and_exports(self):
        for rel in (
            os.path.join("backend", "models.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "ml_evaluation.py"),
            os.path.join("backend", "ml_trainer.py"),
            os.path.join("backend", "ml_pipeline.py"),
            os.path.join("ui", "ml_training_views.py"),
            os.path.join("ui", "hod_views.py"),
            os.path.join("ui", "principal_views.py"),
            os.path.join("ui", "my_classes_views.py"),
            os.path.join("ui", "prediction_views.py"),
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        df = self._realistic_cohort_df(n_per_class=30, seed=101)
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "cse_g4_90.csv", df,
            dataset_label="CSE ML G4 Cohort", department_id=self.dept_cse,
            session_id=self.sess_26, subject_id=self.sub_ml,
            source_type="historical_upload", db_url=self.db_url,
        )
        self.assertTrue(ing["saved"])
        self.assertEqual(ing["source_type"], "historical_upload")

        # Without explicit Faculty provenance confirmation, test fixtures cannot pass production activation gate
        bundle, msg = ml_trainer.run_training_pipeline(
            self.fac_cse,
            dataset_id=ing["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest", "LightGBM", "CatBoost"],
            validation_strategy="stratified",
            models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertIsNotNone(bundle, msg)
        self.assertFalse(bundle["is_active"])
        self.assertTrue(bundle["acceptance_passed"])

        elig_before, reason_before = ml_trainer.validate_model_activation_eligibility(
            self.fac_cse, bundle["model_id"], db_url=self.db_url
        )
        self.assertFalse(elig_before)
        self.assertIn("provenance", reason_before.lower())

        # Confirm institutional provenance (Faculty only) -> now passes production eligibility
        with self.assertRaises(PermissionError):
            ml_pipeline.confirm_dataset_provenance(self.p_ctx, ing["dataset_id"], True, "Principal blocked", db_url=self.db_url)
        prov = ml_pipeline.confirm_dataset_provenance(
            self.fac_cse, ing["dataset_id"], True, "Verified SISTec-R CSE End-Sem records", db_url=self.db_url
        )
        self.assertTrue(prov["provenance_confirmed"])
        elig_after, _ = ml_trainer.validate_model_activation_eligibility(
            self.fac_cse, bundle["model_id"], db_url=self.db_url
        )
        self.assertTrue(elig_after)

        # Verify persisted G4 evaluation payload & authorization
        ev = ml_evaluation.get_model_evaluation_report_data(self.fac_cse, bundle["training_id"], db_url=self.db_url)
        self.assertTrue(ev["production_eligible"])
        self.assertFalse(ev["evaluations_df"].empty)
        self.assertIn("PR-AUC (At-Risk)", ev["evaluations_df"].columns)
        self.assertIn("CV Fold Scores", ev["evaluations_df"].columns)

        art = ev["artifacts"]
        self.assertEqual(art["artifact_version"], "g4_v1")
        self.assertTrue(art["test_curves"]["available"])
        self.assertIsNotNone(art["test_curves"]["macro_roc_auc"])
        self.assertIsNotNone(art["test_curves"]["at_risk_average_precision"])
        self.assertTrue(art["learning_curves"]["available"])
        self.assertGreater(len(art["feature_importance"]["permutation_importances"]), 0)
        self.assertTrue(art["uncertainty_intervals"]["available"])

        # Confusion matrix math check
        tc = art["test_confusion"]
        self.assertEqual(tc["correct_count"] + tc["incorrect_count"], tc["total_samples"])
        self.assertEqual(tc["total_samples"], ev["independent_test"]["test_samples"])

        # Exports (PDF, Excel, CSV)
        pdf_b = ml_evaluation.generate_model_evaluation_pdf_bytes(ev)
        self.assertTrue(pdf_b.startswith(b"%PDF"))
        xlsx_b = ml_evaluation.generate_algorithm_comparison_excel_bytes(ev)
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_b))
        self.assertIn("Algorithm_Comparison", wb.sheetnames)
        self.assertIn("Academic_Groups", wb.sheetnames)
        csv_txt = ml_evaluation.generate_evaluation_csv_bytes(ev).decode("utf-8")
        self.assertIn("Provenance Confirmed: True", csv_txt)

        # HOD & Principal Read-Only Access vs Cross-Dept Block
        ev_hod = ml_evaluation.get_model_evaluation_report_data(self.hod_cse, bundle["training_id"], db_url=self.db_url)
        self.assertEqual(ev_hod["training_id"], bundle["training_id"])
        ev_prin = ml_evaluation.get_model_evaluation_report_data(self.p_ctx, bundle["training_id"], db_url=self.db_url)
        self.assertEqual(ev_prin["training_id"], bundle["training_id"])
        with self.assertRaises(PermissionError):
            ml_evaluation.get_model_evaluation_report_data(self.fac_ece, bundle["training_id"], db_url=self.db_url)

    def test_chronological_calibration_guard_small_groups_and_synthetic_watermark(self):
        # 1a. Chronological 3-session cohort (60 rows -> Val=20 >= 15): uses ONLY strictly forward FrozenEstimator calibration
        df_chron = self._realistic_cohort_df(n_per_class=20, sessions=["2022-23", "2023-24", "2024-25"], seed=202)
        ing_c = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "chron_60.csv", df_chron,
            dataset_label="Chronological 3-Year", department_id=self.dept_cse,
            session_id=self.sess_26, subject_id=self.sub_ml,
            source_type="historical_upload", db_url=self.db_url,
        )
        b_chron, msg_c = ml_trainer.run_training_pipeline(
            self.fac_cse, dataset_id=ing_c["dataset_id"],
            selected_algorithms=["Logistic Regression", "Decision Tree"],
            validation_strategy="chronological",
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(b_chron, msg_c)
        self.assertTrue(b_chron["probabilities_calibrated"])
        self.assertEqual(b_chron["calibration_strategy"], "chronological_forward_val_sigmoid")

        # 1b. Smaller Chronological 3-session cohort (36 rows -> Val=12 < 15): refuses shuffled calibration cleanly
        df_chron_sm = self._realistic_cohort_df(n_per_class=12, sessions=["2022-23", "2023-24", "2024-25"], seed=203)
        ing_cs = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "chron_36.csv", df_chron_sm,
            dataset_label="Chronological Small 36", department_id=self.dept_cse,
            session_id=self.sess_26, subject_id=self.sub_ml,
            source_type="historical_upload", db_url=self.db_url,
        )
        b_chron_sm, msg_cs = ml_trainer.run_training_pipeline(
            self.fac_cse, dataset_id=ing_cs["dataset_id"],
            selected_algorithms=["Logistic Regression", "Decision Tree"],
            validation_strategy="chronological",
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(b_chron_sm, msg_cs)
        self.assertFalse(b_chron_sm["probabilities_calibrated"])
        self.assertEqual(b_chron_sm["calibration_strategy"], "skipped_temporal_leakage_guard")
        ev_c = ml_evaluation.get_model_evaluation_report_data(self.fac_cse, b_chron_sm["training_id"], db_url=self.db_url)
        self.assertEqual(ev_c["artifacts"]["calibration_reliability"]["confidence_status"], "N/A")
        self.assertIsNone(ev_c["artifacts"]["calibration_reliability"]["brier_score"])

        # 2. Group analysis small-group suppression (< 5 records) + N/A unsupported curves unit check
        sub_df = pd.DataFrame([
            {"department_name": "CSE", "semester": "5th", "subject_name": "ML", "academic_session": "2025-26"},
            {"department_name": "CSE", "semester": "5th", "subject_name": "ML", "academic_session": "2025-26"},
            {"department_name": "CSE", "semester": "5th", "subject_name": "ML", "academic_session": "2025-26"},
            {"department_name": "CSE", "semester": "5th", "subject_name": "TinySub", "academic_session": "2025-26"},
            {"department_name": "CSE", "semester": "5th", "subject_name": "TinySub", "academic_session": "2025-26"},
        ])
        grp_res = ml_evaluation.compute_academic_group_performance(
            sub_df, np.array([0, 1, 2, 0, 2]), np.array([0, 1, 2, 0, 2]), min_group_size=5
        )
        sup_rows = [r for r in grp_res["rows"] if r["group"] == "TinySub"]
        self.assertEqual(len(sup_rows), 1)
        self.assertIn("Suppressed", sup_rows[0]["status"])
        self.assertIsNone(sup_rows[0]["accuracy"])

        curves_unavail = ml_evaluation.compute_roc_and_pr_curves(np.array([0, 0, 1]), None, None)
        self.assertFalse(curves_unavail["available"])

        # 3. Synthetic demo dataset permanently blocked from provenance confirmation & watermarked in exports
        synth_df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=20)
        ing_s = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "demo_s.csv", synth_df,
            dataset_label="Synth G4", department_id=self.dept_cse,
            session_id=self.sess_26, subject_id=self.sub_ml,
            source_type="synthetic_demo", db_url=self.db_url,
        )
        with self.assertRaises(PermissionError):
            ml_pipeline.confirm_dataset_provenance(self.fac_cse, ing_s["dataset_id"], True, "Cannot confirm demo", db_url=self.db_url)
        b_s, _ = ml_trainer.run_training_pipeline(
            self.fac_cse, dataset_id=ing_s["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            models_dir=self.models_dir, db_url=self.db_url,
        )
        ev_s = ml_evaluation.get_model_evaluation_report_data(self.fac_cse, b_s["training_id"], db_url=self.db_url)
        self.assertFalse(ev_s["production_eligible"])
        csv_s = ml_evaluation.generate_evaluation_csv_bytes(ev_s).decode("utf-8")
        self.assertIn("WATERMARK: SYNTHETIC DEMONSTRATION DATASET", csv_s)
        wb_s = openpyxl.load_workbook(io.BytesIO(ml_evaluation.generate_algorithm_comparison_excel_bytes(ev_s)))
        ws_sum = wb_s["Run_Summary"]
        self.assertIn("SYNTHETIC DEMONSTRATION", str(ws_sum["B3"].value))


if __name__ == "__main__":
    unittest.main(verbosity=2)
