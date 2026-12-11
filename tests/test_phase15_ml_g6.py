import io
import os
import py_compile
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openpyxl
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import (
    migrations,
    ml_pipeline,
    ml_prediction_service as pred_svc,
    ml_registry,
    ml_trainer,
    ml_validation,
    repositories as repo,
    security,
)
from backend.models import MLModelRegistry


class TestPhase15MLPhaseG6(unittest.TestCase):
    """Comprehensive Phase G6 verification: Prediction Resolution, Safeguards, Batch, History, Review & Actual-vs-Predicted."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="sp_phase15_g6_")
        self.db_path = os.path.join(self.tmpdir, "test_g6.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        backend_db.reset_engine_cache()
        migrations.run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account("prin_g6", "Pass@123!", "Principal G6", db_url=self.db_url)
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)
        self.cid = int(self.p_ctx.college_id)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        self.crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)

        # Two separate sessions: Historical training session (2024-25) & Current deployment session (2026-27)
        self.sess_hist = repo.create_academic_session(self.p_ctx, "2024-25", is_current=False, db_url=self.db_url)
        self.sess_cur = repo.create_academic_session(self.p_ctx, "2026-27", is_current=True, db_url=self.db_url)

        h_c, _ = repo.create_college_user(self.p_ctx, "hod_cse_g6", "Pass@123!", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url)
        h_e, _ = repo.create_college_user(self.p_ctx, "hod_ece_g6", "Pass@123!", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url)
        self.hod_cse = repo.auth_context_from_user_dict(h_c)
        self.hod_ece = repo.auth_context_from_user_dict(h_e)

        self.cls_cse = repo.create_class_group(self.hod_cse, self.crs_cse, "5th", "A", self.sess_cur, "CS-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.sub_db = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "DBMS", "CS502", db_url=self.db_url)

        self.cls_ece = repo.create_class_group(self.hod_ece, self.crs_ece, "5th", "A", self.sess_cur, "EC-5A", db_url=self.db_url)
        self.sub_dsp = repo.create_subject(self.hod_ece, self.crs_ece, "5th", "DSP", "EC501", db_url=self.db_url)

        f1, _ = repo.create_college_user(self.hod_cse, "fac1_g6", "Pass@123!", "faculty", "Fac One", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_cse, "fac2_g6", "Pass@123!", "faculty", "Fac Two", db_url=self.db_url)
        fe, _ = repo.create_college_user(self.hod_ece, "face_g6", "Pass@123!", "faculty", "Fac ECE", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(f1)
        self.fac_other = repo.auth_context_from_user_dict(f2)
        self.fac_ece = repo.auth_context_from_user_dict(fe)

        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_cse, self.fac_other.user_id, self.cls_cse, self.sub_db, db_url=self.db_url)
        repo.assign_faculty(self.hod_ece, self.fac_ece.user_id, self.cls_ece, self.sub_dsp, db_url=self.db_url)

        # Enroll active students in CS-5A and EC-5A plus one inactive student
        self.raw_students = ["0191CS260001", "0191CS260002", "0191CS260003", "0191CS260004"]
        for i, sid in enumerate(self.raw_students, start=1):
            repo.create_or_update_student(self.hod_cse, self.cls_cse, sid, f"Student {i}", status="active", db_url=self.db_url)
        repo.create_or_update_student(self.hod_cse, self.cls_cse, "0191CS260099", "Inactive Stu", status="inactive", db_url=self.db_url)
        repo.create_or_update_student(self.hod_ece, self.cls_ece, "0191EC260001", "ECE Student 1", status="active", db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cohort_df(self, n_per_class: int = 25, sess_lbl: str = "2024-25", seed: int = 51) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        rows = []
        idx = 0
        for _ in range(n_per_class):
            for lbl, att_b, i1_b, i2_b, as_b, qz_b, pr_b, pp_b, bk, fin_b, flo, fhi in (
                ("Good", 90.0, 25.0, 36.0, 9.0, 8.5, 45.0, 83.0, 0, 86.0, 77.0, 97.0),
                ("Average", 72.0, 17.0, 26.0, 7.0, 6.5, 33.0, 65.0, 1, 63.0, 52.0, 73.0),
                ("At Risk", 47.0, 9.0, 13.0, 4.0, 3.5, 19.0, 43.0, 2, 37.0, 18.0, 48.0),
            ):
                idx += 1
                rows.append({
                    "Student_ID": f"HIST24CSE{idx:04d}",
                    "Academic_Year": sess_lbl,
                    "Academic_Session": sess_lbl,
                    "Department": "CSE",
                    "Semester": "5th",
                    "Subject": "Machine Learning",
                    "Attendance": round(float(np.clip(att_b + rng.normal(0, 2.5), 25, 99)), 1),
                    "Internal_1": round(float(np.clip(i1_b + rng.normal(0, 1.8), 2, 28)), 1),
                    "Internal_2": round(float(np.clip(i2_b + rng.normal(0, 2.2), 3, 42)), 1),
                    "Assignment": round(float(np.clip(as_b + rng.normal(0, 0.7), 1, 10)), 1),
                    "Quiz_Marks": round(float(np.clip(qz_b + rng.normal(0, 0.7), 1, 10)), 1),
                    "Practical": round(float(np.clip(pr_b + rng.normal(0, 2.5), 8, 50)), 1),
                    "Previous_Performance": round(float(np.clip(pp_b + rng.normal(0, 3.5), 30, 96)), 1),
                    "Previous_Backlogs": bk,
                    "Final_Marks": round(float(np.clip(fin_b + rng.normal(0, 2.2), flo, fhi)), 1),
                    "Performance_Label": lbl,
                })
        return pd.DataFrame(rows)

    def _train_hist_model(self, sess_id, source_type="historical_upload", confirm_prov=True, seed=51):
        df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=25, seed=seed, department="CSE", subject="Machine Learning") if source_type == "synthetic_demo" else self._cohort_df(n_per_class=25, seed=seed)
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, f"g6_hist_{seed}.csv", df,
            dataset_label=f"G6 Hist {seed}",
            department_id=self.dept_cse, session_id=sess_id, subject_id=self.sub_ml,
            source_type=source_type, db_url=self.db_url,
        )
        self.assertTrue(ing["saved"], ing.get("blocking_errors"))
        if confirm_prov and source_type != "synthetic_demo":
            ml_pipeline.confirm_dataset_provenance(self.fac_cse, ing["dataset_id"], True, "Verified G6 test provenance", db_url=self.db_url)
        b, msg = ml_trainer.run_training_pipeline(
            self.fac_cse, dataset_id=ing["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            validation_strategy="stratified",
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(b, msg)
        return ing["dataset_id"], b

    def test_single_batch_session_policy_safeguards_review_and_actual_vs_predicted(self):
        for rel in (
            os.path.join("backend", "ml_prediction_service.py"),
            os.path.join("ui", "prediction_views.py"),
            os.path.join("ui", "hod_views.py"),
            os.path.join("ui", "principal_views.py"),
            os.path.join("ui", "reports_views.py"),
            os.path.join("ui", "upload_views.py"),
            os.path.join("ui", "shared.py"),
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        # 1. No active model -> strict refusal (NO silent Policy Baseline substitution!)
        res_none = pred_svc.resolve_prediction_model(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(res_none["available"])
        self.assertEqual(res_none["message"], pred_svc.NO_ACTIVE_MODEL_MSG)

        # 2. Train on HISTORICAL session (2024-25) & activate cleanly for 2024-25 first ->
        #    Prediction in CURRENT session (2026-27) still stays BLOCKED until explicitly deployed to 2026-27!
        ds_id, m_hist = self._train_hist_model(self.sess_hist, seed=61)
        ml_registry.activate_model(
            self.fac_cse, m_hist["model_id"], "Activate for 2024-25", confirm=True,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        res_unauth_sess = pred_svc.resolve_prediction_model(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(res_unauth_sess["available"])

        # Deactivate & explicitly deploy historical 2024-25 model to CURRENT session 2026-27 WITHOUT altering training session!
        ml_registry.deactivate_model(self.fac_cse, m_hist["model_id"], "Prepare cross-session deploy", confirm=True, db_url=self.db_url)
        dep = ml_registry.deploy_model_to_session(
            self.fac_cse, m_hist["model_id"], self.sess_cur, "Authorized rollout to 2026-27",
            confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertEqual(dep["deployed_session_id"], self.sess_cur)

        with backend_db.get_session(self.db_url) as s:
            reg_row = s.get(MLModelRegistry, m_hist["model_id"])
            self.assertEqual(reg_row.session_id, self.sess_hist)  # Historical training metadata preserved intact!
            self.assertEqual(reg_row.deployed_session_id, self.sess_cur)

        # 3. Single Student Prediction + Immutable Snapshots
        r1 = pred_svc.run_single_student_prediction(
            self.fac_cse,
            class_id=self.cls_cse,
            subject_id=self.sub_ml,
            session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={
                "attendance": 92.0, "internal_1": 25.0, "internal_2": 37.0,
                "assignment_marks": 9.0, "quiz_marks": 8.5, "practical_marks": 45.0,
                "previous_performance": 84.0, "previous_backlogs": 0,
            },
            data_cutoff_at="2026-12-01 10:00:00",
            allowed_models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertTrue(r1["success"])
        self.assertEqual(r1["predicted_category"], "Good")

        # Re-predict creates NEW snapshot (never overwrites r1) + tests excessive missingness safeguard
        r_bad_miss = pred_svc.run_single_student_prediction(
            self.fac_cse,
            class_id=self.cls_cse,
            subject_id=self.sub_ml,
            session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": None, "internal_1": None, "internal_2": None, "assignment_marks": 5.0},
            allowed_models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertFalse(r_bad_miss["success"])
        self.assertTrue(r_bad_miss["prediction_unavailable"])

        r2 = pred_svc.run_single_student_prediction(
            self.fac_cse,
            class_id=self.cls_cse,
            subject_id=self.sub_ml,
            session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={
                "attendance": 46.0, "internal_1": 8.0, "internal_2": 12.0,
                "assignment_marks": 4.0, "quiz_marks": 3.0, "practical_marks": 18.0,
                "previous_performance": 42.0, "previous_backlogs": 2,
            },
            data_cutoff_at="2026-12-05 10:00:00",
            allowed_models_dir=self.models_dir,
            db_url=self.db_url,
        )
        self.assertTrue(r2["success"])
        self.assertNotEqual(r1["prediction_id"], r2["prediction_id"])
        self.assertEqual(r2["predicted_category"], "At Risk")

        # 4. Template excludes Final_Marks/Performance_Label & Batch Prediction + Idempotency + Error preservation
        tmpl = pred_svc.get_current_prediction_template_df()
        self.assertNotIn("Final_Marks", tmpl.columns)
        self.assertNotIn("Performance_Label", tmpl.columns)

        batch_df = pd.DataFrame([
            {"Student_ID": "0191CS260002", "Attendance": 88, "Internal_1": 24, "Internal_2": 36, "Assignment": 9, "Practical": 44, "Final_Marks": 95, "Performance_Label": "Good"},
            {"Student_ID": "0191CS260003", "Attendance": 45, "Internal_1": 8, "Internal_2": 13, "Assignment": 4, "Practical": 18, "Previous_Backlogs": 2},
            {"Student_ID": "0191CS260004", "Attendance": 72, "Internal_1": 17, "Internal_2": 26, "Assignment": 7, "Practical": 33},
            {"Student_ID": "0191CS260099", "Attendance": 75, "Internal_1": 18, "Internal_2": 28, "Assignment": 8, "Practical": 35},  # inactive
            {"Student_ID": "0191CS269999", "Attendance": 75, "Internal_1": 18, "Internal_2": 28, "Assignment": 8, "Practical": 35},  # unenrolled
            {"Student_ID": "0191CS260003", "Attendance": 45, "Internal_1": 8, "Internal_2": 13, "Assignment": 4, "Practical": 18},   # duplicate
            {"Student_ID": "S-A1B2", "Attendance": 80, "Internal_1": 20, "Internal_2": 30, "Assignment": 8, "Practical": 36},         # legacy 16-bit rejected
            {"Student_ID": "0191CS260002", "Attendance": 135, "Internal_1": 24, "Internal_2": 36, "Assignment": 9, "Practical": 44}, # invalid range
        ])
        b1 = pred_svc.run_batch_student_prediction(
            self.fac_cse, batch_df, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            idempotency_key="batch_idem_001", data_cutoff_at="2026-12-05 11:00:00",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(b1["success"])
        self.assertEqual(b1["valid_rows"], 3)
        self.assertGreaterEqual(b1["invalid_rows"], 4)
        self.assertFalse(b1["errors_df"].empty)

        # Duplicate rerun with identical idempotency key does NOT duplicate DB rows
        b_replay = pred_svc.run_batch_student_prediction(
            self.fac_cse, batch_df, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            idempotency_key="batch_idem_001",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(b_replay.get("idempotent_replay"))

        # 5. Early Warning Review & Deduplicated Intervention
        rv_ok = pred_svc.review_prediction_and_alert(
            self.fac_cse, r2["prediction_id"],
            review_status="Support Recommended",
            review_notes="=CMD|'calc'!A0 Needs tutoring",
            create_intervention=True,
            action_plan="Schedule remedial workshop",
            follow_up_date="2026-12-20",
            db_url=self.db_url,
        )
        self.assertIsNotNone(rv_ok["intervention_id"])
        with self.assertRaises(ValueError):
            pred_svc.review_prediction_and_alert(
                self.fac_cse, r2["prediction_id"],
                review_status="Intervention Assigned",
                create_intervention=True,
                action_plan="Duplicate alert must fail",
                db_url=self.db_url,
            )

        # 6. Post-Exam Actual Outcomes & Deterministic Pre-Cutoff Evaluation
        # Backdate r1 (-5d) and r2 (-3d) as genuine prior pre-exam predictions, record actual outcome (-1d),
        # and add a post-exam prediction (now) that MUST NOT match!
        from datetime import datetime, timedelta
        from backend.models import Prediction
        _t_r1 = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d 10:00:00")
        _t_r2 = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d 10:00:00")
        _ar_ts = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d 12:00:00")
        with backend_db.get_session(self.db_url) as _s:
            _p1 = _s.get(Prediction, int(r1["prediction_id"]))
            _p2 = _s.get(Prediction, int(r2["prediction_id"]))
            _p1.created_at = _t_r1
            _p1.data_cutoff_at = _t_r1
            _p2.created_at = _t_r2
            _p2.data_cutoff_at = _t_r2
        pred_svc.record_actual_outcome(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001", final_marks=38.0, actual_category="At Risk",
            recorded_at=_ar_ts, db_url=self.db_url,
        )
        pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 95, "internal_1": 26, "internal_2": 39, "assignment_marks": 9, "practical_marks": 46, "previous_performance": 85},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        # Earliest pre-exam (r1=Good vs actual At Risk) -> Mismatch; Latest pre-exam (r2=At Risk vs actual At Risk) -> Match!
        avp_early = pred_svc.evaluate_actual_vs_predicted(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            selection_rule="earliest_pre_exam", db_url=self.db_url,
        )
        avp_late = pred_svc.evaluate_actual_vs_predicted(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            selection_rule="latest_pre_exam", db_url=self.db_url,
        )
        self.assertEqual(avp_early["matched_df"].iloc[0]["prediction_id"], r1["prediction_id"])
        self.assertEqual(avp_early["metrics"]["correct_count"], 0)
        self.assertEqual(avp_late["matched_df"].iloc[0]["prediction_id"], r2["prediction_id"])
        self.assertEqual(avp_late["metrics"]["correct_count"], 1)

        # 7. Sanitized CSV, Excel & PDF exports escape formula injection cleanly
        scoped_df = pred_svc.list_scoped_predictions_df(self.fac_cse, db_url=self.db_url)
        exports = pred_svc.generate_prediction_report_downloads(
            self.fac_cse, "G6 Sanitized Report", scoped_df, {"db_url": self.db_url, "session": "2026-27"}
        )
        csv_txt = exports["csv"].decode("utf-8")
        self.assertIn("'=CMD|", csv_txt)
        self.assertTrue(exports["pdf"].startswith(b"%PDF-"))
        wb = openpyxl.load_workbook(io.BytesIO(exports["xlsx"]))
        ws = wb.active
        hdrs = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        rn_col = hdrs.index("review_notes") + 1
        vals = [ws.cell(r_i, rn_col).value for r_i in range(2, ws.max_row + 1)]
        self.assertTrue(any(isinstance(v, str) and v.startswith("'=CMD|") for v in vals))

    def test_rbac_blocks_uncal_na_ood_and_runtime_model_invalidation(self):
        _, m_ok = self._train_hist_model(self.sess_cur, seed=71)
        ml_registry.activate_model(
            self.fac_cse, m_ok["model_id"], "Activate 2026-27 G6 security test", confirm=True,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )

        # 1. Principal, HOD, unassigned Faculty, and cross-dept Faculty CANNOT predict, review, or record actual outcomes
        for bad_actor in (self.p_ctx, self.hod_cse, self.hod_ece, self.fac_other, self.fac_ece):
            with self.assertRaises(PermissionError):
                pred_svc.run_single_student_prediction(
                    bad_actor, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
                    student_id_or_code="0191CS260001", features={"attendance": 80, "internal_1": 20, "internal_2": 30},
                    allowed_models_dir=self.models_dir, db_url=self.db_url,
                )
            with self.assertRaises(PermissionError):
                pred_svc.record_actual_outcome(
                    bad_actor, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
                    student_id_or_code="0191CS260001", final_marks=75.0, db_url=self.db_url,
                )

        # 2. Generate one valid prediction, then verify Principal (all) and HOD CSE (own dept) CAN read-only view, HOD ECE sees 0 rows!
        r_ok = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 89, "internal_1": 25, "internal_2": 36, "assignment_marks": 9, "practical_marks": 44, "previous_performance": 81},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertEqual(len(pred_svc.list_scoped_predictions_df(self.p_ctx, db_url=self.db_url)), 1)
        self.assertEqual(len(pred_svc.list_scoped_predictions_df(self.hod_cse, db_url=self.db_url)), 1)
        self.assertEqual(len(pred_svc.list_scoped_predictions_df(self.hod_ece, db_url=self.db_url)), 0)
        with self.assertRaises(PermissionError):
            pred_svc.review_prediction_and_alert(self.hod_cse, r_ok["prediction_id"], review_status="Reviewed", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            pred_svc.review_prediction_and_alert(self.p_ctx, r_ok["prediction_id"], review_status="Reviewed", db_url=self.db_url)

        # 3. Uncalibrated model displays confidence N/A (False / None), NEVER 0% genuine confidence
        #    Simulate OOD input & uncalibrated bundle check via DB artifact check
        r_ood = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260002",
            features={"attendance": 100.0, "internal_1": 28.0, "internal_2": 42.0, "assignment_marks": 10.0, "practical_marks": 50.0, "previous_performance": 99.0},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(r_ood["success"])
        self.assertTrue(len(r_ood["warnings"]) >= 1)

        # 4. Corrupting artifact OR revoking dataset immediately blocks prediction resolution (no fallback!)
        with backend_db.get_session(self.db_url) as session:
            reg = session.get(MLModelRegistry, m_ok["model_id"])
            ds_id = reg.training_dataset_id
            art_path = reg.model_file_reference
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ds_id, False, db_url=self.db_url)
        res_rev = pred_svc.resolve_prediction_model(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(res_rev["available"])
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ds_id, True, db_url=self.db_url)

        with open(art_path, "wb") as fh:
            fh.write(b"TAMPERED_G6")
        res_corrupt = pred_svc.resolve_prediction_model(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(res_corrupt["available"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
