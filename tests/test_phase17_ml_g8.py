import io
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

import config
from backend import backup_manager
from backend import db as backend_db
from backend import (
    migrations,
    ml_explainer,
    ml_pipeline,
    ml_prediction_service as pred_svc,
    ml_registry,
    ml_validation,
    repositories as repo,
    upload_validator,
)
from backend.models import MLModelRegistry
from ui.shared import dataframe_to_excel_bytes, sanitize_df_for_spreadsheet


class TestPhase17MLPhaseG8(unittest.TestCase):
    """Phase G8 Final ML Integration, Hardening, Restart Persistence, Backup/Restore & Governance Suite."""

    def setUp(self):
        ml_explainer.clear_explainer_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="sp_phase17_g8_")
        self.db_path = os.path.join(self.tmpdir, "test_g8.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        backend_db.reset_engine_cache()
        migrations.run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account("prin_g8", "Pass@123!", "Principal G8", db_url=self.db_url)
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        self.crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)

        self.sess_hist = repo.create_academic_session(self.p_ctx, "2025-26", is_current=False, db_url=self.db_url)
        self.sess_cur = repo.create_academic_session(self.p_ctx, "2026-27", is_current=True, db_url=self.db_url)

        h_c, _ = repo.create_college_user(self.p_ctx, "hod_cse_g8", "Pass@123!", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url)
        self.hod_cse = repo.auth_context_from_user_dict(h_c)
        h_e, _ = repo.create_college_user(self.p_ctx, "hod_ece_g8", "Pass@123!", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url)
        self.hod_ece = repo.auth_context_from_user_dict(h_e)

        self.cls_cse = repo.create_class_group(self.hod_cse, self.crs_cse, "5th", "A", self.sess_cur, "CS-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)

        f1, _ = repo.create_college_user(self.hod_cse, "fac_cse_g8", "Pass@123!", "faculty", "Fac CSE", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(f1)
        self.assign_id = repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)

        for idx, sid in enumerate(["0191CS260001", "0191CS260002", "0191CS260003"], start=1):
            repo.create_or_update_student(self.hod_cse, self.cls_cse, sid, f"CSE Student {idx}", status="active", db_url=self.db_url)

    def tearDown(self):
        ml_explainer.clear_explainer_cache()
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cohort_df(self, n_per_class: int = 25, seed: int = 401) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        rows = []
        idx = 0
        for _ in range(n_per_class):
            for lbl, att_b, i1_b, i2_b, as_b, qz_b, pr_b, pp_b, bk, flo, fhi in (
                ("Good", 91.0, 25.0, 36.0, 9.0, 8.5, 45.0, 84.0, 0, 78.0, 96.0),
                ("Average", 72.0, 17.0, 26.0, 7.0, 6.5, 33.0, 66.0, 1, 53.0, 72.0),
                ("At Risk", 47.0, 8.0, 14.0, 4.0, 3.5, 19.0, 47.0, 2, 24.0, 46.0),
            ):
                idx += 1
                rows.append({
                    "Student_ID": f"0191CS25{seed:03d}{idx:03d}",
                    "Attendance": round(float(np.clip(att_b + rng.normal(0, 4.0), 20, 99)), 1),
                    "Internal_1": round(float(np.clip(i1_b + rng.normal(0, 2.0), 1, 28)), 1),
                    "Internal_2": round(float(np.clip(i2_b + rng.normal(0, 3.0), 2, 42)), 1),
                    "Assignment": round(float(np.clip(as_b + rng.normal(0, 1.0), 1, 10)), 1),
                    "Quiz_Marks": round(float(np.clip(qz_b + rng.normal(0, 1.0), 1, 10)), 1),
                    "Practical": round(float(np.clip(pr_b + rng.normal(0, 4.0), 5, 50)), 1),
                    "Previous_Performance": round(float(np.clip(pp_b + rng.normal(0, 4.0), 25, 97)), 1),
                    "Previous_Backlogs": bk,
                    "Final_Marks": round(float(rng.uniform(flo, fhi)), 1),
                    "Performance_Label": lbl,
                    "Department": "CSE",
                    "Academic_Year": "2025-26",
                    "Academic_Session": "2025-26",
                    "Semester": "5th",
                    "Subject": "Machine Learning",
                })
        return pd.DataFrame(rows)

    def _train_model(self, algo: str = "Random Forest", n_per_class: int = 25, seed: int = 401) -> dict:
        ds = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, f"g8_{algo}_{seed}.csv", self._cohort_df(n_per_class=n_per_class, seed=seed),
            dataset_label=f"G8 {algo}", department_id=self.dept_cse, session_id=self.sess_hist,
            subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertTrue(ds.get("saved"), ds.get("blocking_errors"))
        ml_pipeline.confirm_dataset_provenance(
            self.fac_cse, ds["dataset_id"], True, "Confirmed institutional academic history.", db_url=self.db_url,
        )
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac_cse, dataset_id=ds["dataset_id"], selected_algorithms=[algo],
            training_mode="quick", validation_strategy="stratified",
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(bundle, msg)
        return bundle

    def test_compile_g8_modules(self):
        for rel in (
            "app.py",
            "config.py",
            "backend/backup_manager.py",
            "backend/ml_registry.py",
            "backend/ml_prediction_service.py",
            "backend/ml_explainer.py",
            "backend/upload_validator.py",
            "ui/hod_views.py",
            "ui/principal_views.py",
            "ui/prediction_views.py",
            "ui/ml_training_views.py",
            "ui/upload_views.py",
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_g8_end_to_end_ml_workflow_governance_and_restart_persistence(self):
        # 1. Pre-declare evaluation policy before any ActualResult exists
        pol_set = pred_svc.set_prediction_eval_policy(self.p_ctx, "latest_pre_exam", db_url=self.db_url)
        self.assertEqual(pol_set["selection_rule"], "latest_pre_exam")

        # 2. Train & manually activate historical model (2025-26) deployed explicitly to 2026-27
        b = self._train_model("Random Forest", n_per_class=25, seed=402)
        ml_registry.activate_model(
            self.fac_cse, b["model_id"], "Deploy G8 pilot ML model to 2026-27",
            confirm=True, target_session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        inv = ml_registry.get_registry_inventory(self.fac_cse, verify_artifacts=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertEqual(len(inv["active_models"]), 1)
        self.assertEqual(inv["active_models"][0]["academic_session"], "2025-26")
        self.assertEqual(inv["active_models"][0]["deployed_session"], "2026-27")

        # 3. Run single + batch prediction
        single = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 42, "internal_1": 7, "internal_2": 11, "assignment_marks": 3, "quiz_marks": 3, "practical_marks": 16, "previous_performance": 44, "previous_backlogs": 2},
            data_cutoff_at="2026-11-20 09:00:00",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(single["model_available"])
        self.assertEqual(single["predicted_category"], "At Risk")

        batch_df = pd.DataFrame([
            {"Student_ID": "0191CS260002", "Attendance": 92, "Internal_1": 25, "Internal_2": 37, "Assignment": 9, "Quiz_Marks": 9, "Practical": 45, "Previous_Performance": 85, "Previous_Backlogs": 0},
            {"Student_ID": "0191CS260003", "Attendance": 72, "Internal_1": 17, "Internal_2": 26, "Assignment": 7, "Quiz_Marks": 6, "Practical": 33, "Previous_Performance": 66, "Previous_Backlogs": 1},
        ])
        batch_res = pred_svc.run_batch_student_prediction(
            self.fac_cse, batch_df, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            idempotency_key="g8_e2e_batch_01", data_cutoff_at="2026-11-21 09:00:00",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(batch_res["success"])
        self.assertEqual(batch_res["valid_rows"], 2)
        self.assertEqual(len(batch_res["predictions"]), 2)

        # 4. Global & Local SHAP + What-If Positive Shift + Mentoring Approval
        gx = ml_explainer.compute_global_shap_explanation(
            self.fac_cse, b["model_id"], explained_class="At Risk", max_samples=25,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(gx["available"])

        lx = ml_explainer.explain_individual_prediction(
            self.fac_cse, single["prediction_id"], explained_class="At Risk", persist=True,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(lx["available"])

        wi = ml_explainer.simulate_what_if_scenario(
            self.fac_cse, single["prediction_id"],
            {"attendance": 88, "internal_1": 24, "internal_2": 35, "assignment_marks": 9, "quiz_marks": 8, "practical_marks": 44},
            save_scenario=True, allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(wi["available"])
        self.assertIn(wi["simulated_category"], ("Average", "Good"))

        iv = ml_explainer.create_intervention_from_what_if(
            self.fac_cse, single["prediction_id"], scenario_id=wi["scenario_id"],
            support_goal="Lift attendance & Test 2 readiness", action_plan="Weekly lab coaching + practice sheets",
            follow_up_date="2026-12-05", review_confirmed=True, db_url=self.db_url,
        )
        self.assertGreater(iv["intervention_id"], 0)

        # 5. Reject premature/future examination outcomes, then record genuine past post-exam outcome
        from datetime import datetime, timedelta
        from backend.models import Prediction
        _future_exam_date = (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d")
        _future_rec_ts = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d 10:00:00")
        with self.assertRaises(ValueError):
            pred_svc.record_actual_outcome(
                self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
                student_id_or_code="0191CS260001", final_marks=39.0, actual_category="At Risk",
                target_exam_date=_future_exam_date, db_url=self.db_url,
            )
        with self.assertRaises(ValueError):
            pred_svc.record_actual_outcome(
                self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
                student_id_or_code="0191CS260001", final_marks=39.0, actual_category="At Risk",
                recorded_at=_future_rec_ts, db_url=self.db_url,
            )

        _past_pred_ts = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d 09:00:00")
        _g8_exam_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        with backend_db.get_session(self.db_url) as _s:
            _p = _s.get(Prediction, int(single["prediction_id"]))
            _p.created_at = _past_pred_ts
            _p.data_cutoff_at = _past_pred_ts
        pred_svc.record_actual_outcome(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001", final_marks=39.0, actual_category="At Risk",
            target_exam_date=_g8_exam_date, db_url=self.db_url,
        )
        # Retrospective evaluation policy change must now be BLOCKED
        with self.assertRaises(ValueError):
            pred_svc.set_prediction_eval_policy(self.p_ctx, "earliest_pre_exam", db_url=self.db_url)
        pol_after = pred_svc.get_prediction_eval_policy(self.p_ctx, db_url=self.db_url)
        self.assertFalse(pol_after["can_modify"])

        avp = pred_svc.evaluate_actual_vs_predicted(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur, db_url=self.db_url
        )
        self.assertEqual(avp["metrics"]["sample_count"], 1)

        hod_gov = ml_explainer.get_scoped_xai_governance_summary(self.hod_cse, role_scope="hod", allowed_models_dir=self.models_dir, db_url=self.db_url)
        pri_gov = ml_explainer.get_scoped_xai_governance_summary(self.p_ctx, role_scope="college_admin", allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertGreaterEqual(hod_gov["hypothetical_positive_shifts"], 1)
        self.assertGreaterEqual(pri_gov["hypothetical_positive_shifts"], 1)

        # 6. Simulate server restart persistence (clear engine + XAI caches)
        backend_db.reset_engine_cache()
        ml_explainer.clear_explainer_cache()
        resolved_after = ml_registry.resolve_active_model_for_scope(
            self.fac_cse, self.dept_cse, self.sub_ml, session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertEqual(int(resolved_after["model_record"]["model_id"]), int(b["model_id"]))
        lx_reloaded = ml_explainer.explain_individual_prediction(
            self.fac_cse, single["prediction_id"], explained_class="At Risk", persist=True,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(lx_reloaded["from_cache"])
        self.assertAlmostEqual(lx_reloaded["base_value"], lx["base_value"], places=4)

    def test_g8_revoked_assignment_blocks_cached_xai_retrieval(self):
        b = self._train_model("Logistic Regression", n_per_class=25, seed=405)
        ml_registry.activate_model(
            self.fac_cse, b["model_id"], "Activate LR for revoked-scope cache test",
            confirm=True, target_session_id=self.sess_cur,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        pred = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 68, "internal_1": 16, "internal_2": 24, "assignment_marks": 6, "practical_marks": 30},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        # Populate BOTH Global memory cache and Local DB explanation cache
        self.assertTrue(
            ml_explainer.compute_global_shap_explanation(
                self.fac_cse, b["model_id"], explained_class="At Risk", max_samples=20,
                allowed_models_dir=self.models_dir, db_url=self.db_url,
            )["available"]
        )
        self.assertTrue(
            ml_explainer.explain_individual_prediction(
                self.fac_cse, pred["prediction_id"], explained_class="At Risk", persist=True,
                allowed_models_dir=self.models_dir, db_url=self.db_url,
            )["available"]
        )

        # Revoke Faculty subject assignment -> BOTH cached Global & Local XAI must be denied immediately!
        self.assertTrue(repo.revoke_faculty_assignment(self.hod_cse, self.assign_id, db_url=self.db_url))
        with self.assertRaises(PermissionError):
            ml_explainer.compute_global_shap_explanation(
                self.fac_cse, b["model_id"], explained_class="At Risk", max_samples=20,
                allowed_models_dir=self.models_dir, db_url=self.db_url,
            )
        with self.assertRaises(PermissionError):
            ml_explainer.explain_individual_prediction(
                self.fac_cse, pred["prediction_id"], explained_class="At Risk", persist=True,
                allowed_models_dir=self.models_dir, db_url=self.db_url,
            )

    def test_g8_three_class_support_gate_and_evidence_tiers(self):
        b_small = self._train_model("Decision Tree", n_per_class=25, seed=408)  # 75 rows -> pilot evidence tier
        chk_small = ml_registry.check_model_eligibility(
            self.fac_cse, b_small["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertTrue(chk_small["eligible"])
        self.assertTrue(chk_small["evidence_tier"].startswith("Limited Institutional Evidence"))

        # Remove one required target class ('Good') completely from independent_test.per_class -> MUST block!
        import json
        with backend_db.get_session(self.db_url) as sess:
            reg = sess.get(MLModelRegistry, int(b_small["model_id"]))
            em = json.loads(reg.evaluation_metrics)
            em["independent_test"]["per_class"].pop("Good", None)
            reg.evaluation_metrics = json.dumps(em)

        chk_missing = ml_registry.check_model_eligibility(
            self.fac_cse, b_small["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertFalse(chk_missing["eligible"])
        self.assertTrue(any("Good=0" in r for r in chk_missing["blocking_reasons"]))

        # Train >=120 row dataset (45 * 3 = 135 rows; test 15% = 21 < 30 vs 70*3=210 -> test 32 >= 30) -> Sufficient Evidence
        b_large = self._train_model("Decision Tree", n_per_class=75, seed=409)
        chk_large = ml_registry.check_model_eligibility(
            self.fac_cse, b_large["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertTrue(chk_large["eligible"])
        self.assertEqual(chk_large["evidence_tier"], "Sufficient Institutional Evidence")

    def test_g8_backup_restore_templates_and_spreadsheet_sanitization(self):
        # Back up the active anonymization key (read-only) + model artifact + DB into isolated tmpdir
        key_src = config.DEFAULT_ANON_KEY_PATH
        b = self._train_model("Gaussian Naive Bayes", n_per_class=25, seed=412)

        backup_root = os.path.join(self.tmpdir, "backups")
        bk = backup_manager.create_system_backup(
            backup_root, db_url=self.db_url, models_dir=self.models_dir, key_path=key_src, label="g8_test"
        )
        self.assertEqual(bk["integrity_check"].lower(), "ok")
        self.assertTrue(bk["key_backed_up"])
        self.assertTrue(backup_manager.verify_backup_integrity(bk["backup_dir"])["valid"])

        # Restore cleanly into isolated target directory
        target_db = os.path.join(self.tmpdir, "restored", "edupredict_restored.db")
        target_models = os.path.join(self.tmpdir, "restored", "models")
        target_key = os.path.join(self.tmpdir, "restored", "secrets", "student_anon.key")
        rest = backup_manager.restore_system_backup(
            bk["backup_dir"], target_db_path=target_db, target_models_dir=target_models, target_key_path=target_key
        )
        self.assertTrue(rest["restored"])
        self.assertEqual(rest["integrity_check"].lower(), "ok")
        self.assertTrue(rest["key_consistent"])

        # Tampered backup must be rejected before restore
        snap_db_path = os.path.join(bk["backup_dir"], "database.db")
        with open(snap_db_path, "ab") as fh:
            fh.write(b"TAMPERED")
        self.assertFalse(backup_manager.verify_backup_integrity(bk["backup_dir"])["valid"])
        with self.assertRaises(ValueError):
            backup_manager.restore_system_backup(
                bk["backup_dir"], target_db_path=target_db + ".bad", target_models_dir=target_models, target_key_path=target_key
            )

        # Verify all 6 template suites parse cleanly in both CSV and XLSX
        for raw_bytes, is_xlsx in (
            (ml_validation.get_historical_training_template_bytes("csv"), False),
            (ml_validation.get_historical_training_template_bytes("xlsx"), True),
            (upload_validator.get_sample_template_bytes("csv"), False),
            (upload_validator.get_sample_template_bytes("xlsx"), True),
            (upload_validator.get_attendance_template_bytes("csv"), False),
            (upload_validator.get_attendance_template_bytes("xlsx"), True),
            (upload_validator.get_actual_outcome_template_bytes("csv"), False),
            (upload_validator.get_actual_outcome_template_bytes("xlsx"), True),
            (upload_validator.get_student_enrollment_template_bytes("csv"), False),
            (upload_validator.get_student_enrollment_template_bytes("xlsx"), True),
        ):
            df_t = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl") if is_xlsx else pd.read_csv(io.BytesIO(raw_bytes))
            self.assertFalse(df_t.empty)
        self.assertFalse(ml_validation.generate_synthetic_demo_historical_df(10).empty)

        # Verify spreadsheet formula injection neutralization
        dirty = pd.DataFrame([{"Student_ID": "=CMD|' /C calc'!A0", "Note": "+1+1", "Val": "@SUM(A1:A2)", "Neg": "-2+3"}])
        safe_df = sanitize_df_for_spreadsheet(dirty)
        for col in safe_df.columns:
            self.assertTrue(str(safe_df[col].iloc[0]).startswith("'"))
        xl_bytes = dataframe_to_excel_bytes(dirty, "Sanitized")
        self.assertGreater(len(xl_bytes), 100)

    def test_g8_dept_code_historical_session_and_unauthorized_scope_rejection(self):
        # 1. Scope options must include past institutional sessions (2025-26) alongside active (2026-27)
        scope_opts = ml_pipeline.get_faculty_ml_scope_options(self.fac_cse, db_url=self.db_url)
        sess_names = {s["session_name"] for s in scope_opts["sessions"]}
        self.assertIn("2025-26", sess_names)
        self.assertIn("2026-27", sess_names)

        # 2. Department-code ('CSE') matches assigned 'Computer Science & Engineering' cleanly
        df_ok = self._cohort_df(n_per_class=6, seed=420)
        df_ok["Department"] = "CSE"
        res_ok = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "cse_code_ok.csv", df_ok, dataset_label="Code Match",
            department_id=self.dept_cse, session_id=self.sess_hist, subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertTrue(res_ok.get("saved"), res_ok.get("blocking_errors"))

        # 3. Cross-department CSV ('ECE') under CSE scope MUST fail validation; unauthorized dept_id MUST raise PermissionError
        df_bad_dept = self._cohort_df(n_per_class=6, seed=421)
        df_bad_dept["Department"] = "ECE"
        res_bad = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "cse_wrong_dept.csv", df_bad_dept, dataset_label="Wrong Dept",
            department_id=self.dept_cse, session_id=self.sess_hist, subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertFalse(res_bad.get("saved"))
        self.assertFalse(res_bad["errors_df"].empty)
        self.assertTrue((res_bad["errors_df"]["issue_category"] == "Scope Mismatch").any())

        with self.assertRaises(PermissionError):
            ml_pipeline.ingest_historical_labelled_dataset(
                self.fac_cse, "unauth_ece.csv", df_bad_dept, dataset_label="Unauthorized Dept",
                department_id=self.dept_ece, session_id=self.sess_hist, subject_id=self.sub_ml, db_url=self.db_url,
            )


if __name__ == "__main__":
    unittest.main()
