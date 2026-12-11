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
from backend import (
    migrations,
    ml_explainer,
    ml_pipeline,
    ml_prediction_service as pred_svc,
    ml_preprocessing,
    ml_registry,
    ml_trainer,
    ml_validation,
    repositories as repo,
)
from backend.models import MLModelRegistry, PredictionExplanation, WhatIfScenario


class TestPhase16MLPhaseG7(unittest.TestCase):
    """Comprehensive Phase G6 reliability + Phase G7 Explainable AI & What-If Verification."""

    def setUp(self):
        ml_explainer.clear_explainer_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="sp_phase16_g7_")
        self.db_path = os.path.join(self.tmpdir, "test_g7.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        backend_db.reset_engine_cache()
        migrations.run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account("prin_g7", "Pass@123!", "Principal G7", db_url=self.db_url)
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        self.crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        self.crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)

        self.sess_cur = repo.create_academic_session(self.p_ctx, "2026-27", is_current=True, db_url=self.db_url)
        h_c, _ = repo.create_college_user(self.p_ctx, "hod_cse_g7", "Pass@123!", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url)
        self.hod_cse = repo.auth_context_from_user_dict(h_c)
        h_e, _ = repo.create_college_user(self.p_ctx, "hod_ece_g7", "Pass@123!", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url)
        self.hod_ece = repo.auth_context_from_user_dict(h_e)

        self.cls_cse = repo.create_class_group(self.hod_cse, self.crs_cse, "5th", "A", self.sess_cur, "CS-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, self.crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.cls_ece = repo.create_class_group(self.hod_ece, self.crs_ece, "5th", "A", self.sess_cur, "EC-5A", db_url=self.db_url)
        self.sub_dsp = repo.create_subject(self.hod_ece, self.crs_ece, "5th", "DSP", "EC501", db_url=self.db_url)

        f1, _ = repo.create_college_user(self.hod_cse, "fac_cse_g7", "Pass@123!", "faculty", "Fac CSE", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_ece, "fac_ece_g7", "Pass@123!", "faculty", "Fac ECE", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(f1)
        self.fac_ece = repo.auth_context_from_user_dict(f2)

        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_ece, self.fac_ece.user_id, self.cls_ece, self.sub_dsp, db_url=self.db_url)

        for idx, sid in enumerate(["0191CS260001", "0191CS260002"], start=1):
            repo.create_or_update_student(self.hod_cse, self.cls_cse, sid, f"CSE Student {idx}", status="active", db_url=self.db_url)

    def tearDown(self):
        ml_explainer.clear_explainer_cache()
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cohort_df(self, n_per_class: int = 25, seed: int = 101) -> pd.DataFrame:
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
                    "Student_ID": f"0191CS24{seed:03d}{idx:03d}",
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
                    "Academic_Year": "2026-27",
                    "Academic_Session": "2026-27",
                    "Semester": "5th",
                    "Subject": "Machine Learning",
                })
        return pd.DataFrame(rows)

    def _train_model(self, algo: str, seed: int = 101, include_ctx: bool = False) -> dict:
        ds = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, f"g7_{algo}_{seed}.csv", self._cohort_df(25, seed=seed),
            dataset_label=f"G7 {algo}", department_id=self.dept_cse, session_id=self.sess_cur,
            subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertTrue(ds.get("saved"), ds.get("blocking_errors"))
        ml_pipeline.confirm_dataset_provenance(
            self.fac_cse, ds["dataset_id"], True,
            "Verified institutional cohort.", db_url=self.db_url,
        )
        bundle, msg = ml_pipeline.train_historical_models(
            self.fac_cse, dataset_id=ds["dataset_id"],
            selected_algorithms=[algo], training_mode="quick",
            validation_strategy="stratified",
            use_categorical_context=include_ctx,
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(bundle, msg)
        return bundle

    def test_compile_all_phase_g7_modules(self):
        for rel in (
            "backend/models.py",
            "backend/migrations.py",
            "backend/ml_registry.py",
            "backend/ml_pipeline.py",
            "backend/ml_prediction_service.py",
            "backend/ml_explainer.py",
            "backend/repositories.py",
            "ui/ml_training_views.py",
            "ui/prediction_views.py",
            "ui/mentoring_views.py",
            "ui/hod_views.py",
            "ui/principal_views.py",
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_g6_remaining_reliability_safeguards(self):
        # 1. Policy Baseline never mimics ML confidence and respects unscoped isolation
        sample_df = pd.DataFrame([{"attendance": 55.0, "internal_1": 10.0, "internal_2": 14.0, "assignment": 5.0, "practical": 20.0, "overall_score": 44.0}])
        pol_df, mid, bun = ml_pipeline.apply_active_model_or_policy(
            sample_df, college_id=int(self.p_ctx.college_id), department_id=self.dept_cse,
            subject_id=self.sub_ml, session_id=self.sess_cur, models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNone(mid)
        self.assertIsNone(bun)
        self.assertEqual(pol_df.iloc[0]["ml_predicted_category"], "Policy Baseline")
        self.assertFalse(bool(pol_df.iloc[0]["confidence_available"]))

        # 2. Principal-locked institutional Actual-vs-Predicted selection rule
        with self.assertRaises(PermissionError):
            pred_svc.set_prediction_eval_policy(self.fac_cse, "earliest_pre_exam", db_url=self.db_url)
        pred_svc.set_prediction_eval_policy(self.p_ctx, "earliest_pre_exam", db_url=self.db_url)
        self.assertEqual(pred_svc.get_prediction_eval_policy(self.fac_cse, db_url=self.db_url)["selection_rule"], "earliest_pre_exam")

        # 3. target_exam_date stricter than recorded_at blocks post-exam prediction leakage
        b1 = self._train_model("Random Forest", seed=201)
        ml_registry.activate_model(self.fac_cse, b1["model_id"], "Activate G6 target_exam_date test", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        from datetime import datetime, timedelta
        from backend.models import Prediction
        _t_pre = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d 09:00:00")
        _t_exam_date = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")
        _post_cutoff = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d 09:00:00")
        _rec_at = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d 10:00:00")
        r_pre = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 90, "internal_1": 25, "internal_2": 36, "assignment_marks": 9, "practical_marks": 44, "previous_performance": 84},
            data_cutoff_at=_t_pre, allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        r_post_exam_before_entry = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 45, "internal_1": 8, "internal_2": 12, "assignment_marks": 3, "practical_marks": 18, "previous_performance": 45},
            data_cutoff_at=_post_cutoff, allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        with backend_db.get_session(self.db_url) as _s:
            _s.get(Prediction, int(r_pre["prediction_id"])).created_at = _t_pre
            _s.get(Prediction, int(r_post_exam_before_entry["prediction_id"])).created_at = _post_cutoff
        # Switch policy BEFORE recording outcomes (retrospective changes after ActualResult exist are blocked)
        pred_svc.set_prediction_eval_policy(self.p_ctx, "latest_pre_exam", db_url=self.db_url)
        # Actual exam occurred -3d, DB entry -1d -> _post_cutoff (-2d, after exam!) MUST still be excluded!
        pred_svc.record_actual_outcome(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001", final_marks=38.0, actual_category="At Risk",
            target_exam_date=_t_exam_date, recorded_at=_rec_at, db_url=self.db_url,
        )
        # Attempting retrospective policy switch once ActualResult exists must be blocked
        with self.assertRaises(ValueError):
            pred_svc.set_prediction_eval_policy(self.p_ctx, "earliest_pre_exam", db_url=self.db_url)
        # Evaluates strictly under pre-declared 'latest_pre_exam' -> picks r_pre (2026-12-01), NOT r_post_exam_before_entry!
        avp = pred_svc.evaluate_actual_vs_predicted(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur, db_url=self.db_url,
        )
        self.assertEqual(avp["matched_df"].iloc[0]["prediction_id"], r_pre["prediction_id"])
        self.assertEqual(avp["matched_df"].iloc[0]["outcome_category_basis"], "verified_exam_grade")

        # 4. Per-class independent test support sufficiency check (<2 per class blocked)
        with backend_db.get_session(self.db_url) as sess:
            reg = sess.get(MLModelRegistry, int(b1["model_id"]))
            import json
            em = json.loads(reg.evaluation_metrics)
            em["independent_test"]["per_class"]["At Risk"]["support"] = 1
            reg.evaluation_metrics = json.dumps(em)
        status_chk = ml_registry.check_model_eligibility(self.fac_cse, b1["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(status_chk["eligible"])
        self.assertTrue(any("per-class support insufficient" in r.lower() for r in status_chk["blocking_reasons"]))

    def test_all_10_algorithms_global_shap_and_ohe_aggregation(self):
        # Train & verify Global SHAP across ALL 10 classification algorithms (including additivity & no PII leakage)
        model_ids = []
        for idx, algo in enumerate(ml_preprocessing.ALL_CLASSIFICATION_ALGORITHMS):
            b = self._train_model(algo, seed=300 + idx)
            mid = int(b["model_id"])
            model_ids.append(mid)
            want_inter = algo in ("Random Forest", "Decision Tree", "XGBoost")
            gx = ml_explainer.compute_global_shap_explanation(
                self.fac_cse, mid, explained_class="At Risk", max_samples=24,
                include_interactions=want_inter,
                compare_model_ids=[model_ids[0]] if idx == 2 else None,
                allowed_models_dir=self.models_dir, db_url=self.db_url,
            )
            self.assertTrue(gx["available"], f"{algo} global SHAP failed: {gx.get('reason')}")
            self.assertTrue(gx["additivity_verified"], f"{algo} additivity exceeded tol: {gx['max_additivity_delta']}")
            self.assertEqual(len(gx["importance_rows"]), 8, f"{algo} did not preserve all 8 academic features")
            self.assertIn("Good", gx["class_specific_importance"])
            self.assertIn("At Risk", gx["class_specific_importance"])
            # Never expose raw student codes in global beeswarm / heatmap outputs
            bw_json = str(gx["beeswarm_points"]) + str(gx["heatmap_rows"])
            self.assertNotIn("0191CS", bw_json)
            if want_inter:
                self.assertIsNotNone(gx["interaction_matrix"], f"{algo} should expose TreeExplainer interaction matrix")
            if idx == 2:
                self.assertGreater(len(gx["version_comparison_rows"]), 0)

        # Verify categorical OneHotEncoded aggregation returns original context source features cleanly
        df_ctx = self._cohort_df(25, seed=350)
        df_ctx["Department"] = ["CSE" if i % 2 == 0 else "CSE-AI" for i in range(len(df_ctx))]
        ds_ctx = ml_pipeline.ingest_historical_labelled_dataset(
            self.fac_cse, "g7_ctx_350.csv", df_ctx, dataset_label="G7 Context OHE",
            department_id=self.dept_cse, session_id=self.sess_cur, subject_id=self.sub_ml, db_url=self.db_url,
        )
        self.assertTrue(ds_ctx.get("saved"), ds_ctx.get("blocking_errors"))
        ml_pipeline.confirm_dataset_provenance(self.fac_cse, ds_ctx["dataset_id"], True, "Ctx cohort", db_url=self.db_url)
        b_ctx, msg_c = ml_pipeline.train_historical_models(
            self.fac_cse, dataset_id=ds_ctx["dataset_id"], selected_algorithms=["Logistic Regression"],
            training_mode="quick", validation_strategy="stratified", use_categorical_context=True,
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(b_ctx, msg_c)
        gx_ctx = ml_explainer.compute_global_shap_explanation(
            self.fac_cse, int(b_ctx["model_id"]), explained_class="At Risk", max_samples=20,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(gx_ctx["available"])
        self.assertIn("department_name", [r["feature"] for r in gx_ctx["importance_rows"]])

    def test_individual_explanation_historical_version_fidelity_what_if_and_rbac(self):
        # Train & activate v1 (Random Forest), generate snapshot pred_v1, then activate v2 (XGBoost)
        b_v1 = self._train_model("Random Forest", seed=401)
        ml_registry.activate_model(self.fac_cse, b_v1["model_id"], "Activate v1 RF", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        pred_v1 = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260001",
            features={"attendance": 48.0, "internal_1": 9.0, "internal_2": 14.0, "assignment_marks": 4.0, "quiz_marks": 3.5, "practical_marks": 20.0, "previous_performance": 50.0, "previous_backlogs": 2},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        b_v2 = self._train_model("XGBoost", seed=402)
        ml_registry.activate_model(self.fac_cse, b_v2["model_id"], "Activate v2 XGB", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)

        # Traceability preserved after v1 deactivation & local explanation MUST use v1 (never replacement v2!)
        hist_df = pred_svc.list_scoped_predictions_df(self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, db_url=self.db_url)
        self.assertEqual(hist_df.iloc[0]["model_status"], "inactive")
        expl_v1 = ml_explainer.explain_individual_prediction(
            self.fac_cse, pred_v1["prediction_id"], explained_class="At Risk",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(expl_v1["available"])
        self.assertEqual(int(expl_v1["model_id"]), int(b_v1["model_id"]))
        self.assertIn("TreeExplainer (Random Forest)", expl_v1["explainer_method"])
        self.assertTrue(expl_v1["additivity_verified"])
        self.assertNotIn("definitely fail", expl_v1["nlg_summary"].lower())
        self.assertIn("not causal certainty", expl_v1["nlg_summary"].lower())

        # RBAC: Principal & cross-dept Faculty CANNOT access individual student explanations or run What-If
        with self.assertRaises(PermissionError):
            ml_explainer.explain_individual_prediction(self.p_ctx, pred_v1["prediction_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_explainer.explain_individual_prediction(self.fac_ece, pred_v1["prediction_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_explainer.simulate_what_if_scenario(self.p_ctx, pred_v1["prediction_id"], {"attendance": 80.0}, db_url=self.db_url)

        # Realistic Scenario Validation: rejects immutable tamper, locked assessment edit, out-of-scale, impossible attendance
        tamper = ml_explainer.simulate_what_if_scenario(
            self.fac_cse, pred_v1["prediction_id"], {"previous_performance": 99.0},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(tamper["valid"])
        locked_edit = ml_explainer.simulate_what_if_scenario(
            self.fac_cse, pred_v1["prediction_id"], {"internal_1": 24.0}, locked_features=["internal_1"],
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(locked_edit["valid"])
        impossible_att = ml_explainer.simulate_what_if_scenario(
            self.fac_cse, pred_v1["prediction_id"], {"attendance": 95.0}, remaining_classes_pct=15.0,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertFalse(impossible_att["valid"])

        # Valid feasible simulation + saved scenario + feasible improvement search + mentoring conversion (requires confirmation)
        sim_ok = ml_explainer.simulate_what_if_scenario(
            self.fac_cse, pred_v1["prediction_id"],
            {"attendance": 86.0, "internal_1": 23.0, "internal_2": 36.0, "assignment_marks": 9.0, "practical_marks": 44.0},
            scenario_label="=CMD|'calc'!A0 Recovery Scenario", save_scenario=True,
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(sim_ok["available"] and sim_ok["is_hypothetical"])
        self.assertEqual(int(sim_ok["model_id"]), int(b_v1["model_id"]))
        self.assertEqual(sim_ok["original_category"], pred_v1["predicted_category"])
        self.assertEqual(sim_ok["completeness_pct"], 100.0)
        self.assertEqual(sim_ok["original_probabilities"], pred_v1["probabilities"])
        self.assertIsNotNone(sim_ok["scenario_id"])

        srch_avg = ml_explainer.search_feasible_improvement_scenarios(
            self.fac_cse, pred_v1["prediction_id"], target_category="Average",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(srch_avg["available"] and srch_avg["found"])
        pred_border = pred_svc.run_single_student_prediction(
            self.fac_cse, class_id=self.cls_cse, subject_id=self.sub_ml, session_id=self.sess_cur,
            student_id_or_code="0191CS260002",
            features={"attendance": 68.0, "internal_1": 16.0, "internal_2": 24.0, "assignment_marks": 6.5, "quiz_marks": 6.0, "practical_marks": 32.0, "previous_performance": 82.0, "previous_backlogs": 0},
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        srch_good = ml_explainer.search_feasible_improvement_scenarios(
            self.fac_cse, pred_border["prediction_id"], target_category="Good",
            allowed_models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertTrue(srch_good["available"] and srch_good["found"])

        with self.assertRaises(ValueError):
            ml_explainer.create_intervention_from_what_if(
                self.fac_cse, pred_v1["prediction_id"], scenario_id=sim_ok["scenario_id"],
                support_goal="Improve readiness", action_plan="Tutoring", review_confirmed=False, db_url=self.db_url,
            )
        iv = ml_explainer.create_intervention_from_what_if(
            self.fac_cse, pred_v1["prediction_id"], scenario_id=sim_ok["scenario_id"],
            support_goal="Reach 86% attendance & complete revision worksheets",
            action_plan="Weekly office hours + remedial set #2", follow_up_date="2026-12-22",
            review_confirmed=True, db_url=self.db_url,
        )
        self.assertIsNotNone(iv["intervention_id"])

        # Read-only HOD & Principal XAI governance + formula-sanitized exports
        hod_gov = ml_explainer.get_scoped_xai_governance_summary(
            self.hod_cse, role_scope="hod", allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        pri_gov = ml_explainer.get_scoped_xai_governance_summary(
            self.p_ctx, role_scope="college_admin", allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertEqual(hod_gov["saved_scenarios_count"], 1)
        self.assertEqual(pri_gov["interventions_total"], 1)

        sc_df = ml_explainer.list_what_if_scenarios_df(self.fac_cse, db_url=self.db_url)
        dls = ml_explainer.generate_xai_report_downloads(self.fac_cse, "G7 XAI Sanitized", sc_df, {"db_url": self.db_url})
        self.assertIn("'=CMD|", dls["csv"].decode("utf-8"))
        self.assertTrue(dls["pdf"].startswith(b"%PDF-"))
        wb = openpyxl.load_workbook(io.BytesIO(dls["xlsx"]))
        self.assertIsNotNone(wb.active)

        # Missing / removed historical artifact triggers honest unavailable state (never falls back to v2!)
        with backend_db.get_session(self.db_url) as sess:
            reg1 = sess.get(MLModelRegistry, int(b_v1["model_id"]))
            # Clear cached PredictionExplanation row to verify fresh artifact integrity check when artifact deleted
            sess.query(PredictionExplanation).filter(PredictionExplanation.prediction_id == pred_v1["prediction_id"]).delete()
            if os.path.exists(reg1.model_file_reference):
                os.remove(reg1.model_file_reference)
        expl_missing = ml_explainer.explain_individual_prediction(
            self.fac_cse, pred_v1["prediction_id"], allowed_models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertFalse(expl_missing["available"])
        self.assertIn("unavailable", expl_missing["reason"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
