import os
import py_compile
import shutil
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sqlalchemy import select

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend import db as backend_db
from backend import migrations, ml_pipeline, ml_registry, ml_trainer, ml_validation, security, upload_validator
from backend import repositories as repo
from backend.models import MLModelRegistry


class TestPhase14MLPhaseG5(unittest.TestCase):
    """Comprehensive Phase G5 verification: Registry, Eligibility, Atomic Activation, Rollback, Integrity & RBAC."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="sp_phase14_g5_")
        self.db_path = os.path.join(self.tmpdir, "test_g5.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        backend_db.reset_engine_cache()
        migrations.run_migrations(self.db_url)

        p_dict, err = repo.register_principal_account(
            "prin_g5", "Pass@123!", "Principal G5", db_url=self.db_url
        )
        self.assertIsNone(err)
        self.p_ctx = repo.auth_context_from_user_dict(p_dict)
        self.cid = int(self.p_ctx.college_id)

        self.dept_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        self.dept_ece = repo.create_department(self.p_ctx, "ECE", department_code="ECE", db_url=self.db_url)
        crs_cse = repo.create_course(self.p_ctx, self.dept_cse, "B.Tech CSE", db_url=self.db_url)
        crs_ece = repo.create_course(self.p_ctx, self.dept_ece, "B.Tech ECE", db_url=self.db_url)
        self.sess_26 = repo.create_academic_session(self.p_ctx, "2025-26", is_current=True, db_url=self.db_url)

        h_c, _ = repo.create_college_user(self.p_ctx, "hod_cse_g5", "Pass@123!", "hod", "HOD CSE", department_id=self.dept_cse, db_url=self.db_url)
        h_e, _ = repo.create_college_user(self.p_ctx, "hod_ece_g5", "Pass@123!", "hod", "HOD ECE", department_id=self.dept_ece, db_url=self.db_url)
        self.hod_cse = repo.auth_context_from_user_dict(h_c)
        self.hod_ece = repo.auth_context_from_user_dict(h_e)

        self.cls_cse = repo.create_class_group(self.hod_cse, crs_cse, "5th", "A", self.sess_26, "CS-5A", db_url=self.db_url)
        self.sub_ml = repo.create_subject(self.hod_cse, crs_cse, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.sub_db = repo.create_subject(self.hod_cse, crs_cse, "5th", "DBMS", "CS502", db_url=self.db_url)

        self.cls_ece = repo.create_class_group(self.hod_ece, crs_ece, "5th", "A", self.sess_26, "EC-5A", db_url=self.db_url)
        self.sub_dsp = repo.create_subject(self.hod_ece, crs_ece, "5th", "DSP", "EC501", db_url=self.db_url)

        f1, _ = repo.create_college_user(self.hod_cse, "fac_cse1_g5", "Pass@123!", "faculty", "Fac CSE 1", db_url=self.db_url)
        f2, _ = repo.create_college_user(self.hod_cse, "fac_cse2_g5", "Pass@123!", "faculty", "Fac CSE 2", db_url=self.db_url)
        f_e, _ = repo.create_college_user(self.hod_ece, "fac_ece_g5", "Pass@123!", "faculty", "Fac ECE", db_url=self.db_url)
        self.fac_cse = repo.auth_context_from_user_dict(f1)
        self.fac_cse_other = repo.auth_context_from_user_dict(f2)
        self.fac_ece = repo.auth_context_from_user_dict(f_e)

        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_ml, db_url=self.db_url)
        repo.assign_faculty(self.hod_cse, self.fac_cse.user_id, self.cls_cse, self.sub_db, db_url=self.db_url)
        repo.assign_faculty(self.hod_cse, self.fac_cse_other.user_id, self.cls_cse, self.sub_db, db_url=self.db_url)
        repo.assign_faculty(self.hod_ece, self.fac_ece.user_id, self.cls_ece, self.sub_dsp, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _cohort_df(self, n_per_class: int = 25, dept: str = "CSE", subj: str = "Machine Learning", seed: int = 41) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        rows = []
        idx = 0
        for _ in range(n_per_class):
            for lbl, att_b, i1_b, i2_b, as_b, qz_b, pr_b, pp_b, bk, fin_b in (
                ("Good", 89.0, 25.0, 36.0, 9.0, 8.5, 45.0, 83.0, 0, 85.0),
                ("Average", 72.0, 17.0, 26.0, 7.0, 6.5, 33.0, 65.0, 1, 64.0),
                ("At Risk", 48.0, 9.0, 13.0, 4.0, 3.5, 19.0, 43.0, 2, 38.0),
            ):
                idx += 1
                rows.append({
                    "Student_ID": f"0191{dept[:2].upper()}23{idx:04d}",
                    "Academic_Year": "2025-26",
                    "Academic_Session": "2025-26",
                    "Department": dept,
                    "Semester": "5th",
                    "Subject": subj,
                    "Attendance": round(float(np.clip(att_b + rng.normal(0, 3.0), 25, 99)), 1),
                    "Internal_1": round(float(np.clip(i1_b + rng.normal(0, 2.0), 2, 28)), 1),
                    "Internal_2": round(float(np.clip(i2_b + rng.normal(0, 2.5), 3, 42)), 1),
                    "Assignment": round(float(np.clip(as_b + rng.normal(0, 0.8), 1, 10)), 1),
                    "Quiz_Marks": round(float(np.clip(qz_b + rng.normal(0, 0.8), 1, 10)), 1),
                    "Practical": round(float(np.clip(pr_b + rng.normal(0, 3.0), 8, 50)), 1),
                    "Previous_Performance": round(float(np.clip(pp_b + rng.normal(0, 4.0), 30, 96)), 1),
                    "Previous_Backlogs": bk,
                    "Final_Marks": round(float(np.clip(fin_b + rng.normal(0, 3.0), 15, 98)), 1),
                    "Performance_Label": lbl,
                })
        return pd.DataFrame(rows)

    def _ingest_and_train(self, fac_ctx, dept_id, subj_id, dept_name, subj_name, *, n_per_class=25, source_type="historical_upload", confirm_prov=True, seed=41):
        df = ml_validation.generate_synthetic_demo_historical_df(n_per_class=n_per_class, seed=seed, department=dept_name, subject=subj_name) if source_type == "synthetic_demo" else self._cohort_df(n_per_class=n_per_class, dept=dept_name, subj=subj_name, seed=seed)
        fname = f"cohort_{dept_name}_{subj_name}_{seed}.csv".replace(" ", "_")
        ing = ml_pipeline.ingest_historical_labelled_dataset(
            fac_ctx, fname, df,
            dataset_label=f"{dept_name} {subj_name} Cohort {seed}",
            department_id=dept_id, session_id=self.sess_26, subject_id=subj_id,
            source_type=source_type, db_url=self.db_url,
        )
        self.assertTrue(ing["saved"], ing.get("blocking_errors"))
        if confirm_prov and source_type != "synthetic_demo":
            ml_pipeline.confirm_dataset_provenance(fac_ctx, ing["dataset_id"], True, "Test verified provenance", db_url=self.db_url)
        b, msg = ml_trainer.run_training_pipeline(
            fac_ctx, dataset_id=ing["dataset_id"],
            selected_algorithms=["Logistic Regression", "Random Forest"],
            validation_strategy="stratified",
            models_dir=self.models_dir, db_url=self.db_url,
        )
        self.assertIsNotNone(b, msg)
        return ing["dataset_id"], b

    def test_eligibility_activation_scope_atomic_concurrency_rollback_and_archive(self):
        for rel in (
            os.path.join("backend", "models.py"),
            os.path.join("backend", "migrations.py"),
            os.path.join("backend", "ml_registry.py"),
            os.path.join("backend", "ml_trainer.py"),
            os.path.join("backend", "ml_pipeline.py"),
            os.path.join("ui", "ml_training_views.py"),
            os.path.join("ui", "hod_views.py"),
            os.path.join("ui", "principal_views.py"),
            "app.py",
        ):
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        # 1. Train M1 & M2 (eligible, CSE-ML), M_db (CSE-DBMS), M_synth (synthetic_demo), M_unrel (small 30 rows)
        ds_ml1, m1 = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, seed=11)
        ds_ml2, m2 = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=26, seed=22)
        ds_db, m_db = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_db, "CSE", "DBMS", n_per_class=25, seed=33)
        _, m_synth = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, source_type="synthetic_demo", confirm_prov=False, seed=44)
        _, m_unrel = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=10, seed=55)
        ds_unconf, m_unconf = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, confirm_prov=False, seed=66)

        # Newly trained models MUST remain inactive by default
        res_empty = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(res_empty["available"])
        self.assertIsNone(res_empty["bundle"])

        # Synthetic, unreliable, unconfirmed provenance, and Principal/HOD/unassigned Faculty activations must ALL fail
        for bad_id in (m_synth["model_id"], m_unrel["model_id"], m_unconf["model_id"]):
            with self.assertRaises(ValueError):
                ml_registry.activate_model(self.fac_cse, bad_id, "Invalid activation test", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)

        with self.assertRaises(PermissionError):
            ml_registry.activate_model(self.p_ctx, m1["model_id"], "Principal cannot activate", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.activate_model(self.hod_cse, m1["model_id"], "HOD cannot activate", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.activate_model(self.fac_ece, m1["model_id"], "Cross-dept blocked", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.activate_model(self.fac_cse_other, m1["model_id"], "Unassigned subject blocked", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)

        # 2. Authorized activation M1 for CSE-ML and M_db for CSE-DBMS (independent active scopes!)
        act1 = ml_registry.activate_model(self.fac_cse, m1["model_id"], "Initial CSE ML v1 rollout", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertTrue(act1["activated"])
        act_db = ml_registry.activate_model(self.fac_cse, m_db["model_id"], "Initial CSE DBMS rollout", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertTrue(act_db["activated"])

        res_ml = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertTrue(res_ml["available"])
        self.assertEqual(res_ml["model_record"]["model_id"], m1["model_id"])
        res_db = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_db, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertTrue(res_db["available"])
        self.assertEqual(res_db["model_record"]["model_id"], m_db["model_id"])

        # Unique index concurrency guard: forcing second raw is_active=1 inside same scope_key fails!
        conn_raw = sqlite3.connect(self.db_path)
        with self.assertRaises(sqlite3.IntegrityError):
            conn_raw.execute("UPDATE ml_models SET is_active = 1 WHERE model_id = ?", (m2["model_id"],))
        conn_raw.close()

        # 3. Atomic failure recovery: mid-swap exception preserves M1 active (and does NOT activate M2!)
        def _boom():
            raise RuntimeError("Simulated mid-commit DB failure")

        with self.assertRaises(RuntimeError):
            ml_registry.activate_model(self.fac_cse, m2["model_id"], "Should roll back atomically", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url, _pre_commit_hook=_boom)
        res_after_fail = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertEqual(res_after_fail["model_record"]["model_id"], m1["model_id"])

        # 4. Activate M2 -> replaces ONLY M1 in CSE-ML scope, leaves M_db active untouched!
        act2 = ml_registry.activate_model(self.fac_cse, m2["model_id"], "Upgrade ML to M2", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertEqual(act2["previous_model_id"], m1["model_id"])
        self.assertEqual(ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_db, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)["model_record"]["model_id"], m_db["model_id"])

        # Never-activated model M_unconf cannot be rolled back to; M1 CAN be rolled back cleanly!
        with self.assertRaises(ValueError):
            ml_registry.rollback_model(self.fac_cse, m_unconf["model_id"], "Never active rollback fail", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        rb = ml_registry.rollback_model(self.fac_cse, m1["model_id"], "Rollback to stable M1", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertTrue(rb["rolled_back"])
        self.assertEqual(rb["previous_model_id"], m2["model_id"])
        self.assertEqual(ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)["model_record"]["model_id"], m1["model_id"])

        # 5. Archive active M1 rejected; Deactivate -> Archive M2 -> Restore M2 (remains inactive!)
        with self.assertRaises(ValueError):
            ml_registry.archive_model(self.fac_cse, m1["model_id"], "Cannot archive active", confirm=True, db_url=self.db_url)
        ml_registry.archive_model(self.fac_cse, m2["model_id"], "Retire M2", confirm=True, db_url=self.db_url)
        rest = ml_registry.restore_archived_model(self.fac_cse, m2["model_id"], "Restore M2 inactive", confirm=True, db_url=self.db_url)
        self.assertFalse(rest["is_active"])
        ml_registry.deactivate_model(self.fac_cse, m1["model_id"], "Maintenance pause", confirm=True, db_url=self.db_url)
        self.assertFalse(ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)["available"])

        # Version comparability & audit history checks (no PII)
        vc = ml_registry.compare_model_versions(self.fac_cse, [m1["model_id"], m_db["model_id"]], db_url=self.db_url)
        self.assertFalse(vc["directly_comparable"])
        self.assertIn("NOT DIRECTLY COMPARABLE", vc["comparability_note"])

        hist_df = ml_registry.list_activation_history_df(self.fac_cse, db_url=self.db_url)
        actions = set(hist_df["action"].tolist())
        self.assertTrue({"activate", "rollback", "deactivate", "archive", "restore", "rejected_activation", "rejected_rollback"}.issubset(actions))

    def test_security_artifact_tamper_traversal_revoked_dataset_schema_and_policy_blocks(self):
        ds_id, m1 = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, seed=77)
        ml_registry.activate_model(self.fac_cse, m1["model_id"], "Activate before security tests", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)

        # 1. Cross-dept HOD/Faculty scope checks on governance & resolution
        inv_prin = ml_registry.get_registry_inventory(self.p_ctx, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertEqual(inv_prin["counts"]["total"], 1)
        inv_hod_ece = ml_registry.get_registry_inventory(self.hod_ece, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertEqual(inv_hod_ece["counts"]["total"], 0)
        with self.assertRaises(PermissionError):
            ml_registry.resolve_active_model_for_scope(self.hod_ece, self.dept_cse, self.sub_ml, self.sess_26, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.resolve_active_model_for_scope(self.fac_cse_other, self.dept_cse, self.sub_ml, self.sess_26, db_url=self.db_url)

        # 2. Revoking dataset blocks active model resolution & rollback
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ds_id, False, db_url=self.db_url)
        res_rev = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(res_rev["available"])
        self.assertIn("revoked", res_rev["reason"].lower())
        ml_pipeline.set_ml_training_dataset_active(self.fac_cse, ds_id, True, db_url=self.db_url)

        # 3. Changing institutional thresholds breaks target policy compatibility cleanly
        repo.update_college_thresholds(self.p_ctx, 65.0, 55.0, 78.0, 78.0, db_url=self.db_url)
        res_pol = ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(res_pol["available"])
        self.assertIn("target policy mismatch", res_pol["reason"].lower())
        repo.update_college_thresholds(self.p_ctx, 60.0, 50.0, 75.0, 75.0, db_url=self.db_url)

        # 4. Schema leakage/incompatibility check
        with backend_db.get_session(self.db_url) as session:
            r = session.get(MLModelRegistry, m1["model_id"])
            orig_schema = r.feature_schema
            r.feature_schema = '["attendance", "final_marks"]'
        chk_sch = ml_registry.check_model_eligibility(self.fac_cse, m1["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(chk_sch["eligible"])
        self.assertTrue(any("feature schema" in b.lower() for b in chk_sch["blocking_reasons"]))
        with backend_db.get_session(self.db_url) as session:
            r = session.get(MLModelRegistry, m1["model_id"])
            r.feature_schema = orig_schema

        # 5. Tampered / corrupted artifact detected via SHA-256 checksum & size check
        with backend_db.get_session(self.db_url) as session:
            r = session.get(MLModelRegistry, m1["model_id"])
            art_path = r.model_file_reference
        orig_bytes = open(art_path, "rb").read()
        with open(art_path, "wb") as fh:
            fh.write(b"CORRUPTED" + orig_bytes[9:])
        chk_sha = ml_registry.check_model_eligibility(self.fac_cse, m1["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(chk_sha["eligible"])
        self.assertFalse(chk_sha["sha256_match"])

        # 6. Missing artifact detection & path traversal block
        os.remove(art_path)
        chk_miss = ml_registry.check_model_eligibility(self.fac_cse, m1["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(chk_miss["eligible"])
        self.assertTrue(any("missing" in b.lower() for b in chk_miss["blocking_reasons"]))

        with backend_db.get_session(self.db_url) as session:
            r = session.get(MLModelRegistry, m1["model_id"])
            r.model_file_reference = os.path.join(self.models_dir, "..", "..", "evil.joblib")
        chk_trav = ml_registry.check_model_eligibility(self.fac_cse, m1["model_id"], allowed_models_dir=self.models_dir, db_url=self.db_url)
        self.assertFalse(chk_trav["eligible"])
        self.assertTrue(any("path traversal" in b.lower() for b in chk_trav["blocking_reasons"]))

    def test_student_anonymization_hmac_128bit_collision_privacy_and_grouping(self):
        import re
        from unittest.mock import patch

        # 1. Exact former 16-bit colliding pair MUST produce distinct >=128-bit HMAC-SHA-256 IDs
        k1 = b"unit_test_secret_key_alpha_0001_32bytes!!"
        k2 = b"unit_test_secret_key_beta__0002_32bytes!!"
        a45 = security.anonymize_student_code("0191AL230045", secret_key=k1)
        a60 = security.anonymize_student_code("0191AL230060", secret_key=k1)
        self.assertRegex(a45, r"^S-[0-9A-F]{32}$")
        self.assertRegex(a60, r"^S-[0-9A-F]{32}$")
        self.assertNotEqual(a45, a60)
        # Stability + idempotency + key isolation + privacy
        self.assertEqual(a45, security.anonymize_student_code(" 0191AL230045 ", secret_key=k1))
        self.assertEqual(a45, security.anonymize_student_code(a45, secret_key=k1))
        self.assertNotEqual(a45, security.anonymize_student_code("0191AL230045", secret_key=k2))
        self.assertNotIn("0191AL230045", a45)

        # Backward compatibility: legacy S-XXXX & S-0A70-AL402 remain idempotent untouched
        self.assertEqual(security.anonymize_student_code("S-8001"), "S-8001")
        self.assertEqual(security.anonymize_student_code("S-0A70-AL402"), "S-0A70-AL402")

        # 2. External key resolution works via env var and external file (outside source code)
        ext_key_file = os.path.join(self.tmpdir, "ext_anon.key")
        with patch.dict(os.environ, {"EDUPREDICT_ANON_KEY_FILE": ext_key_file}, clear=False):
            os.environ.pop("EDUPREDICT_ANON_SECRET_KEY", None)
            os.environ.pop("STUDENT_ANON_SECRET_KEY", None)
            from config import get_anonymization_secret
            sec_bytes = get_anonymization_secret()
            self.assertGreaterEqual(len(sec_bytes), 32)
            self.assertTrue(os.path.exists(ext_key_file))
            # Same external persisted key stays deterministic across calls
            self.assertEqual(
                security.anonymize_student_code("0191CS231001"),
                security.anonymize_student_code("0191CS231001"),
            )

        # 3. Bulk collision test over 2,000 realistic enrollment codes -> 0 collisions
        bulk_ids = [f"0191AL23{idx:04d}" for idx in range(1, 2001)]
        col_res = security.detect_anonymization_collisions(bulk_ids, secret_key=k1)
        self.assertFalse(col_res["has_collisions"])
        self.assertEqual(col_res["collision_count"], 0)

        # 4. Explicit collision detection rejects colliding distinct raw IDs (never silently merges!)
        with self.assertRaises(security.AnonymizationCollisionError):
            security.ensure_no_anonymization_collisions(
                ["0191AL230045", "0191AL230060"],
                anonymizer=lambda _raw: "S-COLLISION0000000000000000000001",
            )

        df_hist = self._cohort_df(n_per_class=2, dept="CSE", subj="Machine Learning", seed=5)
        with patch("backend.ml_validation.anonymize_student_code", return_value="S-COLLISION0000000000000000000001"):
            rep_col = ml_validation.validate_historical_dataset(df_hist)
        self.assertGreater(len(rep_col["blocking_errors"]), 0)
        self.assertIn("Anonymization Collision", set(rep_col["errors_df"]["issue_category"].tolist()))

        df_up = pd.DataFrame([
            {"Student_ID": "STU-A", "Attendance": 85, "Internal_1": 22, "Internal_2": 34, "Assignment": 8, "Practical": 40},
            {"Student_ID": "STU-B", "Attendance": 80, "Internal_1": 20, "Internal_2": 30, "Assignment": 7, "Practical": 38},
        ])
        col_map_up = {
            "student_id": "Student_ID",
            "attendance": "Attendance",
            "internal_1": "Internal_1",
            "internal_2": "Internal_2",
            "assignment": "Assignment",
            "practical": "Practical",
        }
        with patch("backend.upload_validator.anonymize_student_code", return_value="S-COLLISION0000000000000000000001"):
            up_res = upload_validator.validate_and_prepare_records(
                df_up, col_map=col_map_up, classify_fn=lambda *a, **kw: ("Average", 65.0, "Ok", "Maintain")
            )
        self.assertIn("Anonymization Collision", set(up_res["errors_df"]["issue_category"].tolist()))

        # Bulk roster import also blocks colliding raw IDs without merging
        df_roster = pd.DataFrame([
            {"Student_ID": "STU-R1", "Name": "Student One"},
            {"Student_ID": "STU-R2", "Name": "Student Two"},
        ])
        with patch("backend.repositories.anonymize_student_code", return_value="S-COLLISION0000000000000000000002"):
            imp_res = repo.bulk_import_student_roster(self.hod_cse, self.cls_cse, df_roster, db_url=self.db_url)
        self.assertTrue(any("collision" in e.lower() for e in imp_res["errors"]))
        self.assertEqual(imp_res["inserted"], 1)
        self.assertEqual(imp_res["updated"], 0)

        # 5. Same student across academic sessions keeps consistent grouped ID for leak-free splits
        df_multi = pd.concat([
            self._cohort_df(n_per_class=12, dept="CSE", subj="Machine Learning", seed=17).assign(Academic_Session="2024-25"),
            self._cohort_df(n_per_class=12, dept="CSE", subj="Machine Learning", seed=17).assign(Academic_Session="2025-26"),
        ], ignore_index=True)
        # Verify 0191CS230001 appears in both sessions under identical 128-bit pseudonymous code without triggering collision
        rep_grp = ml_validation.validate_historical_dataset(df_multi)
        self.assertEqual(len(rep_grp["blocking_errors"]), 0, rep_grp["blocking_errors"])
        clean_df = rep_grp["valid_df"]
        hashes_for_s1 = clean_df[clean_df["academic_session"] == "2024-25"]["student_identifier_hash"].iloc[0]
        hashes_for_s1_b = clean_df[clean_df["academic_session"] == "2025-26"]["student_identifier_hash"].iloc[0]
        self.assertEqual(hashes_for_s1, hashes_for_s1_b)
        self.assertRegex(hashes_for_s1, r"^S-[0-9A-F]{32}$")

        # 6. Audit helper reports non-destructive summary cleanly
        aud = migrations.audit_legacy_student_anonymization(db_url=self.db_url)
        self.assertIn(aud["migration_status"], ("clean", "legacy_preserved_read_only"))

    def test_concurrent_activation_threads_revoked_ownership_and_key_regeneration_block(self):
        import threading
        from unittest.mock import patch
        from backend.models import FacultyAssignment

        _, m1 = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, seed=91)
        _, m2 = self._ingest_and_train(self.fac_cse, self.dept_cse, self.sub_ml, "CSE", "Machine Learning", n_per_class=25, seed=92)

        # 1. Real multi-threaded concurrent activation race on identical scope -> <= 1 active model in DB
        barrier = threading.Barrier(2)
        results = []

        def _race(mid):
            barrier.wait()
            try:
                r = ml_registry.activate_model(self.fac_cse, mid, f"Race {mid}", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
                results.append(("ok", r["model_id"]))
            except Exception as exc:
                results.append(("err", str(exc)))

        t1 = threading.Thread(target=_race, args=(m1["model_id"],))
        t2 = threading.Thread(target=_race, args=(m2["model_id"],))
        t1.start()
        t2.start()
        t1.join(timeout=20)
        t2.join(timeout=20)

        conn_r = sqlite3.connect(self.db_path)
        active_cnt = conn_r.execute("SELECT COUNT(*) FROM ml_models WHERE is_active = 1").fetchone()[0]
        conn_r.close()
        self.assertEqual(active_cnt, 1, f"Concurrent activation violated single-active invariant: {results}")

        # 2. Revoking Faculty assignment overrides training ownership cleanly
        with backend_db.get_session(self.db_url) as session:
            fa = session.execute(
                select(FacultyAssignment).where(
                    FacultyAssignment.faculty_id == self.fac_cse.user_id,
                    FacultyAssignment.subject_id == self.sub_ml,
                )
            ).scalars().first()
            aid = fa.assignment_id
        repo.revoke_faculty_assignment(self.hod_cse, aid, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.activate_model(self.fac_cse, m1["model_id"], "Revoked owner blocked", confirm=True, allowed_models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_registry.resolve_active_model_for_scope(self.fac_cse, self.dept_cse, self.sub_ml, self.sess_26, allowed_models_dir=self.models_dir, db_url=self.db_url)

        # 3. Missing external key refuses silent regeneration when DB already holds S-<32HEX> records
        missing_key_path = os.path.join(self.tmpdir, "lost_anon.key")
        with patch.dict(os.environ, {"EDUPREDICT_ANON_KEY_FILE": missing_key_path}, clear=False):
            os.environ.pop("EDUPREDICT_ANON_SECRET_KEY", None)
            os.environ.pop("STUDENT_ANON_SECRET_KEY", None)
            from config import get_anonymization_secret
            with self.assertRaises(RuntimeError):
                get_anonymization_secret(db_url=self.db_url)

        # 4. Legacy 16-bit S-XXXX rejected cleanly in new CSV uploads to avoid merging with new identities
        df_leg = self._cohort_df(n_per_class=2, dept="CSE", subj="Machine Learning", seed=93)
        df_leg.loc[0, "Student_ID"] = "S-A1B2"
        rep_leg = ml_validation.validate_historical_dataset(df_leg)
        self.assertIn("Legacy 16-Bit ID Rejected", set(rep_leg["errors_df"]["issue_category"].tolist()))

        df_up_leg = pd.DataFrame([
            {"Student_ID": "S-A1B2", "Attendance": 85, "Internal_1": 22, "Internal_2": 34, "Assignment": 8, "Practical": 40},
        ])
        col_map_up = {"student_id": "Student_ID", "attendance": "Attendance", "internal_1": "Internal_1", "internal_2": "Internal_2", "assignment": "Assignment", "practical": "Practical"}
        up_leg = upload_validator.validate_and_prepare_records(df_up_leg, col_map=col_map_up, classify_fn=lambda *a, **kw: ("Average", 65.0, "Ok", "Maintain"))
        self.assertIn("Legacy 16-Bit ID Rejected", set(up_leg["errors_df"]["issue_category"].tolist()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
