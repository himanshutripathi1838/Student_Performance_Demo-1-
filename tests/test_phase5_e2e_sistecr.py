import ast
import inspect
import os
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
from backend.security import anonymize_student_code
from ui import college_admin_views, faculty_dashboard_views, hod_views, principal_views
from ui.shared import dataframe_to_excel_bytes, dataframe_to_pdf_bytes
import ml_engine


class TestPhase5SistecRE2E(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p5_sistecr_")
        self.db_path = os.path.join(self.tmpdir, "sistecr_e2e.db")
        self.models_dir = os.path.join(self.tmpdir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"

        # Fresh single-college SISTec-R setup
        from backend.migrations import run_migrations
        run_migrations(self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_end_to_end_sistecr_three_role_workflow(self):
        # 1. One-time Principal initial setup -> self-signup closes afterward
        self.assertFalse(repo.has_college_admin(db_url=self.db_url))
        p_dict, p_err = repo.register_principal_account(
            "principal_r", "Principal@2026", "Dr. Rajesh Sharma", "principal@sistecr.edu", db_url=self.db_url
        )
        self.assertIsNone(p_err)
        self.assertIsNotNone(p_dict)
        self.assertEqual(p_dict["role"], "admin")
        self.assertEqual(p_dict["db_role"], "college_admin")
        self.assertEqual(p_dict["college_name"], "SISTec-R")
        self.assertTrue(repo.has_college_admin(db_url=self.db_url))

        # Second self-signup attempt must fail
        p2, p2_err = repo.register_principal_account(
            "rogue_principal", "RoguePass@2026", "Rogue User", db_url=self.db_url
        )
        self.assertIsNone(p2)
        self.assertIn("already complete", (p2_err or "").lower())

        prin_ctx = repo.auth_context_from_user_dict(p_dict)

        # 2. Principal sets up Departments, Courses, Sessions & assigns HODs
        cse_id = repo.create_department(prin_ctx, "Computer Science & Engineering", department_code="CSE", db_url=self.db_url)
        me_id = repo.create_department(prin_ctx, "Mechanical Engineering", department_code="ME", db_url=self.db_url)
        btech_cse = repo.create_course(prin_ctx, cse_id, "B.Tech CSE", db_url=self.db_url)
        _btech_me = repo.create_course(prin_ctx, me_id, "B.Tech ME", db_url=self.db_url)
        sess_id = repo.create_academic_session(prin_ctx, "2026-27", db_url=self.db_url)

        hod_cse_dict, hc_err = repo.create_college_user(
            prin_ctx, "hod_cse", "HodCse@2026", "hod", "Dr. Anjali Verma",
            email="hod.cse@sistecr.edu", department_id=cse_id, db_url=self.db_url
        )
        self.assertIsNone(hc_err)
        hod_me_dict, hm_err = repo.create_college_user(
            prin_ctx, "hod_me", "HodMe@2026", "hod", "Dr. Vivek Dubey",
            email="hod.me@sistecr.edu", department_id=me_id, db_url=self.db_url
        )
        self.assertIsNone(hm_err)
        hod_cse_ctx = repo.auth_context_from_user_dict(hod_cse_dict)
        hod_me_ctx = repo.auth_context_from_user_dict(hod_me_dict)

        # 3. HOD self-service password change
        ok_pwd, msg_pwd = repo.change_own_password(
            hod_cse_ctx, "HodCse@2026", "HodCseNew@99", "HodCseNew@99", db_url=self.db_url
        )
        self.assertTrue(ok_pwd, msg_pwd)
        old_auth, _ = repo.authenticate_user("hod_cse", "HodCse@2026", expected_role="hod", db_url=self.db_url)
        new_auth, new_err = repo.authenticate_user("hod_cse", "HodCseNew@99", expected_role="hod", db_url=self.db_url)
        self.assertIsNone(old_auth)
        self.assertIsNone(new_err)
        self.assertIsNotNone(new_auth)

        # 4. HOD creates Class, Subject, Faculty, imports Student Roster & assigns Faculty within CSE
        cls_cse = repo.create_class_group(prin_ctx if False else hod_cse_ctx, btech_cse, "5th", "A", sess_id, "CSE-5A", db_url=self.db_url)
        subj_os = repo.create_subject(hod_cse_ctx, btech_cse, "5th", "Operating Systems", "CS-501", db_url=self.db_url)
        fac_cse_dict, f_err = repo.create_college_user(
            hod_cse_ctx, "prof_cse", "ProfCse@2026", "faculty", "Prof. Neha Tiwari",
            email="neha@sistecr.edu", department_id=cse_id, db_url=self.db_url
        )
        self.assertIsNone(f_err)
        fac_ctx = repo.auth_context_from_user_dict(fac_cse_dict)

        roster_df = pd.DataFrame([
            {"Student_ID": "0191CS231001", "Student_Name": "Aarav Patel"},
            {"Student_ID": "0191CS231002", "Student_Name": "Diya Gupta"},
            {"Student_ID": "0191CS231003", "Student_Name": "Karan Nair"},
        ])
        imp_res = repo.bulk_import_student_roster(hod_cse_ctx, cls_cse, roster_df, db_url=self.db_url)
        self.assertEqual(imp_res["inserted"], 3)
        self.assertEqual(imp_res["errors"], [])

        asg_id = repo.assign_faculty(hod_cse_ctx, fac_ctx.user_id, cls_cse, subj_os, db_url=self.db_url)
        self.assertGreater(asg_id, 0)

        # 5. Principal ingests historical cohort & trains 7-algorithm leakage-free ML model
        hist_rows = []
        for idx in range(21):
            tier = idx % 3
            if tier == 0:
                hist_rows.append({
                    "Student_ID": f"HIST-G-{idx}", "Attendance": 92.0 - idx * 0.2,
                    "Internal_1": 27.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0,
                    "Previous_Performance": 82.0, "Previous_Backlogs": 0, "Final_Marks": 84.0, "Performance_Label": "Good",
                })
            elif tier == 1:
                hist_rows.append({
                    "Student_ID": f"HIST-A-{idx}", "Attendance": 76.0,
                    "Internal_1": 18.0, "Internal_2": 24.0, "Assignment": 7.0, "Practical": 34.0,
                    "Previous_Performance": 65.0, "Previous_Backlogs": 1, "Final_Marks": 64.0, "Performance_Label": "Average",
                })
            else:
                hist_rows.append({
                    "Student_ID": f"HIST-R-{idx}", "Attendance": 54.0,
                    "Internal_1": 9.0, "Internal_2": 13.0, "Assignment": 4.0, "Practical": 20.0,
                    "Previous_Performance": 44.0, "Previous_Backlogs": 3, "Final_Marks": 38.0, "Performance_Label": "At Risk",
                })

        ing_res = ml_pipeline.ingest_historical_labelled_dataset(
            fac_ctx, "sistecr_hist_cohort.csv", pd.DataFrame(hist_rows),
            dataset_label="SISTec-R Benchmark 2025", db_url=self.db_url
        )
        self.assertTrue(ing_res["saved"])
        self.assertGreaterEqual(ing_res["valid_count"], 21)

        trained_bundle, train_msg = ml_pipeline.train_historical_models(
            fac_ctx, models_dir=self.models_dir, db_url=self.db_url
        )
        self.assertIsNotNone(trained_bundle, train_msg)
        self.assertEqual(len(trained_bundle["validation_metrics"]), 10)
        self.assertTrue(trained_bundle["probabilities_calibrated"])
        self.assertFalse(trained_bundle["is_active"])

        # 6. Faculty uploads pre-exam marks & runs batch prediction + single SHAP prediction (explicit candidate bundle)
        batch_df = pd.DataFrame([
            {"Student_ID": "0191CS231001", "Attendance": 91.0, "Internal_1": 26.0, "Internal_2": 35.0, "Assignment": 9.0, "Practical": 46.0, "Previous_Performance": 81.0, "Previous_Backlogs": 0},
            {"Student_ID": "0191CS231002", "Attendance": 77.0, "Internal_1": 19.0, "Internal_2": 25.0, "Assignment": 7.0, "Practical": 35.0, "Previous_Performance": 66.0, "Previous_Backlogs": 0},
            {"Student_ID": "0191CS231003", "Attendance": 52.0, "Internal_1": 8.0, "Internal_2": 12.0, "Assignment": 4.0, "Practical": 18.0, "Previous_Performance": 45.0, "Previous_Backlogs": 2},
        ])
        cmap = upload_validator.detect_column_mapping(batch_df.columns.tolist())
        vr = upload_validator.validate_and_prepare_records(
            batch_df, cmap, ml_engine.classify_student_record,
            auth_ctx=fac_ctx, expected_college_id=prin_ctx.college_id,
            expected_class_id=cls_cse, expected_subject_id=subj_os, db_url=self.db_url,
        )
        self.assertTrue(vr["is_valid"])
        self.assertTrue(vr["errors_df"].empty)

        up_id = repo.save_uploaded_class_records(
            fac_ctx, "cs5a_os_midsem.csv", "CSE-5A", "Operating Systems", "5th",
            vr["valid_df"], class_id=cls_cse, subject_id=subj_os, db_url=self.db_url,
        )
        pred_summary = repo.generate_predictions_for_upload(
            fac_ctx, up_id,
            lambda df, college_id=None, db_url=None: ml_pipeline.apply_active_model_or_policy(
                df, college_id=college_id, models_dir=self.models_dir, db_url=db_url, bundle_override=trained_bundle
            ),
            db_url=self.db_url,
        )
        self.assertEqual(pred_summary["count"], 3)

        single_res = ml_engine.predict_single(
            52.0, 8.0, 12.0, 4.0, 18.0,
            college_id=prin_ctx.college_id, previous_performance=45.0, previous_backlogs=2,
            models_dir=self.models_dir, db_url=self.db_url, bundle_override=trained_bundle,
        )
        self.assertEqual(len(single_res["factors"]), 8)
        self.assertIn(single_res["category"], ("Good", "Average", "At Risk"))
        self.assertTrue(single_res["probabilities_calibrated"])

        # 7. Faculty logs closed-loop mentoring intervention for At-Risk student & updates it
        at_risk_code = anonymize_student_code("0191CS231003")
        iv_id = repo.create_mentoring_plan(
            fac_ctx, at_risk_code, cls_cse, subj_os,
            action_plan="Daily attendance follow-up and OS scheduling tutorial",
            reason_for_intervention="Low attendance & internal marks",
            status="Open", upload_id=up_id, db_url=self.db_url,
        )
        upd_iv = repo.update_mentoring_plan(
            fac_ctx, iv_id, status="In Progress",
            action_taken="Completed remedial lab session #1", db_url=self.db_url,
        )
        self.assertEqual(upd_iv["status"], "In Progress")

        # 8. HOD oversight: CSE HOD sees CSE cohort & mentoring; ME HOD sees 0 CSE records
        cse_ov = repo.get_hod_portal_overview_data(hod_cse_ctx, db_url=self.db_url)
        self.assertEqual(cse_ov["college_name"], "SISTec-R")
        self.assertEqual(cse_ov["total_records"], 3)
        self.assertEqual(cse_ov["risk_count"], 1)
        self.assertEqual(len(cse_ov["interventions_df"]), 1)

        me_ov = repo.get_hod_portal_overview_data(hod_me_ctx, db_url=self.db_url)
        self.assertEqual(me_ov["total_records"], 0)
        self.assertEqual(len(me_ov["interventions_df"]), 0)

        # 9. Principal Audit Logs & Multi-Format Export (CSV, Excel, PDF)
        audit_df = repo.get_audit_logs_df(prin_ctx, limit=100, db_url=self.db_url)
        self.assertFalse(audit_df.empty)
        self.assertIn("CHANGE_OWN_PASSWORD", set(audit_df["action"]))

        rec_df = repo.get_academic_records_df(prin_ctx, db_url=self.db_url)
        csv_bytes = rec_df.to_csv(index=False).encode("utf-8")
        xlsx_bytes = dataframe_to_excel_bytes(rec_df, "SISTecR_Summary")
        pdf_bytes = dataframe_to_pdf_bytes(
            "SISTec-R Academic Risk Summary",
            {"college_name": "SISTec-R", "faculty_name": "Principal", "session": "2026-27"},
            rec_df,
        )
        self.assertGreater(len(csv_bytes), 50)
        self.assertTrue(xlsx_bytes[:2] == b"PK")
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_cross_role_authorization_ui_contracts_and_super_admin_block(self):
        # Verify categorized 9-section Principal sidebar, 7-section HOD, 8-section Faculty & API contracts
        self.assertEqual(len(principal_views.PRINCIPAL_CATEGORIES), 4)
        self.assertEqual(len(principal_views.PRINCIPAL_SECTIONS), 9)
        self.assertEqual(
            principal_views.PRINCIPAL_SECTIONS,
            [
                "Executive Dashboard",
                "Department Management",
                "HOD Management",
                "Academic Configuration",
                "College Analytics",
                "AI & Predictive Insights",
                "Reports & Insights",
                "Audit & Activity Logs",
                "Settings",
            ],
        )
        self.assertNotIn("Faculty Management", principal_views.PRINCIPAL_SECTIONS)
        self.assertNotIn("Student Management", principal_views.PRINCIPAL_SECTIONS)
        self.assertEqual(len(hod_views.HOD_SECTIONS), 7)
        self.assertEqual(len(faculty_dashboard_views.FACULTY_SECTIONS), 9)
        self.assertIn("focused_mode", inspect.signature(college_admin_views.render_academic_setup_tab).parameters)
        self.assertIn("read_only", inspect.signature(college_admin_views.render_college_analytics_hub).parameters)
        self.assertTrue(callable(hod_views.render_hod_sidebar_nav))

        # Verify app.py routes HOD to sidebar navigation (not legacy horizontal strip), blocks super_admin & supports collapsible sidebar
        app_path = os.path.join(ROOT_DIR, "app.py")
        with open(app_path, "r", encoding="utf-8") as fh:
            app_src = fh.read()
        ast.parse(app_src)
        self.assertIn('elif role == "hod":', app_src)
        self.assertIn("hod_views.render_hod_sidebar_nav", app_src)
        self.assertIn("sidebar_collapsed", app_src)
        self.assertNotIn("render_super_admin_portal", app_src)

        # Setup Principal + 2 HODs + Class/Subject (by HOD) + Faculty to assert strict Section 12 RBAC boundaries
        p_dict, _ = repo.register_principal_account("prin_sec", "PrinSec@2026", "Principal Sec", db_url=self.db_url)
        prin_ctx = repo.auth_context_from_user_dict(p_dict)
        d1 = repo.create_department(prin_ctx, "AIML", db_url=self.db_url)
        d2 = repo.create_department(prin_ctx, "EC", db_url=self.db_url)
        c1 = repo.create_course(prin_ctx, d1, "B.Tech AIML", db_url=self.db_url)
        sess = repo.create_academic_session(prin_ctx, "2026-27", db_url=self.db_url)

        h1, _ = repo.create_college_user(prin_ctx, "hod_aiml", "HodAiml@2026", "hod", "HOD AIML", department_id=d1, db_url=self.db_url)
        h2, _ = repo.create_college_user(prin_ctx, "hod_ec", "HodEc@2026", "hod", "HOD EC", department_id=d2, db_url=self.db_url)
        h1_ctx = repo.auth_context_from_user_dict(h1)
        h2_ctx = repo.auth_context_from_user_dict(h2)

        cls1 = repo.create_class_group(h1_ctx, c1, "5th", "A", sess, "AIML-5A", db_url=self.db_url)
        sub1 = repo.create_subject(h1_ctx, c1, "5th", "Deep Learning", "AL-502", db_url=self.db_url)
        f1, _ = repo.create_college_user(h1_ctx, "fac_aiml", "FacAiml@2026", "faculty", "Prof AIML", department_id=d1, db_url=self.db_url)
        fac_ctx = repo.auth_context_from_user_dict(f1)
        repo.assign_faculty(h1_ctx, fac_ctx.user_id, cls1, sub1, db_url=self.db_url)

        # Negative RBAC tests: Principal is BLOCKED from HOD & Faculty operational mutations
        bad_fac_p, bad_fac_p_err = repo.create_college_user(
            prin_ctx, "fac_by_prin", "Pass@2026", "faculty", "Blocked Fac", department_id=d1, db_url=self.db_url
        )
        self.assertIsNone(bad_fac_p)
        self.assertIn("hod", (bad_fac_p_err or "").lower())
        with self.assertRaises(PermissionError):
            repo.update_user_status(prin_ctx, fac_ctx.user_id, "inactive", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_class_group(prin_ctx, c1, "5th", "B", sess, "AIML-5B", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_subject(prin_ctx, c1, "5th", "NLP", "AL-503", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.assign_faculty(prin_ctx, fac_ctx.user_id, cls1, sub1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_or_update_student(prin_ctx, cls1, "0191AL999", "Blocked Student", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.bulk_import_student_roster(prin_ctx, cls1, pd.DataFrame([{"Student_ID": "X9"}]), db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.clear_predictions(prin_ctx, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.delete_upload(prin_ctx, 999999, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.save_uploaded_class_records(
                prin_ctx, "p.csv", "AIML-5A", "Deep Learning", "5th",
                pd.DataFrame([{"student_id": "P1", "attendance": 80, "internal_1": 20, "internal_2": 30, "assignment": 8, "practical": 40, "exam_marks": 0, "overall_score": 78, "category": "Good", "main_reason": "x", "recovery_plan": "y"}]),
                class_id=cls1, subject_id=sub1, db_url=self.db_url,
            )

        # Logout audit tracking
        repo.record_logout_event(prin_ctx, db_url=self.db_url)
        log_actions = set(repo.get_audit_logs_df(prin_ctx, limit=50, db_url=self.db_url)["action"])
        self.assertIn("LOGOUT", log_actions)
        h2_ctx = repo.auth_context_from_user_dict(h2)
        _ = (h2_ctx,)  # used immediately below

        # Cross-department isolation for HOD
        bad_fac, bad_err = repo.create_college_user(
            h2_ctx, "fac_wrong", "Wrong@2026", "faculty", "Wrong Fac", department_id=d1, db_url=self.db_url
        )
        self.assertIsNone(bad_fac)
        self.assertIn("outside their assigned department", (bad_err or "").lower())

        with self.assertRaises(PermissionError):
            repo.bulk_import_student_roster(h2_ctx, cls1, pd.DataFrame([{"Student_ID": "X1"}]), db_url=self.db_url)

        # Faculty cannot perform HOD/Principal actions and only sees own audit entries
        with self.assertRaises(PermissionError):
            repo.create_department(fac_ctx, "Illegal Dept", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_course(fac_ctx, d1, "Illegal Course", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_hod_portal_overview_data(fac_ctx, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(prin_ctx, models_dir=self.models_dir, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            ml_pipeline.train_historical_models(h2_ctx, models_dir=self.models_dir, db_url=self.db_url)

        fac_audit_df = repo.get_audit_logs_df(fac_ctx, db_url=self.db_url)
        if not fac_audit_df.empty:
            self.assertTrue((fac_audit_df["user_id"] == fac_ctx.user_id).all())

        # Super Admin login blocked in security layer when deactivated / disabled
        with backend_db.get_session(self.db_url) as s:
            from backend.models import User
            from backend.security import hash_password
            sa = User(
                college_id=None,
                username="legacy_sa",
                password_hash=hash_password("LegacyPass@2026"),
                role="super_admin",
                name="Legacy Super Admin",
                status="inactive",
            )
            s.add(sa)
        auth_sa, err_sa = repo.authenticate_user("legacy_sa", "LegacyPass@2026", db_url=self.db_url)
        self.assertIsNone(auth_sa)
        self.assertTrue(bool(err_sa))

        # Deactivated college_admin (e.g., Ayra_01) cannot log in OR use a cached AuthContext
        with backend_db.get_session(self.db_url) as s:
            from backend.models import User
            from backend.security import hash_password
            dup_row = User(
                college_id=prin_ctx.college_id,
                username="dup_prin",
                password_hash=hash_password("DupPrin@2026"),
                role="college_admin",
                name="Duplicate Principal",
                status="inactive",
            )
            s.add(dup_row)
            s.flush()
            dup_ctx = repo.auth_context_from_user_dict(repo._user_to_dict(dup_row, college_name="SISTec-R"))

        auth_dup, err_dup = repo.authenticate_user("dup_prin", "DupPrin@2026", expected_role="college_admin", db_url=self.db_url)
        self.assertIsNone(auth_dup)
        self.assertIn("deactivated", (err_dup or "").lower())
        with self.assertRaises(PermissionError):
            repo.list_departments_df(dup_ctx, db_url=self.db_url)

        # Secure CLI Principal account recovery utility
        from backend.recover_principal import recover_principal_account

        # Refuses non-Principal accounts & weak passwords
        ok_hod, msg_hod = recover_principal_account("hod_aiml", "ValidNewPass@99", db_url=self.db_url)
        self.assertFalse(ok_hod)
        self.assertIn("not a principal", msg_hod.lower())
        ok_sa, msg_sa = recover_principal_account("legacy_sa", "ValidNewPass@99", db_url=self.db_url)
        self.assertFalse(ok_sa)
        ok_weak, msg_weak = recover_principal_account("prin_sec", "short", db_url=self.db_url)
        self.assertFalse(ok_weak)

        # Recovers active Principal account & logs audit trail
        ok_rec, _ = recover_principal_account("prin_sec", "RecoveredPrin@2026", db_url=self.db_url)
        self.assertTrue(ok_rec)
        auth_rec, err_rec = repo.authenticate_user("prin_sec", "RecoveredPrin@2026", expected_role="college_admin", db_url=self.db_url)
        self.assertIsNone(err_rec)
        self.assertIsNotNone(auth_rec)
        logs_df = repo.get_audit_logs_df(prin_ctx, limit=50, db_url=self.db_url)
        self.assertIn("PRINCIPAL_CLI_RECOVERY", set(logs_df["action"]))


if __name__ == "__main__":
    unittest.main()
