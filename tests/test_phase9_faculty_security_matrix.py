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
from backend.migrations import run_migrations
from backend.models import TrainingHistory
from backend.security import AuthContext, anonymize_student_code
import ml_engine


class TestPhase9FacultySecurityMatrix(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p9_fac_")
        self.db_path = os.path.join(self.tmpdir, "phase9_fac_sec.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin("sa9f", "SuperPass99", "Super Admin", db_url=self.db_url)
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        col_a = repo.create_college(self.sa_ctx, "Security College Alpha", "SCA", db_url=self.db_url)
        col_b = repo.create_college(self.sa_ctx, "Security College Beta", "SCB", db_url=self.db_url)
        self.col_a = col_a["college_id"]
        self.col_b = col_b["college_id"]

        self.adm_a = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a9f", "Pass@123", "Admin Alpha", db_url=self.db_url)
        )
        self.adm_b = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b9f", "Pass@123", "Admin Beta", db_url=self.db_url)
        )

        d_a = repo.create_department(self.adm_a, "CSE", db_url=self.db_url)
        c_a = repo.create_course(self.adm_a, d_a, "B.Tech CSE", db_url=self.db_url)
        s_a = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a_d, _ = repo.create_college_user(self.adm_a, "hod_a9f", "Pass@123", "hod", "HOD Alpha", department_id=d_a, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a_d)

        d_b = repo.create_department(self.adm_b, "IT", db_url=self.db_url)
        c_b = repo.create_course(self.adm_b, d_b, "B.Tech IT", db_url=self.db_url)
        s_b = repo.create_academic_session(self.adm_b, "2026-27", db_url=self.db_url)
        hod_b_d, _ = repo.create_college_user(self.adm_b, "hod_b9f", "Pass@123", "hod", "HOD Beta", department_id=d_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b_d)

        # Two faculty in College A sharing the EXACT SAME display name ("Prof. Identical")
        f_a1, _ = repo.create_college_user(self.hod_a, "fac_a1", "Pass@123", "faculty", "Prof. Identical", db_url=self.db_url)
        f_a2, _ = repo.create_college_user(self.hod_a, "fac_a2", "Pass@123", "faculty", "Prof. Identical", db_url=self.db_url)
        f_b1, _ = repo.create_college_user(self.hod_b, "fac_b1", "Pass@123", "faculty", "Prof. Identical", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(f_a1)
        self.fac_a2 = repo.auth_context_from_user_dict(f_a2)
        self.fac_b1 = repo.auth_context_from_user_dict(f_b1)

        self.cls_a1 = repo.create_class_group(self.hod_a, c_a, "Sem 4", "A", s_a, "CSE-4A", db_url=self.db_url)
        self.cls_a2 = repo.create_class_group(self.hod_a, c_a, "Sem 4", "B", s_a, "CSE-4B", db_url=self.db_url)
        self.sub_a1 = repo.create_subject(self.hod_a, c_a, "Sem 4", "DBMS", "CS401", db_url=self.db_url)
        self.sub_a2 = repo.create_subject(self.hod_a, c_a, "Sem 4", "Networks", "CS402", db_url=self.db_url)
        self.asg_a1 = repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls_a1, self.sub_a1, db_url=self.db_url)
        self.asg_a2 = repo.assign_faculty(self.hod_a, self.fac_a2.user_id, self.cls_a2, self.sub_a2, db_url=self.db_url)

        self.cls_b1 = repo.create_class_group(self.hod_b, c_b, "Sem 4", "A", s_b, "IT-4A", db_url=self.db_url)
        self.sub_b1 = repo.create_subject(self.hod_b, c_b, "Sem 4", "Software Engg", "IT401", db_url=self.db_url)
        self.asg_b1 = repo.assign_faculty(self.hod_b, self.fac_b1.user_id, self.cls_b1, self.sub_b1, db_url=self.db_url)

        def _seed_upload(fac_ctx, cid, cls_id, sub_id, fname, cname, sname, sid):
            df = pd.DataFrame([
                {"Student_ID": sid, "Attendance": 54.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0}
            ])
            cmap = upload_validator.detect_column_mapping(df.columns.tolist())
            vr = upload_validator.validate_and_prepare_records(
                df, cmap, ml_engine.classify_student_record,
                auth_ctx=fac_ctx, expected_college_id=cid,
                expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
            )
            self.assertTrue(vr["is_valid"], vr.get("errors"))
            return repo.save_uploaded_class_records(
                fac_ctx, fname, cname, sname, "Sem 4", vr["valid_df"],
                class_id=cls_id, subject_id=sub_id, generate_predictions=False, db_url=self.db_url,
            )

        self.up_a1 = _seed_upload(self.fac_a1, self.col_a, self.cls_a1, self.sub_a1, "a1.csv", "CSE-4A", "DBMS", "A1-001")
        self.up_a2 = _seed_upload(self.fac_a2, self.col_a, self.cls_a2, self.sub_a2, "a2.csv", "CSE-4B", "Networks", "A2-001")
        self.up_b1 = _seed_upload(self.fac_b1, self.col_b, self.cls_b1, self.sub_b1, "b1.csv", "IT-4A", "Software Engg", "B1-001")

        self.rec_a2 = int(repo.get_academic_records_df(self.fac_a2, upload_id=self.up_a2, db_url=self.db_url).iloc[0]["record_id"])
        self.rec_b1 = int(repo.get_academic_records_df(self.fac_b1, upload_id=self.up_b1, db_url=self.db_url).iloc[0]["record_id"])

        self.iv_a2 = repo.create_mentoring_plan(
            self.fac_a2, anonymize_student_code("A2-001"), self.cls_a2, self.sub_a2,
            "Faculty A2 private mentoring plan", upload_id=self.up_a2, db_url=self.db_url,
        )
        self.iv_b1 = repo.create_mentoring_plan(
            self.fac_b1, anonymize_student_code("B1-001"), self.cls_b1, self.sub_b1,
            "Faculty B1 private mentoring plan", upload_id=self.up_b1, db_url=self.db_url,
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_complete_cross_college_and_same_college_isolation_matrix(self):
        anon_a2 = anonymize_student_code("A2-001")
        anon_b1 = anonymize_student_code("B1-001")

        # 1. Even with identical display names ("Prof. Identical"), mentoring/dashboard/reports never bleed
        self.assertTrue(repo.get_interventions_df(self.fac_a1, db_url=self.db_url).empty)
        dash_a1 = repo.get_faculty_dashboard_data(self.fac_a1, db_url=self.db_url)
        self.assertEqual(dash_a1["metrics"]["pending_mentoring"], 0)
        self.assertEqual(set(dash_a1["recent_uploads_df"]["dataset_name"]), {"a1.csv"})

        rep_a1 = repo.get_faculty_reports_data(self.fac_a1, db_url=self.db_url)
        self.assertTrue(rep_a1["mentoring_reports_df"].empty)
        self.assertEqual(set(rep_a1["subject_wise_df"]["Subject"]), {"DBMS"})

        ana_a1 = repo.get_faculty_academic_analytics_data(self.fac_a1, db_url=self.db_url)
        self.assertEqual(set(ana_a1["latest_records_df"]["subject"]), {"DBMS"})

        # 2. All write/read/predict/profile/upload/attendance/failed-audit endpoints block fac_a1 against a2 & b1
        for bad_cls, bad_sub, bad_up, bad_rec, bad_iv, bad_stu in [
            (self.cls_a2, self.sub_a2, self.up_a2, self.rec_a2, self.iv_a2, anon_a2),
            (self.cls_b1, self.sub_b1, self.up_b1, self.rec_b1, self.iv_b1, anon_b1),
        ]:
            with self.assertRaises(PermissionError):
                repo.get_class_subject_roster(self.fac_a1, bad_cls, bad_sub, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.get_student_profile_detail(self.fac_a1, bad_cls, bad_sub, bad_stu, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.record_failed_upload_attempt(self.fac_a1, "x.csv", bad_cls, bad_sub, 1, "err", db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.generate_predictions_for_upload(self.fac_a1, bad_up, ml_pipeline.apply_active_model_or_policy, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.update_student_marks(self.fac_a1, bad_up, bad_stu, 20, 30, 8, 40, 0, ml_engine.classify_student_record, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.record_bulk_attendance(self.fac_a1, bad_up, "2026-03-01", [(bad_stu, "Present")], ml_engine.classify_student_record, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.import_bulk_attendance_sheet(self.fac_a1, bad_up, "2026-03-01", pd.DataFrame([{"Student_ID": bad_stu, "Attendance": 90}]), ml_engine.classify_student_record, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.delete_upload(self.fac_a1, bad_up, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.insert_prediction(self.fac_a1, bad_stu, 80, 20, 30, 8, 40, 0, 75, 75, "Good", "Good", 0.0, "x", record_id=bad_rec, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.get_latest_prediction_for_record(self.fac_a1, bad_rec, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.create_mentoring_plan(self.fac_a1, bad_stu, bad_cls, bad_sub, "Illegal plan", db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.update_mentoring_plan(self.fac_a1, bad_iv, status="Completed", db_url=self.db_url)

    def test_assignment_revocation_user_deactivation_and_role_spoofing(self):
        # 1. AuthContext spoofing checks (claiming other college, elevated role, or wrong user)
        spoof_col = AuthContext(user_id=self.fac_a1.user_id, username="fac_a1", role="faculty", college_id=self.col_b, name="Spoof")
        spoof_role = AuthContext(user_id=self.fac_a1.user_id, username="fac_a1", role="college_admin", college_id=self.col_a, name="Spoof")
        for ctx in (spoof_col, spoof_role):
            with self.assertRaises(PermissionError):
                repo.get_faculty_dashboard_data(ctx, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.get_faculty_reports_data(ctx, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.get_mentoring_workspace_data(ctx, db_url=self.db_url)

        # 2. Live Assignment Revocation immediately cuts off access for fac_a1
        repo.revoke_faculty_assignment(self.hod_a, self.asg_a1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_class_subject_roster(self.fac_a1, self.cls_a1, self.sub_a1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.generate_predictions_for_upload(self.fac_a1, self.up_a1, ml_pipeline.apply_active_model_or_policy, db_url=self.db_url)
        self.assertEqual(repo.get_faculty_dashboard_data(self.fac_a1, db_url=self.db_url)["metrics"]["assigned_classes"], 0)
        self.assertTrue(repo.get_faculty_reports_data(self.fac_a1, db_url=self.db_url)["student_wise_df"].empty)

        # 3. Account Deactivation immediately invalidates AuthContext
        repo.update_user_status(self.hod_b, self.fac_b1.user_id, "inactive", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_faculty_dashboard_data(self.fac_b1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_faculty_profile_info(self.fac_b1, db_url=self.db_url)

        # 4. Critical ML Rule invariant: pre-exam uploads never train supervised models automatically
        with backend_db.get_session(self.db_url) as s:
            self.assertEqual(s.query(TrainingHistory).count(), 0)
        self.assertNotIn("exam_marks", ml_pipeline.PRE_EXAM_FEATURE_COLS)


if __name__ == "__main__":
    unittest.main()
