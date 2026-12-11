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
from backend import repositories as repo
from backend import upload_validator
from backend.migrations import run_migrations
from backend.security import AuthContext
from ui import faculty_dashboard_views
import ml_engine


class TestPhase2FacultyDashboard(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p2_fac_")
        self.db_path = os.path.join(self.tmpdir, "phase2_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin(
            "superadmin", "Super@123", "Super Admin", email="sa@test.edu", db_url=self.db_url
        )
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        # Create College A and College B
        col_a_dict = repo.create_college(self.sa_ctx, "Alpha Tech Institute", "ATI", email="alpha@test.edu", address="Bhopal, MP", db_url=self.db_url)
        col_b_dict = repo.create_college(self.sa_ctx, "Beta Engineering College", "BEC", email="beta@test.edu", address="Indore, MP", db_url=self.db_url)
        self.col_a = col_a_dict["college_id"]
        self.col_b = col_b_dict["college_id"]

        adm_a_dict = repo.create_college_admin(self.sa_ctx, self.col_a, "adm_a", "Pass@123", "Admin Alpha", email="adma@test.edu", db_url=self.db_url)
        adm_b_dict = repo.create_college_admin(self.sa_ctx, self.col_b, "adm_b", "Pass@123", "Admin Beta", email="admb@test.edu", db_url=self.db_url)
        self.adm_a_ctx = repo.auth_context_from_user_dict(adm_a_dict)
        self.adm_b_ctx = repo.auth_context_from_user_dict(adm_b_dict)

        # College A hierarchy + HOD
        dept_cs = repo.create_department(self.adm_a_ctx, "Computer Science", db_url=self.db_url)
        course_btech = repo.create_course(self.adm_a_ctx, dept_cs, "B.Tech CS", db_url=self.db_url)
        sess_2526 = repo.create_academic_session(self.adm_a_ctx, "2025-26", db_url=self.db_url)
        hod_a_dict, _ = repo.create_college_user(self.adm_a_ctx, "hod_a", "Pass@123", "hod", "HOD Alpha", email="hoda@test.edu", department_id=dept_cs, db_url=self.db_url)
        self.hod_a_ctx = repo.auth_context_from_user_dict(hod_a_dict)

        # College B hierarchy + HOD
        dept_b = repo.create_department(self.adm_b_ctx, "Information Tech", db_url=self.db_url)
        course_b = repo.create_course(self.adm_b_ctx, dept_b, "B.Tech IT", db_url=self.db_url)
        sess_b = repo.create_academic_session(self.adm_b_ctx, "2025-26", db_url=self.db_url)
        hod_b_dict, _ = repo.create_college_user(self.adm_b_ctx, "hod_b", "Pass@123", "hod", "HOD Beta", email="hodb@test.edu", department_id=dept_b, db_url=self.db_url)
        self.hod_b_ctx = repo.auth_context_from_user_dict(hod_b_dict)

        # Faculty users created by respective HODs
        fac_a1_dict, _ = repo.create_college_user(self.hod_a_ctx, "fac_a1", "Pass@123", "faculty", "Prof. Ananya Verma", email="faca1@test.edu", db_url=self.db_url)
        fac_a2_dict, _ = repo.create_college_user(self.hod_a_ctx, "fac_a2", "Pass@123", "faculty", "Prof. Rohit Sharma", email="faca2@test.edu", db_url=self.db_url)
        fac_b1_dict, _ = repo.create_college_user(self.hod_b_ctx, "fac_b1", "Pass@123", "faculty", "Prof. Beta User", email="facb1@test.edu", db_url=self.db_url)

        self.fac_a1_ctx = repo.auth_context_from_user_dict(fac_a1_dict)
        self.fac_a2_ctx = repo.auth_context_from_user_dict(fac_a2_dict)
        self.fac_b1_ctx = repo.auth_context_from_user_dict(fac_b1_dict)
        self.fac_a1_id = self.fac_a1_ctx.user_id

        # College A classes & subjects by HOD A
        self.cls_3a = repo.create_class_group(self.hod_a_ctx, course_btech, "Sem 3", "A", sess_2526, "CS-3A", db_url=self.db_url)
        self.cls_5b = repo.create_class_group(self.hod_a_ctx, course_btech, "Sem 5", "B", sess_2526, "CS-5B", db_url=self.db_url)
        self.cls_7c = repo.create_class_group(self.hod_a_ctx, course_btech, "Sem 7", "C", sess_2526, "CS-7C", db_url=self.db_url)

        self.subj_ds = repo.create_subject(self.hod_a_ctx, course_btech, "Sem 3", "Data Structures", "CS301", db_url=self.db_url)
        self.subj_algo = repo.create_subject(self.hod_a_ctx, course_btech, "Sem 5", "Algorithms", "CS501", db_url=self.db_url)
        self.subj_ai = repo.create_subject(self.hod_a_ctx, course_btech, "Sem 7", "Artificial Intelligence", "CS701", db_url=self.db_url)

        # Assign CS-3A + DS and CS-5B + Algo to fac_a1; assign CS-7C + AI to fac_a2
        repo.assign_faculty(self.hod_a_ctx, self.fac_a1_ctx.user_id, self.cls_3a, self.subj_ds, db_url=self.db_url)
        repo.assign_faculty(self.hod_a_ctx, self.fac_a1_ctx.user_id, self.cls_5b, self.subj_algo, db_url=self.db_url)
        repo.assign_faculty(self.hod_a_ctx, self.fac_a2_ctx.user_id, self.cls_7c, self.subj_ai, db_url=self.db_url)

        # College B class & assignment by HOD B
        self.cls_b1 = repo.create_class_group(self.hod_b_ctx, course_b, "Sem 3", "A", sess_b, "IT-3A", db_url=self.db_url)
        self.subj_b1 = repo.create_subject(self.hod_b_ctx, course_b, "Sem 3", "Database Systems", "IT301", db_url=self.db_url)
        repo.assign_faculty(self.hod_b_ctx, self.fac_b1_ctx.user_id, self.cls_b1, self.subj_b1, db_url=self.db_url)

        def _upload_records(fac_ctx, cid, cls_id, sub_id, fname, cname, sname, semester, rows):
            raw = pd.DataFrame(rows)
            cmap = upload_validator.detect_column_mapping(raw.columns.tolist())
            vr = upload_validator.validate_and_prepare_records(
                raw, cmap, ml_engine.classify_student_record,
                auth_ctx=fac_ctx, expected_college_id=cid,
                expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
            )
            self.assertTrue(vr["is_valid"], vr.get("errors"))
            return repo.save_uploaded_class_records(
                fac_ctx, fname, cname, sname, semester, vr["valid_df"],
                class_id=cls_id, subject_id=sub_id, db_url=self.db_url,
            )

        # CS-3A: 3 students -> 1 Good, 1 Average, 1 At Risk
        self.up_3a = _upload_records(
            self.fac_a1_ctx, self.col_a, self.cls_3a, self.subj_ds,
            "cs3a_ds.csv", "CS-3A", "Data Structures", "Sem 3",
            [
                {"Student_ID": "ATI301", "Attendance": 92.0, "Internal_1": 28.0, "Internal_2": 37.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 84.0, "Previous_Backlogs": 0},
                {"Student_ID": "ATI302", "Attendance": 76.0, "Internal_1": 18.0, "Internal_2": 26.0, "Assignment": 7.0, "Practical": 33.0, "Previous_Performance": 65.0, "Previous_Backlogs": 0},
                {"Student_ID": "ATI303", "Attendance": 54.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0, "Previous_Performance": 45.0, "Previous_Backlogs": 2},
            ],
        )

        # CS-5B: 2 students -> 1 Good, 1 At Risk
        self.up_5b = _upload_records(
            self.fac_a1_ctx, self.col_a, self.cls_5b, self.subj_algo,
            "cs5b_algo.csv", "CS-5B", "Algorithms", "Sem 5",
            [
                {"Student_ID": "ATI501", "Attendance": 90.0, "Internal_1": 27.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 44.0, "Previous_Performance": 81.0, "Previous_Backlogs": 0},
                {"Student_ID": "ATI502", "Attendance": 58.0, "Internal_1": 11.0, "Internal_2": 15.0, "Assignment": 4.0, "Practical": 22.0, "Previous_Performance": 48.0, "Previous_Backlogs": 1},
            ],
        )

        # CS-7C (fac_a2 only): must NOT leak to fac_a1
        self.up_7c = _upload_records(
            self.fac_a2_ctx, self.col_a, self.cls_7c, self.subj_ai,
            "cs7c_ai.csv", "CS-7C", "Artificial Intelligence", "Sem 7",
            [
                {"Student_ID": "ATI701", "Attendance": 45.0, "Internal_1": 9.0, "Internal_2": 12.0, "Assignment": 3.0, "Practical": 18.0, "Previous_Performance": 42.0, "Previous_Backlogs": 3},
            ],
        )

        # IT-3A (College B): must NOT leak to College A
        self.up_b1 = _upload_records(
            self.fac_b1_ctx, self.col_b, self.cls_b1, self.subj_b1,
            "it3a_dbms.csv", "IT-3A", "Database Systems", "Sem 3",
            [
                {"Student_ID": "BEC301", "Attendance": 91.0, "Internal_1": 27.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 44.0, "Previous_Performance": 82.0, "Previous_Backlogs": 0},
            ],
        )

        # Mentoring plans: 1 Pending, 1 Completed
        repo.add_intervention(
            self.fac_a1_ctx, self.up_3a, "ATI303", "Data Structures",
            "Weekly attendance check & remedial lab",
            39.0, db_url=self.db_url,
        )
        repo.add_intervention(
            self.fac_a1_ctx, self.up_5b, "ATI502", "Algorithms",
            "Counseling completed",
            45.0, db_url=self.db_url,
        )
        all_ivs = repo.get_interventions_df(self.fac_a1_ctx, db_url=self.db_url)
        algo_iv = all_ivs[all_ivs["subject"] == "Algorithms"].iloc[0]
        repo.update_intervention_status(self.fac_a1_ctx, int(algo_iv["id"]), "Completed", db_url=self.db_url)

        # Save one prediction linked to fac_a1's first CS-3A record
        recs_a1 = repo.get_academic_records_df(self.fac_a1_ctx, upload_id=self.up_3a, db_url=self.db_url)
        top_row = recs_a1.iloc[0]
        repo.insert_prediction(
            self.fac_a1_ctx,
            student_id=str(top_row["student_id"]),
            attendance=float(top_row["attendance"]),
            internal_1=float(top_row["internal_1"]),
            internal_2=float(top_row["internal_2"]),
            assignment=float(top_row["assignment"]),
            practical=float(top_row["practical"]),
            exam_marks=0.0,
            overall_score=float(top_row["overall_score"]),
            predicted_final_marks=84.0,
            category=str(top_row["category"]),
            ml_category=str(top_row["category"]),
            confidence=91.0,
            main_reason="Strong internals & attendance",
            record_id=int(top_row["record_id"]),
            db_url=self.db_url,
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_nine_faculty_navigation_sections_defined(self):
        expected = [
            "Dashboard",
            "My Classes",
            "Data Management",
            "Model Training",
            "Performance Prediction",
            "Academic Analytics",
            "Mentoring & Interventions",
            "Reports & History",
            "My Profile & Settings",
        ]
        self.assertEqual(faculty_dashboard_views.FACULTY_SECTIONS, expected)

    def test_dashboard_real_database_metrics_and_isolation(self):
        dash = repo.get_faculty_dashboard_data(self.fac_a1_ctx, db_url=self.db_url)
        m = dash["metrics"]

        self.assertEqual(m["assigned_classes"], 2)
        self.assertEqual(m["assigned_subjects"], 2)
        self.assertEqual(m["assigned_students"], 5)
        self.assertEqual(m["recent_uploads_count"], 2)
        self.assertEqual(m["good_count"], 2)
        self.assertEqual(m["avg_count"], 1)
        self.assertEqual(m["risk_count"], 2)
        self.assertEqual(m["students_requiring_review"], 2)
        self.assertEqual(m["pending_mentoring"], 1)
        # save_uploaded_class_records writes 5 predictions + 1 explicit insert_prediction = 6
        self.assertEqual(dash["latest_prediction_summary"]["saved_predictions_count"], 6)
        self.assertFalse(dash["recent_activities_df"].empty)

        upload_names = set(dash["recent_uploads_df"]["dataset_name"].tolist())
        self.assertEqual(upload_names, {"cs3a_ds.csv", "cs5b_algo.csv"})

        # Class filter narrows all metrics to CS-3A only
        dash_3a = repo.get_faculty_dashboard_data(self.fac_a1_ctx, class_filter="CS-3A", db_url=self.db_url)
        m3 = dash_3a["metrics"]
        self.assertEqual(m3["assigned_classes"], 1)
        self.assertEqual(m3["assigned_students"], 3)
        self.assertEqual(m3["good_count"], 1)
        self.assertEqual(m3["avg_count"], 1)
        self.assertEqual(m3["risk_count"], 1)
        self.assertEqual(m3["pending_mentoring"], 1)

    def test_profile_and_security_enforcement(self):
        prof = repo.get_faculty_profile_info(self.fac_a1_ctx, db_url=self.db_url)
        self.assertEqual(prof["college_name"], "Alpha Tech Institute")
        self.assertEqual(prof["departments"], ["Computer Science"])
        self.assertEqual(prof["assigned_classes_count"], 2)
        self.assertEqual(prof["assigned_students_count"], 5)

        dash_b = repo.get_faculty_dashboard_data(self.fac_b1_ctx, db_url=self.db_url)
        self.assertEqual(dash_b["metrics"]["assigned_classes"], 1)
        self.assertEqual(dash_b["metrics"]["assigned_students"], 1)
        self.assertEqual(set(dash_b["recent_uploads_df"]["dataset_name"]), {"it3a_dbms.csv"})

        with self.assertRaises(PermissionError):
            repo.get_faculty_dashboard_data(self.sa_ctx, db_url=self.db_url)

        spoofed = AuthContext(
            user_id=self.fac_a1_id, username="fac_a1", role="faculty", college_id=self.col_b, name="Spoof"
        )
        with self.assertRaises(PermissionError):
            repo.get_faculty_dashboard_data(spoofed, db_url=self.db_url)


if __name__ == "__main__":
    unittest.main()
