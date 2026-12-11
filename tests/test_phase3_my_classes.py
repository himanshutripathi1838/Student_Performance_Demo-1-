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
from backend.models import MLModelRegistry
from backend.security import anonymize_student_code
import ml_engine


class TestPhase3MyClasses(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmpdir = tempfile.mkdtemp(prefix="edupredict_p3_cls_")
        self.db_path = os.path.join(self.tmpdir, "phase3_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa_dict, _ = repo.bootstrap_first_super_admin(
            "superadmin", "Super@123", "Super Admin", email="sa@test.edu", db_url=self.db_url
        )
        self.sa_ctx = repo.auth_context_from_user_dict(sa_dict)

        col_a_dict = repo.create_college(self.sa_ctx, "Alpha Tech Institute", "ATI", email="alpha@test.edu", address="Bhopal", db_url=self.db_url)
        col_b_dict = repo.create_college(self.sa_ctx, "Beta Engineering College", "BEC", email="beta@test.edu", address="Indore", db_url=self.db_url)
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
        hod_a_dict, _ = repo.create_college_user(self.adm_a_ctx, "hod_a3", "Pass@123", "hod", "HOD Alpha", email="hoda3@test.edu", department_id=dept_cs, db_url=self.db_url)
        self.hod_a_ctx = repo.auth_context_from_user_dict(hod_a_dict)

        # College B hierarchy + HOD
        dept_b = repo.create_department(self.adm_b_ctx, "Information Tech", db_url=self.db_url)
        course_b = repo.create_course(self.adm_b_ctx, dept_b, "B.Tech IT", db_url=self.db_url)
        sess_b = repo.create_academic_session(self.adm_b_ctx, "2025-26", db_url=self.db_url)
        hod_b_dict, _ = repo.create_college_user(self.adm_b_ctx, "hod_b3", "Pass@123", "hod", "HOD Beta", email="hodb3@test.edu", department_id=dept_b, db_url=self.db_url)
        self.hod_b_ctx = repo.auth_context_from_user_dict(hod_b_dict)

        fac_a1_dict, _ = repo.create_college_user(self.hod_a_ctx, "fac_a1", "Pass@123", "faculty", "Prof. Ananya Verma", email="faca1@test.edu", db_url=self.db_url)
        fac_a2_dict, _ = repo.create_college_user(self.hod_a_ctx, "fac_a2", "Pass@123", "faculty", "Prof. Rohit Sharma", email="faca2@test.edu", db_url=self.db_url)
        fac_b1_dict, _ = repo.create_college_user(self.hod_b_ctx, "fac_b1", "Pass@123", "faculty", "Prof. Beta User", email="facb1@test.edu", db_url=self.db_url)

        self.fac_a1_ctx = repo.auth_context_from_user_dict(fac_a1_dict)
        self.fac_a2_ctx = repo.auth_context_from_user_dict(fac_a2_dict)
        self.fac_b1_ctx = repo.auth_context_from_user_dict(fac_b1_dict)

        self.cls_3a = repo.create_class_group(self.hod_a_ctx, course_btech, "Sem 3", "A", sess_2526, "CS-3A", db_url=self.db_url)
        self.cls_7c = repo.create_class_group(self.hod_a_ctx, course_btech, "Sem 7", "C", sess_2526, "CS-7C", db_url=self.db_url)
        self.subj_ds = repo.create_subject(self.hod_a_ctx, course_btech, "Sem 3", "Data Structures", "CS301", db_url=self.db_url)
        self.subj_ai = repo.create_subject(self.hod_a_ctx, course_btech, "Sem 7", "Artificial Intelligence", "CS701", db_url=self.db_url)

        repo.assign_faculty(self.hod_a_ctx, self.fac_a1_ctx.user_id, self.cls_3a, self.subj_ds, db_url=self.db_url)
        repo.assign_faculty(self.hod_a_ctx, self.fac_a2_ctx.user_id, self.cls_7c, self.subj_ai, db_url=self.db_url)

        self.cls_b1 = repo.create_class_group(self.hod_b_ctx, course_b, "Sem 3", "A", sess_b, "IT-3A", db_url=self.db_url)
        self.subj_b1 = repo.create_subject(self.hod_b_ctx, course_b, "Sem 3", "Database Systems", "IT301", db_url=self.db_url)
        repo.assign_faculty(self.hod_b_ctx, self.fac_b1_ctx.user_id, self.cls_b1, self.subj_b1, db_url=self.db_url)

        # Register ML model version row
        with backend_db.get_session(self.db_url) as s:
            m = MLModelRegistry(
                model_name="RandomForest Historical",
                model_version="v2.1.0",
                training_dataset_reference="hist.csv",
                feature_schema="[]",
                evaluation_metrics="{}",
                model_file_reference="rf.joblib",
                is_active=True,
            )
            s.add(m)
            s.flush()
            self.model_id = m.model_id

        def _upload(fac_ctx, cid, cls_id, sub_id, fname, cname, sname, sem, rows):
            df = pd.DataFrame(rows)
            cmap = upload_validator.detect_column_mapping(df.columns.tolist())
            vr = upload_validator.validate_and_prepare_records(
                df, cmap, ml_engine.classify_student_record,
                auth_ctx=fac_ctx, expected_college_id=cid,
                expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
            )
            self.assertTrue(vr["is_valid"], vr.get("errors"))
            return repo.save_uploaded_class_records(
                fac_ctx, fname, cname, sname, sem, vr["valid_df"],
                class_id=cls_id, subject_id=sub_id, db_url=self.db_url,
            )

        self.up_3a = _upload(
            self.fac_a1_ctx, self.col_a, self.cls_3a, self.subj_ds,
            "cs3a.csv", "CS-3A", "Data Structures", "Sem 3",
            [
                {"Student_ID": "ATI301", "Attendance": 92.0, "Internal_1": 28.0, "Internal_2": 36.0, "Assignment": 9.0, "Practical": 45.0, "Previous_Performance": 84.0, "Previous_Backlogs": 0},
                {"Student_ID": "ATI302", "Attendance": 54.0, "Internal_1": 10.0, "Internal_2": 14.0, "Assignment": 4.0, "Practical": 20.0, "Previous_Performance": 45.0, "Previous_Backlogs": 2},
            ],
        )

        self.up_7c = _upload(
            self.fac_a2_ctx, self.col_a, self.cls_7c, self.subj_ai,
            "cs7c.csv", "CS-7C", "Artificial Intelligence", "Sem 7",
            [
                {"Student_ID": "ATI701", "Attendance": 48.0, "Internal_1": 9.0, "Internal_2": 12.0, "Assignment": 3.0, "Practical": 18.0, "Previous_Performance": 42.0, "Previous_Backlogs": 3},
            ],
        )

        self.up_b1 = _upload(
            self.fac_b1_ctx, self.col_b, self.cls_b1, self.subj_b1,
            "it3a.csv", "IT-3A", "Database Systems", "Sem 3",
            [
                {"Student_ID": "BEC301", "Attendance": 89.0, "Internal_1": 26.0, "Internal_2": 34.0, "Assignment": 9.0, "Practical": 43.0, "Previous_Performance": 80.0, "Previous_Backlogs": 0},
            ],
        )

        # Log attendance, marks update, mentoring, and versioned prediction for ATI302
        anon_302 = anonymize_student_code("ATI302")
        self.anon_302 = anon_302
        repo.add_intervention(
            self.fac_a1_ctx, self.up_3a, anon_302, "Data Structures",
            "Daily attendance follow-up and DSA tutorial", 40.0, db_url=self.db_url,
        )
        repo.record_bulk_attendance(
            self.fac_a1_ctx, self.up_3a, "2026-03-01",
            [(anon_302, "Present")], ml_engine.classify_student_record, db_url=self.db_url,
        )
        repo.update_student_marks(
            self.fac_a1_ctx, self.up_3a, anon_302,
            16.0, 20.0, 6.0, 28.0, 0.0, ml_engine.classify_student_record, db_url=self.db_url,
        )
        recs = repo.get_academic_records_df(self.fac_a1_ctx, upload_id=self.up_3a, db_url=self.db_url)
        r302 = recs[recs["student_id"] == anon_302].iloc[0]
        repo.insert_prediction(
            self.fac_a1_ctx,
            student_id=anon_302,
            attendance=float(r302["attendance"]),
            internal_1=float(r302["internal_1"]),
            internal_2=float(r302["internal_2"]),
            assignment=float(r302["assignment"]),
            practical=float(r302["practical"]),
            exam_marks=0.0,
            overall_score=float(r302["overall_score"]),
            predicted_final_marks=56.0,
            category="Average",
            ml_category="Average",
            confidence=82.5,
            main_reason="Improved internal assessment scores",
            record_id=int(r302["record_id"]),
            model_id=self.model_id,
            db_url=self.db_url,
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_class_cards_and_roster(self):
        cards_res = repo.get_faculty_class_cards(self.fac_a1_ctx, db_url=self.db_url)
        cards = cards_res["cards"]
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["course_name"], "B.Tech CS")
        self.assertEqual(card["semester"], "Sem 3")
        self.assertEqual(card["section"], "A")
        self.assertEqual(card["session_name"], "2025-26")
        self.assertEqual(card["subject_name"], "Data Structures")
        self.assertEqual(card["total_students"], 2)

        roster = repo.get_class_subject_roster(self.fac_a1_ctx, self.cls_3a, self.subj_ds, db_url=self.db_url)
        df = roster["roster_df"]
        self.assertEqual(len(df), 2)
        s302 = df[df["student_id"] == self.anon_302].iloc[0]
        self.assertTrue(s302["has_record"])
        self.assertEqual(s302["latest_prediction"], "Average")
        self.assertEqual(s302["model_version"], "v2.1.0")
        self.assertAlmostEqual(s302["previous_performance"], 45.0)
        self.assertEqual(int(s302["previous_backlogs"]), 2)

    def test_individual_student_profile_detail(self):
        prof = repo.get_student_profile_detail(self.fac_a1_ctx, self.cls_3a, self.subj_ds, self.anon_302, db_url=self.db_url)
        self.assertEqual(prof["student_id"], self.anon_302)
        self.assertEqual(prof["class_info"]["subject_name"], "Data Structures")
        self.assertIsNotNone(prof["overview"])
        self.assertEqual(prof["latest_prediction"]["model_version"], "v2.1.0")
        self.assertEqual(prof["latest_prediction"]["predicted_category"], "Average")
        self.assertFalse(prof["attendance_logs_df"].empty)
        self.assertFalse(prof["marks_logs_df"].empty)
        self.assertFalse(prof["mentoring_history_df"].empty)
        # update_student_marks updates latest_overall on interventions
        self.assertGreater(float(prof["mentoring_history_df"].iloc[0]["delta"]), 0.0)

    def test_multitenant_and_assignment_security_blocks(self):
        anon_701 = anonymize_student_code("ATI701")
        anon_b301 = anonymize_student_code("BEC301")

        # Same college, unassigned class/subject -> PermissionError
        with self.assertRaises(PermissionError):
            repo.get_class_subject_roster(self.fac_a1_ctx, self.cls_7c, self.subj_ai, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_student_profile_detail(self.fac_a1_ctx, self.cls_7c, self.subj_ai, anon_701, db_url=self.db_url)

        # Cross-college -> PermissionError
        with self.assertRaises(PermissionError):
            repo.get_class_subject_roster(self.fac_a1_ctx, self.cls_b1, self.subj_b1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.get_student_profile_detail(self.fac_a1_ctx, self.cls_b1, self.subj_b1, anon_b301, db_url=self.db_url)

        # Accessing student from another class using assigned class_id -> ValueError
        with self.assertRaises(ValueError):
            repo.get_student_profile_detail(self.fac_a1_ctx, self.cls_3a, self.subj_ds, anon_701, db_url=self.db_url)

        # Super Admin disallowed on faculty workspace methods
        with self.assertRaises(PermissionError):
            repo.get_faculty_class_cards(self.sa_ctx, db_url=self.db_url)


if __name__ == "__main__":
    unittest.main()
