import json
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
from backend.models import User
from backend.security import AuthContext
import ml_engine


class TestPhase9SecurityAndIsolation(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p9_")
        self.db_path = os.path.join(self.tmp_dir, "phase9_security.db")
        self.models_dir = os.path.join(self.tmp_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("super_p9", "SuperPass!99", "Platform SA", email="sa9@platform.edu", db_url=self.db_url)
        self.sa = repo.auth_context_from_user_dict(sa)

        self.col_a = repo.create_college(self.sa, "College A Tech", "COLA", email="a@edu.in", db_url=self.db_url)
        self.col_b = repo.create_college(self.sa, "College B Engg", "COLB", email="b@edu.in", db_url=self.db_url)
        self.cid_a = self.col_a["college_id"]
        self.cid_b = self.col_b["college_id"]

        self.adm_a_dict = repo.create_college_admin(self.sa, self.cid_a, "admin_a9", "AdminAPass!9", "Admin A", db_url=self.db_url)
        self.adm_b_dict = repo.create_college_admin(self.sa, self.cid_b, "admin_b9", "AdminBPass!9", "Admin B", db_url=self.db_url)
        self.adm_a = repo.auth_context_from_user_dict(self.adm_a_dict)
        self.adm_b = repo.auth_context_from_user_dict(self.adm_b_dict)

        # College A hierarchy + HOD + assignments
        d_a = repo.create_department(self.adm_a, "CSE-A", db_url=self.db_url)
        c_a = repo.create_course(self.adm_a, d_a, "B.Tech CSE", db_url=self.db_url)
        s_a = repo.create_academic_session(self.adm_a, "2026-27", db_url=self.db_url)
        hod_a_d, _ = repo.create_college_user(self.adm_a, "hod_a9", "HodAPass!9", "hod", "HOD A", department_id=d_a, db_url=self.db_url)
        self.hod_a = repo.auth_context_from_user_dict(hod_a_d)

        # College B hierarchy + HOD + assignment
        d_b = repo.create_department(self.adm_b, "IT-B", db_url=self.db_url)
        c_b = repo.create_course(self.adm_b, d_b, "B.Tech IT", db_url=self.db_url)
        s_b = repo.create_academic_session(self.adm_b, "2026-27", db_url=self.db_url)
        hod_b_d, _ = repo.create_college_user(self.adm_b, "hod_b9", "HodBPass!9", "hod", "HOD B", department_id=d_b, db_url=self.db_url)
        self.hod_b = repo.auth_context_from_user_dict(hod_b_d)

        self.fac_a1_dict, _ = repo.create_college_user(self.hod_a, "fac_a1", "FacAPass1!", "faculty", "Faculty A1", db_url=self.db_url)
        self.fac_a2_dict, _ = repo.create_college_user(self.hod_a, "fac_a2", "FacAPass2!", "faculty", "Faculty A2", db_url=self.db_url)
        self.fac_b1_dict, _ = repo.create_college_user(self.hod_b, "fac_b1", "FacBPass1!", "faculty", "Faculty B1", db_url=self.db_url)
        self.fac_a1 = repo.auth_context_from_user_dict(self.fac_a1_dict)
        self.fac_a2 = repo.auth_context_from_user_dict(self.fac_a2_dict)
        self.fac_b1 = repo.auth_context_from_user_dict(self.fac_b1_dict)

        self.cls_a1 = repo.create_class_group(self.hod_a, c_a, "5th", "A", s_a, "CSE-5A", db_url=self.db_url)
        self.cls_a2 = repo.create_class_group(self.hod_a, c_a, "5th", "B", s_a, "CSE-5B", db_url=self.db_url)
        self.sub_a1 = repo.create_subject(self.hod_a, c_a, "5th", "Machine Learning", "CS501", db_url=self.db_url)
        self.sub_a2 = repo.create_subject(self.hod_a, c_a, "5th", "DBMS", "CS502", db_url=self.db_url)
        self.asg_a1 = repo.assign_faculty(self.hod_a, self.fac_a1.user_id, self.cls_a1, self.sub_a1, db_url=self.db_url)
        self.asg_a2 = repo.assign_faculty(self.hod_a, self.fac_a2.user_id, self.cls_a2, self.sub_a2, db_url=self.db_url)

        self.cls_b1 = repo.create_class_group(self.hod_b, c_b, "5th", "A", s_b, "IT-5A", db_url=self.db_url)
        self.sub_b1 = repo.create_subject(self.hod_b, c_b, "5th", "Operating Systems", "IT501", db_url=self.db_url)
        self.asg_b1 = repo.assign_faculty(self.hod_b, self.fac_b1.user_id, self.cls_b1, self.sub_b1, db_url=self.db_url)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _sheet(self, prefix: str, n: int) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "Student_ID": f"{prefix}-{i+1:03d}",
                "Attendance": 88.0 if i % 2 == 0 else 50.0,
                "Internal_1": 24.0 if i % 2 == 0 else 9.0,
                "Internal_2": 36.0 if i % 2 == 0 else 14.0,
                "Assignment": 9.0 if i % 2 == 0 else 4.0,
                "Practical": 44.0 if i % 2 == 0 else 20.0,
                "Previous_Performance": 80.0 if i % 2 == 0 else 45.0,
                "Previous_Backlogs": 0 if i % 2 == 0 else 2,
            }
            for i in range(n)
        ])

    def test_full_section13_security_and_multitenant_matrix(self):
        # 1. Verify passwords are NEVER stored in plaintext in DB
        with backend_db.get_session(self.db_url) as session:
            for u in session.query(User).all():
                self.assertNotIn("Pass", u.password_hash)
                self.assertTrue(u.password_hash.startswith(("scrypt:", "pbkdf2:")))

        # 2. Validate & upload data for Faculty A1, A2, and B1
        def _val_and_save(fac_ctx, cid, cls_id, sub_id, fname, cname, sname, prefix, count):
            raw = self._sheet(prefix, count)
            cmap = upload_validator.detect_column_mapping(raw.columns.tolist())
            vr = upload_validator.validate_and_prepare_records(
                raw, cmap, ml_engine.classify_student_record,
                auth_ctx=fac_ctx, expected_college_id=cid,
                expected_class_id=cls_id, expected_subject_id=sub_id, db_url=self.db_url,
            )
            self.assertTrue(vr["is_valid"])
            return repo.save_uploaded_class_records(
                fac_ctx, fname, cname, sname, "5th", vr["valid_df"],
                class_id=cls_id, subject_id=sub_id, db_url=self.db_url,
            )

        up_a1 = _val_and_save(self.fac_a1, self.cid_a, self.cls_a1, self.sub_a1, "a1.csv", "CSE-5A", "Machine Learning", "COLA-S", 4)
        up_a2 = _val_and_save(self.fac_a2, self.cid_a, self.cls_a2, self.sub_a2, "a2.csv", "CSE-5B", "DBMS", "COLA2-S", 3)
        up_b1 = _val_and_save(self.fac_b1, self.cid_b, self.cls_b1, self.sub_b1, "b1.csv", "IT-5A", "Operating Systems", "COLB-S", 5)

        # Log mentoring interventions in A and B
        recs_a1 = repo.get_academic_records_df(self.fac_a1, upload_id=up_a1, db_url=self.db_url)
        recs_b1 = repo.get_academic_records_df(self.fac_b1, upload_id=up_b1, db_url=self.db_url)
        repo.add_intervention(self.fac_a1, up_a1, recs_a1.iloc[0]["student_id"], "Machine Learning", "Extra lab", 50.0, db_url=self.db_url)
        repo.add_intervention(self.fac_b1, up_b1, recs_b1.iloc[0]["student_id"], "Operating Systems", "Tutorial", 52.0, db_url=self.db_url)
        iv_b_id = int(repo.get_interventions_df(self.adm_b, db_url=self.db_url).iloc[0]["id"])

        # 3. College A Admin CANNOT access or mutate ANY College B data
        self.assertEqual(len(repo.get_academic_records_df(self.adm_a, db_url=self.db_url)), 7)
        self.assertEqual(len(repo.get_academic_records_df(self.adm_b, db_url=self.db_url)), 5)
        self.assertEqual(set(repo.get_college_users_df(self.adm_a, db_url=self.db_url)["username"].tolist()), {"admin_a9", "hod_a9", "fac_a1", "fac_a2"})
        self.assertEqual(set(repo.get_college_users_df(self.adm_b, db_url=self.db_url)["username"].tolist()), {"admin_b9", "hod_b9", "fac_b1"})
        self.assertEqual(len(repo.get_interventions_df(self.adm_a, db_url=self.db_url)), 1)
        self.assertEqual(len(repo.get_college_upload_history_df(self.adm_a, db_url=self.db_url)), 2)
        self.assertEqual(len(repo.get_college_upload_history_df(self.adm_b, db_url=self.db_url)), 1)

        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(self.adm_a, upload_id=up_b1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.delete_upload(self.adm_a, up_b1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_intervention_status(self.adm_a, iv_b_id, "Improved", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_user_status(self.adm_a, self.fac_b1.user_id, "inactive", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.delete_college_user(self.adm_a, self.fac_b1.user_id, db_url=self.db_url)
        ok_pw, _ = repo.update_user_password(self.adm_a, self.fac_b1.user_id, "Hacked999", db_url=self.db_url)
        self.assertFalse(ok_pw)

        # 4. College B Faculty CANNOT access College A data or mutations
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(self.fac_b1, upload_id=up_a1, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.record_bulk_attendance(self.fac_b1, up_a1, "2026-12-03", [(recs_a1.iloc[0]["student_id"], "Present")], ml_engine.classify_student_record, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_student_marks(self.fac_b1, up_a1, recs_a1.iloc[0]["student_id"], 20, 30, 8, 40, 70, ml_engine.classify_student_record, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.add_intervention(self.fac_b1, up_a1, recs_a1.iloc[0]["student_id"], "ML", "Hack", 50.0, db_url=self.db_url)

        # 5. Faculty A1 CANNOT access unassigned class A2 within SAME college
        with self.assertRaises(PermissionError):
            repo.get_academic_records_df(self.fac_a1, upload_id=up_a2, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.delete_upload(self.fac_a1, up_a2, db_url=self.db_url)

        # 6. Faculty CANNOT invoke privileged College Admin or Super Admin operations
        for fn in [
            lambda: repo.create_college(self.fac_a1, "Evil", "EVIL", db_url=self.db_url),
            lambda: repo.update_college_status(self.fac_a1, self.cid_a, "inactive", db_url=self.db_url),
            lambda: repo.get_platform_summary(self.fac_a1, db_url=self.db_url),
            lambda: repo.create_department(self.fac_a1, "Rogue Dept", db_url=self.db_url),
            lambda: repo.assign_faculty(self.fac_a1, self.fac_a1.user_id, self.cls_a2, self.sub_a2, db_url=self.db_url),
            lambda: repo.revoke_faculty_assignment(self.fac_a1, self.asg_a2, db_url=self.db_url),
            lambda: repo.update_college_thresholds(self.fac_a1, 10, 10, 90, 90, db_url=self.db_url),
            lambda: repo.clear_predictions(self.fac_a1, db_url=self.db_url),
        ]:
            with self.assertRaises(PermissionError):
                fn()

        # 7. Per-college threshold isolation check
        repo.update_college_thresholds(self.adm_a, 65.0, 55.0, 82.0, 80.0, db_url=self.db_url)
        th_a = repo.get_college_thresholds(college_id=self.cid_a, db_url=self.db_url)
        th_b = repo.get_college_thresholds(college_id=self.cid_b, db_url=self.db_url)
        self.assertEqual(th_a["good_att"], 82.0)
        self.assertEqual(th_b["good_att"], 75.0)

        # 8. Super Admin manages colleges & sees accurate aggregates with zero PII columns
        agg = repo.get_platform_college_aggregates_df(self.sa, db_url=self.db_url)
        self.assertNotIn("student_code", agg.columns)
        self.assertNotIn("student_id", agg.columns)
        self.assertEqual(int(agg[agg["college_id"] == self.cid_a].iloc[0]["student_count"]), 7)
        self.assertEqual(int(agg[agg["college_id"] == self.cid_b].iloc[0]["student_count"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
