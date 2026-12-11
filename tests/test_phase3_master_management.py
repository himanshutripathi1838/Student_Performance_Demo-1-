import os
import py_compile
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
from backend.migrations import run_migrations


class TestPhase3MasterManagement(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p3m_")
        self.db_path = os.path.join(self.tmp_dir, "phase3_master.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        principal, _ = repo.register_principal_account(
            "principal_p3", "PassPrincipal3!", "Dr. Principal", db_url=self.db_url
        )
        self.p_ctx = repo.auth_context_from_user_dict(principal)

        self.d_ai = repo.create_department(self.p_ctx, "CSE-AIML", department_code="AIML", db_url=self.db_url)
        self.d_ec = repo.create_department(self.p_ctx, "Electronics", department_code="EC", db_url=self.db_url)
        self.c_ai = repo.create_course(self.p_ctx, self.d_ai, "BTech AIML", db_url=self.db_url)
        self.c_ec = repo.create_course(self.p_ctx, self.d_ec, "BTech EC", db_url=self.db_url)
        self.sess = repo.create_academic_session(self.p_ctx, "2026-27", "2026-07-01", "2027-06-30", db_url=self.db_url)

        hod_ai, _ = repo.create_college_user(
            self.p_ctx, "hod_ai3", "HodPass3!", "hod", "Dr. HOD AIML", department_id=self.d_ai, db_url=self.db_url
        )
        self.h_ctx = repo.auth_context_from_user_dict(hod_ai)

        hod_ec, _ = repo.create_college_user(
            self.p_ctx, "hod_ec3", "HodPass3!", "hod", "Dr. HOD EC", department_id=self.d_ec, db_url=self.db_url
        )
        self.h_ec_ctx = repo.auth_context_from_user_dict(hod_ec)

        self.cls_ai_a = repo.create_class_group(self.h_ctx, self.c_ai, "5th", "A", self.sess, "AIML-5A", db_url=self.db_url)
        self.cls_ai_b = repo.create_class_group(self.h_ctx, self.c_ai, "5th", "B", self.sess, "AIML-5B", db_url=self.db_url)
        self.cls_ec_a = repo.create_class_group(self.h_ec_ctx, self.c_ec, "5th", "A", self.sess, "EC-5A", db_url=self.db_url)
        self.sub_ai = repo.create_subject(self.h_ctx, self.c_ai, "5th", "Machine Learning", "AL-501", db_url=self.db_url)

        fac_ai, _ = repo.create_college_user(
            self.h_ctx, "fac_ai3", "FacPass3!", "faculty", "Prof. Faculty", department_id=self.d_ai, db_url=self.db_url
        )
        self.f_ctx = repo.auth_context_from_user_dict(fac_ai)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_academic_entities_edit_and_status_lifecycle(self):
        py_compile.compile(os.path.join(ROOT_DIR, "ui", "college_admin_views.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "ui", "hod_views.py"), doraise=True)
        py_compile.compile(os.path.join(ROOT_DIR, "backend", "repositories.py"), doraise=True)

        # Principal CANNOT deactivate EC while active HOD/courses/classes depend on it
        ok_d_blk, msg_d_blk = repo.update_department(self.p_ctx, self.d_ec, "ECE", department_code="ECE", status="inactive", db_url=self.db_url)
        self.assertFalse(ok_d_blk)
        self.assertIn("active dependencies", msg_d_blk.lower())

        # Updating active department name/code succeeds, and deactivating a dependency-free department succeeds
        ok_d, _ = repo.update_department(self.p_ctx, self.d_ec, "ECE", department_code="ECE", status="active", db_url=self.db_url)
        self.assertTrue(ok_d)
        d_empty = repo.create_department(self.p_ctx, "Civil Temp", department_code="CE-TMP", db_url=self.db_url)
        ok_emp, _ = repo.update_department(self.p_ctx, d_empty, "Civil Temp", department_code="CE-TMP", status="inactive", db_url=self.db_url)
        self.assertTrue(ok_emp)
        depts = repo.list_departments_df(self.p_ctx, db_url=self.db_url)
        ec_row = depts[depts["department_id"] == self.d_ec].iloc[0]
        self.assertEqual(ec_row["department_name"], "ECE")
        self.assertEqual(ec_row["status"], "active")
        tmp_row = depts[depts["department_id"] == d_empty].iloc[0]
        self.assertEqual(tmp_row["status"], "inactive")

        ok_c, _ = repo.update_course(self.p_ctx, self.c_ai, "B.Tech CSE-AIML", status="active", db_url=self.db_url)
        self.assertTrue(ok_c)
        ok_s, _ = repo.update_academic_session(self.p_ctx, self.sess, "2026-2027", "2026-07-01", "2027-05-30", status="active", db_url=self.db_url)
        self.assertTrue(ok_s)

        # HOD updates own department class & subject cleanly
        ok_cl, _ = repo.update_class_group(self.h_ctx, self.cls_ai_a, "AIML 5th Sec-A", section="A", status="active", db_url=self.db_url)
        self.assertTrue(ok_cl)
        ok_sb, _ = repo.update_subject(self.h_ctx, self.sub_ai, "Deep Learning", subject_code="AL-505", status="active", db_url=self.db_url)
        self.assertTrue(ok_sb)

        # HOD CANNOT create/modify Class or Subject in another department (ECE)
        with self.assertRaises(PermissionError):
            repo.create_class_group(self.h_ctx, self.c_ec, "3rd", "A", self.sess, "EC-3A", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_class_group(self.h_ctx, self.cls_ec_a, "Hacked EC", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.create_subject(self.h_ctx, self.c_ec, "5th", "VLSI", "EC-505", db_url=self.db_url)

    def test_student_master_crud_bulk_import_transfer_and_isolation(self):
        # Principal is blocked from direct Student CRUD (HOD responsibility)
        with self.assertRaises(PermissionError):
            repo.create_or_update_student(self.p_ctx, self.cls_ai_a, "0191AL231001", "Blocked", db_url=self.db_url)

        # 1. HOD enrolls individual student (code anonymized to S-XXXX) & updates name
        s1 = repo.create_or_update_student(self.h_ctx, self.cls_ai_a, "0191AL231001", "Rohan Verma", db_url=self.db_url)
        self.assertTrue(s1["student_code"].startswith("S-"))
        s1_upd = repo.create_or_update_student(
            self.h_ctx, self.cls_ai_a, s1["student_code"], "Rohan K. Verma", student_id=s1["student_id"], db_url=self.db_url
        )
        self.assertEqual(s1_upd["student_name"], "Rohan K. Verma")

        # 2. HOD bulk imports students into AIML-5A cleanly
        roster_df = pd.DataFrame([
            {"Student_ID": "0191AL231002", "Student_Name": "Neha Sharma"},
            {"Student_ID": "0191AL231003", "Student_Name": "Aman Jain"},
            {"Student_ID": "", "Student_Name": "Blank Row"},
        ])
        imp = repo.bulk_import_student_roster(self.h_ctx, self.cls_ai_a, roster_df, db_url=self.db_url)
        self.assertEqual(imp["inserted"], 2)
        self.assertEqual(len(imp["errors"]), 1)

        # 3. EC HOD adds a student to EC-5A; HOD AIML cannot view, edit, transfer, or deactivate EC students
        s_ec = repo.create_or_update_student(self.h_ec_ctx, self.cls_ec_a, "0191EC231001", "EC Student", db_url=self.db_url)

        hod_students = repo.list_students_directory_df(self.h_ctx, db_url=self.db_url)
        self.assertEqual(len(hod_students), 3)
        self.assertTrue((hod_students["department_id"] == self.d_ai).all())

        with self.assertRaises(PermissionError):
            repo.create_or_update_student(self.h_ctx, self.cls_ec_a, "0191EC231009", "Hack", db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.transfer_student_class(self.h_ctx, s1["student_id"], self.cls_ec_a, db_url=self.db_url)
        with self.assertRaises(PermissionError):
            repo.update_student_status(self.h_ctx, s_ec["student_id"], "inactive", db_url=self.db_url)

        # 4. HOD transfers student within own department (AIML-5A -> AIML-5B) & toggles status
        tr = repo.transfer_student_class(self.h_ctx, s1["student_id"], self.cls_ai_b, db_url=self.db_url)
        self.assertEqual(tr["class_id"], self.cls_ai_b)

        ok_st, _ = repo.update_student_status(self.h_ctx, s1["student_id"], "inactive", db_url=self.db_url)
        self.assertTrue(ok_st)
        dir_b = repo.list_students_directory_df(self.h_ctx, class_id=self.cls_ai_b, status_filter="inactive", db_url=self.db_url)
        self.assertEqual(len(dir_b), 1)
        self.assertEqual(dir_b.iloc[0]["student_code"], s1["student_code"])

        # 5. Faculty cannot mutate student master & sees only assigned classes (0 before assignment, 2 after assignment)
        self.assertTrue(repo.list_students_directory_df(self.f_ctx, db_url=self.db_url).empty)
        repo.assign_faculty(self.h_ctx, self.f_ctx.user_id, self.cls_ai_a, self.sub_ai, db_url=self.db_url)
        fac_students = repo.list_students_directory_df(self.f_ctx, db_url=self.db_url)
        self.assertEqual(len(fac_students), 2)
        with self.assertRaises(PermissionError):
            repo.create_or_update_student(self.f_ctx, self.cls_ai_a, "999", "Hack", db_url=self.db_url)


if __name__ == "__main__":
    unittest.main(verbosity=2)
