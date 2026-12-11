import os
import py_compile
import shutil
import sqlite3
import tempfile
import unittest

import pandas as pd

import ml_engine
from backend import db as backend_db
from backend import migrations
from backend import repositories as repo
from backend.security import AuthContext


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestPhase10InstitutionalManagement(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp_dir, "phase10_inst.db")
        self.db_url = f"sqlite:///{self.db_path}"
        migrations.run_migrations(self.db_url)

        prin, p_err = repo.register_principal_account(
            "prin_p10",
            "PrinPass@2026",
            "Dr. Rajesh Sharma",
            email="principal.p10@sistecr.ac.in",
            db_url=self.db_url,
        )
        self.assertIsNone(p_err)
        self.college_id = int(prin["college_id"])
        self.p_ctx = repo.auth_context_from_user_dict(prin)

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_compile_all_phase_c_modules(self):
        for rel in [
            "app.py",
            "database.py",
            "backend/models.py",
            "backend/migrations.py",
            "backend/security.py",
            "backend/repositories.py",
            "ui/principal_views.py",
            "ui/college_admin_views.py",
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

    def test_migration_repeatability_and_duplicate_code_protection(self):
        # 1. Create legacy-like SQLite DB with NULL/mixed department codes and run_migrations twice
        mig_path = os.path.join(self.tmp_dir, "legacy_mig.db")
        mig_url = f"sqlite:///{mig_path}"
        con = sqlite3.connect(mig_path)
        con.executescript(
            """
            CREATE TABLE colleges (
                college_id INTEGER PRIMARY KEY AUTOINCREMENT,
                college_name VARCHAR(200) NOT NULL,
                college_code VARCHAR(50) UNIQUE NOT NULL,
                email VARCHAR(200),
                address TEXT,
                status VARCHAR(32) NOT NULL DEFAULT 'active',
                created_at VARCHAR(32) NOT NULL DEFAULT '2026-01-01 00:00:00'
            );
            CREATE TABLE departments (
                department_id INTEGER PRIMARY KEY AUTOINCREMENT,
                college_id INTEGER NOT NULL,
                department_name VARCHAR(150) NOT NULL,
                department_code VARCHAR(32),
                status VARCHAR(32) NOT NULL DEFAULT 'active'
            );
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                college_id INTEGER,
                department_id INTEGER,
                username VARCHAR(100) UNIQUE NOT NULL,
                name VARCHAR(200) NOT NULL,
                email VARCHAR(200),
                password_hash VARCHAR(255) NOT NULL,
                role VARCHAR(32) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'active',
                notification_prefs TEXT NOT NULL DEFAULT '{}',
                created_at VARCHAR(32) NOT NULL DEFAULT '2026-01-01 00:00:00'
            );
            CREATE TABLE courses (
                course_id INTEGER PRIMARY KEY AUTOINCREMENT,
                college_id INTEGER NOT NULL,
                department_id INTEGER NOT NULL,
                course_name VARCHAR(150) NOT NULL,
                status VARCHAR(32) NOT NULL DEFAULT 'active'
            );
            CREATE TABLE academic_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                college_id INTEGER NOT NULL,
                session_name VARCHAR(100) NOT NULL,
                start_date VARCHAR(32),
                end_date VARCHAR(32),
                status VARCHAR(32) NOT NULL DEFAULT 'active'
            );
            INSERT INTO colleges (college_id, college_name, college_code, status) VALUES (1, 'SISTec-R', 'SISTEC-R', 'active');
            INSERT INTO departments (department_id, college_id, department_name, department_code) VALUES
                (1, 1, 'CSE', NULL),
                (2, 1, 'Mechanical', ' me ');
            INSERT INTO users (user_id, college_id, username, name, password_hash, role, status)
                VALUES (1, 1, 'prin_m', 'Principal', 'pbkdf2:sha256:legacyhash', 'college_admin', 'active');
            INSERT INTO courses (course_id, college_id, department_id, course_name) VALUES (1, 1, 1, 'B.Tech CSE');
            INSERT INTO academic_sessions (session_id, college_id, session_name, status) VALUES (1, 1, '2026-27', 'active');
            """
        )
        con.commit()
        con.close()

        migrations.run_migrations(mig_url)
        migrations.run_migrations(mig_url)  # idempotent repeat

        vcon = sqlite3.connect(mig_path)
        depts = vcon.execute("SELECT department_id, department_code FROM departments ORDER BY department_id").fetchall()
        self.assertEqual(depts, [(1, "CSE"), (2, "ME")])
        u_hash = vcon.execute("SELECT password_hash, must_change_password, session_version FROM users WHERE user_id = 1").fetchone()
        self.assertEqual(u_hash[0], "pbkdf2:sha256:legacyhash")
        self.assertEqual(int(u_hash[1]), 0)
        self.assertEqual(int(u_hash[2]), 1)
        sess_cur = vcon.execute("SELECT is_current, academic_year FROM academic_sessions WHERE session_id = 1").fetchone()
        self.assertEqual(int(sess_cur[0]), 1)
        self.assertEqual(sess_cur[1], "2026-27")
        tables = {r[0] for r in vcon.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        self.assertTrue({"semester_configs", "exam_policies", "academic_calendar_events"}.issubset(tables))
        vcon.close()

        # 2. Duplicate explicit non-empty department_code must fail loudly without overwriting
        dup_path = os.path.join(self.tmp_dir, "dup_conflict.db")
        dcon = sqlite3.connect(dup_path)
        dcon.executescript(
            """
            CREATE TABLE colleges (college_id INTEGER PRIMARY KEY AUTOINCREMENT, college_name VARCHAR(200), college_code VARCHAR(50), email VARCHAR(200), address TEXT, status VARCHAR(32), created_at VARCHAR(32));
            CREATE TABLE departments (department_id INTEGER PRIMARY KEY AUTOINCREMENT, college_id INTEGER, department_name VARCHAR(150), department_code VARCHAR(32), status VARCHAR(32));
            CREATE TABLE users (user_id INTEGER PRIMARY KEY AUTOINCREMENT, college_id INTEGER, department_id INTEGER, username VARCHAR(100), name VARCHAR(200), email VARCHAR(200), password_hash VARCHAR(255), role VARCHAR(32), status VARCHAR(32), notification_prefs TEXT, created_at VARCHAR(32));
            INSERT INTO colleges VALUES (1, 'SISTec-R', 'SISTEC-R', NULL, NULL, 'active', '2026-01-01');
            INSERT INTO departments VALUES (1, 1, 'CS Alpha', 'cse', 'active'), (2, 1, 'CS Beta', 'CSE', 'active');
            """
        )
        dcon.commit()
        dcon.close()
        with self.assertRaises(RuntimeError):
            migrations.run_migrations(f"sqlite:///{dup_path}")

    def test_department_management_codes_hod_replacement_and_dependency_guard(self):
        # Empty / invalid / duplicate codes rejected
        with self.assertRaises(ValueError):
            repo.create_department(self.p_ctx, "Computer Science", department_code="", db_url=self.db_url)
        with self.assertRaises(ValueError):
            repo.create_department(self.p_ctx, "Invalid Code Dept", department_code="!", db_url=self.db_url)

        d_cse = repo.create_department(self.p_ctx, "Computer Science", department_code=" cse ", db_url=self.db_url)
        d_ai = repo.create_department(self.p_ctx, "AI & Machine Learning", department_code="AIML", db_url=self.db_url)
        d_me = repo.create_department(self.p_ctx, "Mechanical", department_code="ME", db_url=self.db_url)

        with self.assertRaises(ValueError):
            repo.create_department(self.p_ctx, "Another CSE", department_code="CSE", db_url=self.db_url)

        ok_dup, msg_dup = repo.update_department(self.p_ctx, d_ai, "AI & Machine Learning", department_code="CSE", db_url=self.db_url)
        self.assertFalse(ok_dup)
        self.assertIn("already assigned", msg_dup.lower())

        # Provision HOD1 on CSE, block second active HOD without replace, then replace cleanly
        hod1, err1 = repo.create_college_user(
            self.p_ctx, "hod_cse1", "HodOne@123", "hod", "Dr. First HOD", department_id=d_cse, employee_id="EMP-001", designation="Professor & HOD", db_url=self.db_url
        )
        self.assertIsNone(err1)
        hod2_fail, err2 = repo.create_college_user(
            self.p_ctx, "hod_cse2", "HodTwo@123", "hod", "Dr. Second HOD", department_id=d_cse, db_url=self.db_url
        )
        self.assertIsNone(hod2_fail)
        self.assertIn("already has active hod", (err2 or "").lower())

        # Create HOD2 on AIML, then transfer/replace into CSE directly via assign_or_replace_department_hod
        hod2, err2b = repo.create_college_user(
            self.p_ctx, "hod_ai1", "HodTwo@123", "hod", "Dr. Second HOD", department_id=d_ai, employee_id="EMP-002", db_url=self.db_url
        )
        self.assertIsNone(err2b)

        ok_blk, _ = repo.assign_or_replace_department_hod(self.p_ctx, d_cse, hod2["user_id"], replace_existing=False, db_url=self.db_url)
        self.assertFalse(ok_blk)
        ok_rep, msg_rep = repo.assign_or_replace_department_hod(self.p_ctx, d_cse, hod2["user_id"], replace_existing=True, db_url=self.db_url)
        self.assertTrue(ok_rep, msg_rep)

        # Prior HOD1 should now be inactive (history preserved) & cannot log in
        _, l1_err = repo.authenticate_user("hod_cse1", "HodOne@123", expected_role="hod", db_url=self.db_url)
        self.assertIn("deactivated", (l1_err or "").lower())

        # Deactivating CSE with active HOD2 is blocked; deactivating empty ME succeeds
        ok_d_blk, msg_d_blk = repo.update_department(self.p_ctx, d_cse, "Computer Science", department_code="CSE", status="inactive", db_url=self.db_url)
        self.assertFalse(ok_d_blk)
        self.assertIn("active dependencies", msg_d_blk.lower())

        ok_me_deact, _ = repo.update_department(self.p_ctx, d_me, "Mechanical", department_code="ME", status="inactive", db_url=self.db_url)
        self.assertTrue(ok_me_deact)

        ov_df = repo.get_department_oversight_df(self.p_ctx, db_url=self.db_url)
        cse_ov = ov_df[ov_df["department_id"] == d_cse].iloc[0]
        self.assertEqual(cse_ov["department_code"], "CSE")
        self.assertEqual(cse_ov["active_hod_username"], "hod_ai1")

    def test_hod_temp_credentials_forced_password_change_session_invalidation_and_history(self):
        d_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        temp_pw = repo.generate_temporary_password(12)
        self.assertGreaterEqual(len(temp_pw), 12)

        hod, err = repo.create_college_user(
            self.p_ctx,
            "hod_sec",
            temp_pw,
            "hod",
            "Dr. Security HOD",
            email="sec.hod@sistecr.ac.in",
            department_id=d_cse,
            employee_id="emp-100",
            designation="Associate Professor & HOD",
            must_change_password=True,
            db_url=self.db_url,
        )
        self.assertIsNone(err)
        self.assertEqual(hod["employee_id"], "EMP-100")
        self.assertTrue(hod["must_change_password"])

        # Duplicate employee_id rejected
        d_it = repo.create_department(self.p_ctx, "IT", department_code="IT", db_url=self.db_url)
        hod_dup, err_dup = repo.create_college_user(
            self.p_ctx, "hod_it", "HodIt@1234", "hod", "Dup Emp HOD", department_id=d_it, employee_id="EMP-100", db_url=self.db_url
        )
        self.assertIsNone(hod_dup)
        self.assertIn("employee id", (err_dup or "").lower())

        # Audit logs never contain plaintext temporary password
        logs = repo.get_audit_logs_df(self.p_ctx, limit=50, db_url=self.db_url)
        self.assertFalse(logs["details"].astype(str).str.contains(temp_pw, regex=False).any())

        # Authenticate HOD -> must_change_password=True -> change_own_password clears flag cleanly
        h_login, l_err = repo.authenticate_user("hod_sec", temp_pw, expected_role="hod", db_url=self.db_url)
        self.assertIsNone(l_err)
        self.assertTrue(h_login["must_change_password"])
        old_ctx = repo.auth_context_from_user_dict(h_login)
        self.assertTrue(repo.is_session_still_valid(old_ctx, db_url=self.db_url)[0])

        ok_chg, msg_chg = repo.change_own_password(old_ctx, temp_pw, "NewHodSecure@99", "NewHodSecure@99", db_url=self.db_url)
        self.assertTrue(ok_chg, msg_chg)

        h_fresh, f_err = repo.authenticate_user("hod_sec", "NewHodSecure@99", expected_role="hod", db_url=self.db_url)
        self.assertIsNone(f_err)
        self.assertFalse(h_fresh["must_change_password"])
        fresh_ctx = repo.auth_context_from_user_dict(h_fresh)

        # Principal resets HOD temporary password -> invalidates active sessions + forces password change + never logs secret
        ok_rst, msg_rst, new_tmp = repo.reset_user_temporary_password(self.p_ctx, hod["user_id"], db_url=self.db_url)
        self.assertTrue(ok_rst, msg_rst)
        self.assertIsNotNone(new_tmp)
        valid_after_rst, v_msg = repo.is_session_still_valid(fresh_ctx, db_url=self.db_url)
        self.assertFalse(valid_after_rst)
        self.assertIn("invalidated", (v_msg or "").lower())

        logs_after = repo.get_audit_logs_df(self.p_ctx, limit=50, db_url=self.db_url)
        self.assertFalse(logs_after["details"].astype(str).str.contains(new_tmp, regex=False).any())

        h_hist = repo.get_hod_activity_history_df(self.p_ctx, hod["user_id"], db_url=self.db_url)
        self.assertGreaterEqual(len(h_hist), 3)

    def test_academic_configuration_sessions_courses_semesters_exams_calendar_and_rbac(self):
        d_cse = repo.create_department(self.p_ctx, "CSE", department_code="CSE", db_url=self.db_url)
        hod, _ = repo.create_college_user(
            self.p_ctx, "hod_ac", "HodAc@123", "hod", "Dr. AC HOD", department_id=d_cse, db_url=self.db_url
        )
        h_ctx = repo.auth_context_from_user_dict(hod)
        fac, _ = repo.create_college_user(
            h_ctx, "fac_ac", "FacAc@123", "faculty", "Prof. AC Fac", department_id=d_cse, db_url=self.db_url
        )
        f_ctx = repo.auth_context_from_user_dict(fac)

        # 1. Courses with duration & total semesters
        c_id = repo.create_course(self.p_ctx, d_cse, "B.Tech CSE", duration_years=4, total_semesters=8, db_url=self.db_url)
        with self.assertRaises(ValueError):
            repo.create_course(self.p_ctx, d_cse, "Bad Dur", duration_years=0, total_semesters=8, db_url=self.db_url)
        c_df = repo.list_courses_df(self.p_ctx, db_url=self.db_url)
        self.assertEqual(int(c_df.iloc[0]["duration_years"]), 4)
        self.assertEqual(int(c_df.iloc[0]["total_semesters"]), 8)

        # 2. Sessions & single Current Active Session switching
        s1 = repo.create_academic_session(
            self.p_ctx, "2025-26", start_date="2025-07-01", end_date="2026-06-30", academic_year="2025-26", is_current=True, db_url=self.db_url
        )
        s2 = repo.create_academic_session(
            self.p_ctx, "2026-27", start_date="2026-07-01", end_date="2027-06-30", academic_year="2026-27", is_current=False, db_url=self.db_url
        )
        with self.assertRaises(ValueError):
            repo.create_academic_session(self.p_ctx, "Bad Dates", start_date="2027-07-01", end_date="2026-06-30", db_url=self.db_url)

        ok_blk_s1, _ = repo.update_academic_session(self.p_ctx, s1, "2025-26", status="inactive", db_url=self.db_url)
        self.assertFalse(ok_blk_s1)

        ok_sw, _ = repo.set_current_academic_session(self.p_ctx, s2, db_url=self.db_url)
        self.assertTrue(ok_sw)
        s_df = repo.list_academic_sessions_df(self.p_ctx, db_url=self.db_url)
        cur_rows = s_df[s_df["is_current"] == True]
        self.assertEqual(len(cur_rows), 1)
        self.assertEqual(int(cur_rows.iloc[0]["session_id"]), s2)

        # 3. Semester Configuration + duplicate & date validation
        sem1 = repo.create_semester_config(
            self.p_ctx, s2, 5, "5th Semester", term_type="Odd", course_id=c_id, start_date="2026-07-15", end_date="2026-12-15", db_url=self.db_url
        )
        self.assertGreater(sem1, 0)
        with self.assertRaises(ValueError):
            repo.create_semester_config(self.p_ctx, s2, 5, "5th Semester", term_type="Odd", course_id=c_id, db_url=self.db_url)
        with self.assertRaises(ValueError):
            repo.create_semester_config(self.p_ctx, s2, 6, "6th Semester", term_type="Even", start_date="2027-05-01", end_date="2027-01-01", db_url=self.db_url)

        # 4. Seed historical upload/prediction in s1, then configure new ExamPolicy in s2 -> verify historical data untouched
        cls1 = repo.create_class_group(h_ctx, c_id, "5th", "A", s1, "CSE-5A", db_url=self.db_url)
        sub1 = repo.create_subject(h_ctx, c_id, "5th", "Operating Systems", "CS-501", db_url=self.db_url)
        repo.assign_faculty(h_ctx, fac["user_id"], cls1, sub1, db_url=self.db_url)
        repo.create_or_update_student(h_ctx, cls1, "0191CS231001", "Aarav Sharma", db_url=self.db_url)
        raw_hist_df = pd.DataFrame([
            {
                "Student_ID": "0191CS231001",
                "Attendance": 82.0,
                "Internal_1": 24.0,
                "Internal_2": 32.0,
                "Assignment": 8.0,
                "Practical": 40.0,
            }
        ])
        hist_df = ml_engine.clean_and_prepare_records(
            raw_hist_df, repo.get_college_thresholds(self.college_id, db_url=self.db_url)
        )
        up_res = repo.save_uploaded_class_records(
            f_ctx, "hist_cse5a.csv", "CSE-5A", "Operating Systems", "5th", hist_df, class_id=cls1, subject_id=sub1, db_url=self.db_url
        )
        before_recs = repo.get_academic_records_df(self.p_ctx, db_url=self.db_url)

        pol1 = repo.create_exam_policy(
            self.p_ctx,
            s2,
            "Mid-Semester I",
            max_marks=20.0,
            passing_marks=8.0,
            weightage_pct=15.0,
            assessment_structure="Descriptive + Objective",
            policy_notes="Best of 2 internal exams policy for 2026-27",
            effective_from="2026-09-01",
            course_id=c_id,
            db_url=self.db_url,
        )
        self.assertGreater(pol1, 0)
        with self.assertRaises(ValueError):
            repo.create_exam_policy(self.p_ctx, s2, "Bad Exam", max_marks=20.0, passing_marks=25.0, db_url=self.db_url)

        after_recs = repo.get_academic_records_df(self.p_ctx, db_url=self.db_url)
        self.assertEqual(len(before_recs), len(after_recs))
        self.assertAlmostEqual(float(before_recs.iloc[0]["overall_score"]), float(after_recs.iloc[0]["overall_score"]))

        # 5. Academic Calendar Events & Schedules
        ev1 = repo.create_calendar_event(
            self.p_ctx, s2, "Mid-Sem I Examination Window", "Exam Schedule", start_date="2026-09-15", end_date="2026-09-22", course_id=c_id, semester_name="5th", db_url=self.db_url
        )
        self.assertGreater(ev1, 0)
        with self.assertRaises(ValueError):
            repo.create_calendar_event(self.p_ctx, s2, "Bad Date Event", "Academic Event", start_date="2026-10-10", end_date="2026-10-01", db_url=self.db_url)
        cal_df = repo.list_calendar_events_df(self.p_ctx, session_id=s2, db_url=self.db_url)
        self.assertEqual(len(cal_df), 1)

        # 6. Negative RBAC: HOD and Faculty cannot write any Institutional Management entities
        for rogue_ctx in (h_ctx, f_ctx):
            with self.assertRaises(PermissionError):
                repo.create_department(rogue_ctx, "Rogue", department_code="RG", db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.set_current_academic_session(rogue_ctx, s1, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.create_semester_config(rogue_ctx, s2, 1, "Sem 1", db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.create_exam_policy(rogue_ctx, s2, "Rogue Exam", 100.0, 35.0, db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.create_calendar_event(rogue_ctx, s2, "Rogue Event", "Academic Event", "2026-08-01", db_url=self.db_url)
            with self.assertRaises(PermissionError):
                repo.assign_or_replace_department_hod(rogue_ctx, d_cse, hod["user_id"], db_url=self.db_url)


if __name__ == "__main__":
    unittest.main()
