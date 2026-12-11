import io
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
from ui.shared import dataframe_to_excel_bytes


class TestPhase8Analytics(unittest.TestCase):
    def setUp(self):
        backend_db.reset_engine_cache()
        self.tmp_dir = tempfile.mkdtemp(prefix="edupredict_p8_")
        self.db_path = os.path.join(self.tmp_dir, "phase8_test.db")
        self.db_url = f"sqlite:///{self.db_path.replace(os.sep, '/')}"
        run_migrations(self.db_url)

        sa, _ = repo.bootstrap_first_super_admin("sa8", "SuperPass88", "SA 8", db_url=self.db_url)
        self.sa = repo.auth_context_from_user_dict(sa)
        c1 = repo.create_college(self.sa, "College Alpha", "CALP", db_url=self.db_url)
        c2 = repo.create_college(self.sa, "College Beta", "CBET", db_url=self.db_url)
        self.cid1, self.cid2 = c1["college_id"], c2["college_id"]
        self.adm1 = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa, self.cid1, "adm8_1", "Pass881", "Admin 1", db_url=self.db_url)
        )
        self.adm2 = repo.auth_context_from_user_dict(
            repo.create_college_admin(self.sa, self.cid2, "adm8_2", "Pass882", "Admin 2", db_url=self.db_url)
        )

    def tearDown(self):
        backend_db.reset_engine_cache()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_analytics_hierarchy_columns_upload_history_and_excel_export(self):
        for rel in [
            "app.py",
            os.path.join("ui", "shared.py"),
            os.path.join("ui", "super_admin_views.py"),
            os.path.join("ui", "college_admin_views.py"),
            os.path.join("backend", "repositories.py"),
        ]:
            py_compile.compile(os.path.join(ROOT_DIR, rel), doraise=True)

        d1 = repo.create_department(self.adm1, "AI & DS", db_url=self.db_url)
        cr1 = repo.create_course(self.adm1, d1, "B.Tech AI", db_url=self.db_url)
        ss1 = repo.create_academic_session(self.adm1, "2026-27", db_url=self.db_url)
        hod1, _ = repo.create_college_user(self.adm1, "hod8_1", "Hod881", "hod", "HOD One", department_id=d1, db_url=self.db_url)
        ctx_h1 = repo.auth_context_from_user_dict(hod1)

        fac1, _ = repo.create_college_user(ctx_h1, "fac8_1", "Fac881", "faculty", "Dr. One", db_url=self.db_url)
        ctx_f1 = repo.auth_context_from_user_dict(fac1)

        cl1 = repo.create_class_group(ctx_h1, cr1, "6th", "A", ss1, "AI-6A", db_url=self.db_url)
        sb1 = repo.create_subject(ctx_h1, cr1, "6th", "Deep Learning", "AI601", db_url=self.db_url)
        repo.assign_faculty(ctx_h1, fac1["user_id"], cl1, sb1, db_url=self.db_url)

        df_up = pd.DataFrame([
            {
                "student_id": "S-8001", "attendance": 88.0, "internal_1": 24.0, "internal_2": 36.0,
                "assignment": 9.0, "practical": 44.0, "previous_performance": 80.0, "previous_backlogs": 0,
                "exam_marks": 82.0, "overall_score": 82.0, "category": "Good",
                "main_reason": "Strong attendance", "recovery_plan": "Maintain",
            },
            {
                "student_id": "S-8002", "attendance": 52.0, "internal_1": 10.0, "internal_2": 15.0,
                "assignment": 5.0, "practical": 22.0, "previous_performance": 48.0, "previous_backlogs": 1,
                "exam_marks": 44.0, "overall_score": 44.0, "category": "At Risk",
                "main_reason": "Low attendance", "recovery_plan": "Improve attendance",
            },
        ])
        repo.save_uploaded_class_records(
            ctx_f1, "ai6a.csv", "AI-6A", "Deep Learning", "6th", df_up,
            class_id=cl1, subject_id=sb1, db_url=self.db_url,
        )
        # Also log one failed upload attempt in College 1
        repo.record_failed_upload_attempt(ctx_f1, "bad_ai6a.csv", cl1, sb1, 5, "failed=2", db_url=self.db_url)

        recs_1 = repo.get_academic_records_df(self.adm1, db_url=self.db_url)
        self.assertEqual(len(recs_1), 2)
        for col_req in ("department_name", "course_name", "session_name", "class_name", "subject", "semester"):
            self.assertIn(col_req, recs_1.columns)
        self.assertEqual(recs_1.iloc[0]["department_name"], "AI & DS")
        self.assertEqual(recs_1.iloc[0]["course_name"], "B.Tech AI")
        self.assertEqual(recs_1.iloc[0]["session_name"], "2026-27")

        # College 2 sees 0 records and 0 upload history from College 1
        self.assertTrue(repo.get_academic_records_df(self.adm2, db_url=self.db_url).empty)
        self.assertTrue(repo.get_college_upload_history_df(self.adm2, db_url=self.db_url).empty)

        uh_1 = repo.get_college_upload_history_df(self.adm1, db_url=self.db_url)
        self.assertEqual(len(uh_1), 2)
        self.assertEqual(set(uh_1["upload_status"].tolist()), {"processed", "validation_failed"})

        # Excel report generation check
        xlsx_bytes = dataframe_to_excel_bytes(recs_1, "College_Analytics")
        parsed_back = pd.read_excel(io.BytesIO(xlsx_bytes))
        self.assertEqual(len(parsed_back), 2)

        # Super Admin aggregate check across both colleges
        agg = repo.get_platform_college_aggregates_df(self.sa, db_url=self.db_url)
        self.assertEqual(len(agg), 2)
        self.assertEqual(int(agg[agg["college_id"] == self.cid1].iloc[0]["student_count"]), 2)
        self.assertEqual(int(agg[agg["college_id"] == self.cid2].iloc[0]["student_count"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
