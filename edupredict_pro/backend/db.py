import hashlib
import os
import sqlite3
from datetime import datetime
import pandas as pd
from werkzeug.security import generate_password_hash, check_password_hash
from ml_service import DATASET_PATH, determine_category_and_reason

DB_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_PATH = os.path.join(DB_DIR, "edupredict_pro.db")


def get_connection():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def anonymize_id(student_id: str) -> str:
    """Ensure Student ID stays in anonymised format (preserving S-XXXX or hashing raw IDs)."""
    clean = str(student_id or "").strip()
    if not clean:
        return "S-0000"
    if clean.startswith("S-") and len(clean) >= 6:
        return clean
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:4].upper()
    return f"S-{digest}"


def init_db():
    with get_connection() as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT NOT NULL,
                linked_student_id TEXT
            );

            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                student_anon TEXT NOT NULL,
                subject TEXT NOT NULL,
                attendance REAL NOT NULL,
                internal_1 REAL NOT NULL,
                internal_2 REAL NOT NULL,
                assignment REAL NOT NULL,
                practical REAL NOT NULL,
                prev_exam_marks REAL NOT NULL,
                overall_score REAL NOT NULL,
                category TEXT NOT NULL,
                main_reason TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                status TEXT NOT NULL,
                marked_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS marks_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                assessment_type TEXT NOT NULL,
                score REAL NOT NULL,
                max_score REAL NOT NULL,
                updated_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS remarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                faculty_name TEXT NOT NULL,
                remark_text TEXT NOT NULL,
                category_snapshot TEXT NOT NULL,
                is_read INTEGER DEFAULT 0,
                read_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                attendance REAL NOT NULL,
                internal_1 REAL NOT NULL,
                internal_2 REAL NOT NULL,
                assignment REAL NOT NULL,
                practical REAL NOT NULL,
                prev_exam_marks REAL NOT NULL,
                overall_score REAL NOT NULL,
                predicted_final_marks REAL NOT NULL,
                category TEXT NOT NULL,
                ml_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                main_reason TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    seed_initial_data()


def seed_initial_data():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cur = conn.cursor()

        # 1. Seed Demo Users linked to real anonymised IDs from the preprocessed dataset
        cur.execute("SELECT COUNT(*) FROM users")
        if cur.fetchone()[0] == 0:
            demo_users = [
                ("admin", generate_password_hash("admin123"), "admin", "Dr. Academic Admin", None),
                ("faculty", generate_password_hash("faculty123"), "faculty", "Faculty Coordinator", None),
                ("student", generate_password_hash("student123"), "student", "Student S-0A70-AL402", "S-0A70-AL402"),
                ("parent", generate_password_hash("parent123"), "parent", "Guardian of S-0A70-AL402", "S-0A70-AL402"),
                ("student_good", generate_password_hash("student123"), "student", "Student S-AEE9-AL402", "S-AEE9-AL402"),
            ]
            cur.executemany(
                "INSERT INTO users (username, password_hash, role, full_name, linked_student_id) VALUES (?, ?, ?, ?, ?)",
                demo_users,
            )

        # 2. Seed Students directly from preprocessed StudentDataset.csv
        cur.execute("SELECT COUNT(*) FROM students")
        if cur.fetchone()[0] == 0 and os.path.exists(DATASET_PATH):
            df = pd.read_csv(DATASET_PATH)
            rows = []
            for _, r in df.iterrows():
                sid = str(r["Student_ID"]).strip()
                s_anon = str(r["Student_Anon"]).strip()
                subj = str(r["Subject"]).strip()
                att = float(r["Attendance (%)"])
                i1 = float(r["Internal Test 1 (out of 28)"])
                i2 = float(r["Internal Test 2 (out of 42)"])
                asn = float(r["Assignment Score (out of 10)"])
                prac = float(r["Practical Marks (out of 50)"])
                prev = float(r["Previous Exam Marks (out of 100)"])
                cat, ovr, _, reason, _ = determine_category_and_reason(att, i1, i2, asn, prac, prev)
                rows.append((sid, s_anon, subj, att, i1, i2, asn, prac, prev, ovr, cat, reason, now))

            cur.executemany(
                """
                INSERT OR REPLACE INTO students
                (student_id, student_anon, subject, attendance, internal_1, internal_2, assignment, practical, prev_exam_marks, overall_score, category, main_reason, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        # 3. Seed Initial Remarks from real dataset records
        cur.execute("SELECT COUNT(*) FROM remarks")
        if cur.fetchone()[0] == 0:
            cur.executemany(
                """
                INSERT INTO remarks (student_id, faculty_name, remark_text, category_snapshot, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        "S-0A70-AL402",
                        "Faculty Coordinator",
                        "Attendance (53.1%) and subject score (48.9%) are below institutional thresholds. Please meet mentor for remedial classes.",
                        "At Risk",
                        0,
                        now,
                    ),
                    (
                        "S-5C0E-AL403",
                        "Faculty Coordinator",
                        "Attendance is 42.1% with missed MST tests. Immediate attendance recovery and assignment submission required.",
                        "At Risk",
                        0,
                        now,
                    ),
                    (
                        "S-AEE9-AL402",
                        "Faculty Coordinator",
                        "Strong performance across internals (63/70) and practicals (47/50). Keep up the momentum.",
                        "Good",
                        1,
                        now,
                    ),
                ],
            )

        # 4. Seed Initial Recent Predictions from real dataset rows
        cur.execute("SELECT COUNT(*) FROM predictions")
        if cur.fetchone()[0] == 0:
            cur.executemany(
                """
                INSERT INTO predictions
                (student_id, attendance, internal_1, internal_2, assignment, practical, prev_exam_marks, overall_score, predicted_final_marks, category, ml_category, confidence, main_reason, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ("S-0A70-AL402", 53.1, 9.0, 16.0, 7.0, 25.0, 62.0, 48.9, 54.2, "At Risk", "At Risk", 96.5, "Low attendance and low overall score", "faculty", now),
                    ("S-3A57-AL402", 96.9, 0.0, 28.0, 10.0, 39.0, 68.0, 71.2, 72.8, "Average", "Average", 94.0, "Moderate internal test scores", "faculty", now),
                    ("S-AEE9-AL402", 75.0, 21.0, 42.0, 10.0, 47.0, 75.0, 93.8, 91.5, "Good", "Good", 99.0, "High attendance and strong overall marks", "faculty", now),
                ],
            )

        conn.commit()


def authenticate_user(username: str, password: str):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username = ?", (username.strip(),))
        user = cur.fetchone()
        if user and check_password_hash(user["password_hash"], password):
            return dict(user)
    return None
