import os
from datetime import datetime, timedelta, timezone
from functools import wraps
import jwt
from flask import Flask, jsonify, request, send_from_directory
from db import anonymize_id, authenticate_user, get_connection, init_db
from ml_service import MLService, determine_category_and_reason

FRONTEND_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
SECRET_KEY = os.environ.get("EDUPREDICT_JWT_SECRET", "edupredict-pro-local-jwt-secret-2026")

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")

init_db()
ml_service = MLService()


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, PUT, DELETE, OPTIONS"
    return response


@app.route("/api/<path:subpath>", methods=["OPTIONS"])
def handle_options(subpath):
    return jsonify({"status": "ok"}), 200


def create_token(user_dict):
    payload = {
        "sub": str(user_dict["id"]),
        "username": user_dict["username"],
        "role": user_dict["role"],
        "full_name": user_dict["full_name"],
        "linked_student_id": user_dict.get("linked_student_id"),
        "exp": datetime.now(timezone.utc) + timedelta(hours=12),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def require_auth(roles=None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            auth_header = request.headers.get("Authorization", "")
            if not auth_header.startswith("Bearer "):
                return jsonify({"error": "Authentication required. Missing Bearer token."}), 401
            token = auth_header.split(" ", 1)[1].strip()
            try:
                claims = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
            except jwt.ExpiredSignatureError:
                return jsonify({"error": "Session expired. Please sign in again."}), 401
            except jwt.InvalidTokenError:
                return jsonify({"error": "Invalid authentication token."}), 401

            if roles and claims.get("role") not in roles:
                return jsonify({"error": "You do not have permission to access this resource."}), 403

            request.user = claims
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def parse_float(data, key, min_val, max_val, label, required=True):
    val = data.get(key)
    if val is None or str(val).strip() == "":
        if not required:
            return None, None
        return None, f"{label} is required."
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None, f"{label} must be a valid number."
    if num < min_val or num > max_val:
        return None, f"{label} must be between {min_val} and {max_val}."
    return num, None


# ---------------------------------------------------------
# Authentication Endpoints
# ---------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "service": "EduPredict Pro API"})


@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    user = authenticate_user(username, password)
    if not user:
        return jsonify({"error": "Invalid username or password."}), 401

    token = create_token(user)
    return jsonify({
        "token": token,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "role": user["role"],
            "full_name": user["full_name"],
            "linked_student_id": user.get("linked_student_id"),
        },
    })


@app.route("/api/auth/me", methods=["GET"])
@require_auth()
def me():
    return jsonify({"user": request.user})


# ---------------------------------------------------------
# Dashboard & Model Benchmarks (Admin & Faculty)
# ---------------------------------------------------------
@app.route("/api/dashboard", methods=["GET"])
@require_auth(roles=["admin", "faculty"])
def get_dashboard():
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM students ORDER BY overall_score DESC")
        students = [dict(r) for r in cur.fetchall()]

        cur.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 8")
        recent_predictions = [dict(r) for r in cur.fetchall()]

        cur.execute("SELECT COUNT(*) as total_remarks, SUM(CASE WHEN is_read = 0 THEN 1 ELSE 0 END) as unread_remarks FROM remarks")
        remark_stats = dict(cur.fetchone())

    total = len(students)
    good_count = sum(1 for s in students if s["category"] == "Good")
    avg_count = sum(1 for s in students if s["category"] == "Average")
    risk_count = sum(1 for s in students if s["category"] == "At Risk")

    avg_attendance = round(sum(s["attendance"] for s in students) / total, 1) if total else 0.0
    avg_overall = round(sum(s["overall_score"] for s in students) / total, 1) if total else 0.0

    score_bands = [
        {"band": "< 50", "count": sum(1 for s in students if s["overall_score"] < 50)},
        {"band": "50 - 64", "count": sum(1 for s in students if 50 <= s["overall_score"] < 65)},
        {"band": "65 - 74", "count": sum(1 for s in students if 65 <= s["overall_score"] < 75)},
        {"band": "75 - 84", "count": sum(1 for s in students if 75 <= s["overall_score"] < 85)},
        {"band": "85+", "count": sum(1 for s in students if s["overall_score"] >= 85)},
    ]

    scatter_points = [
        {
            "student_id": s["student_id"],
            "attendance": s["attendance"],
            "overall_score": s["overall_score"],
            "category": s["category"],
        }
        for s in students
    ]

    top_students = students[:8]
    benchmarks = ml_service.get_model_benchmarks()

    return jsonify({
        "kpis": {
            "total": total,
            "good": good_count,
            "average": avg_count,
            "at_risk": risk_count,
            "avg_attendance": avg_attendance,
            "avg_overall": avg_overall,
            "unread_remarks": remark_stats.get("unread_remarks") or 0,
        },
        "category_distribution": [
            {"category": "Good", "count": good_count},
            {"category": "Average", "count": avg_count},
            {"category": "At Risk", "count": risk_count},
        ],
        "score_bands": score_bands,
        "scatter_points": scatter_points,
        "feature_importances": benchmarks["feature_importances"],
        "model_benchmarks": benchmarks,
        "top_students": top_students,
        "recent_predictions": recent_predictions,
    })


# ---------------------------------------------------------
# Prediction & Explainability Endpoint
# ---------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
@require_auth(roles=["admin", "faculty", "student"])
def predict_performance():
    data = request.get_json(silent=True) or {}
    raw_sid = str(data.get("student_id", "")).strip()
    if not raw_sid:
        return jsonify({"error": "Student ID is required."}), 400

    anon_sid = anonymize_id(raw_sid)

    att, err = parse_float(data, "attendance", 0, 100, "Attendance (%)")
    if err:
        return jsonify({"error": err}), 400
    i1, err = parse_float(data, "internal_1", 0, 28, "Internal Test 1 (out of 28)")
    if err:
        return jsonify({"error": err}), 400
    i2, err = parse_float(data, "internal_2", 0, 42, "Internal Test 2 (out of 42)")
    if err:
        return jsonify({"error": err}), 400
    asn, err = parse_float(data, "assignment", 0, 10, "Assignment Score (out of 10)")
    if err:
        return jsonify({"error": err}), 400
    prac, err = parse_float(data, "practical", 0, 50, "Practical Marks (out of 50)")
    if err:
        return jsonify({"error": err}), 400
    prev_exam, err = parse_float(data, "prev_exam_marks", 0, 100, "Previous Exam Marks (out of 100)")
    if err:
        return jsonify({"error": err}), 400

    result = ml_service.predict(att, i1, i2, asn, prac, prev_exam)

    save_record = bool(data.get("save", True))
    if save_record:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO predictions
                (student_id, attendance, internal_1, internal_2, assignment, practical, prev_exam_marks, overall_score, predicted_final_marks, category, ml_category, confidence, main_reason, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    anon_sid,
                    att,
                    i1,
                    i2,
                    asn,
                    prac,
                    prev_exam,
                    result["overall_score"],
                    result["predicted_final_marks"],
                    result["category"],
                    result["ml_category"],
                    result["confidence"],
                    result["main_reason"],
                    request.user.get("username", "system"),
                    now,
                ),
            )
            conn.commit()

    return jsonify({
        "student_id": anon_sid,
        "inputs": {
            "attendance": att,
            "internal_1": i1,
            "internal_2": i2,
            "assignment": asn,
            "practical": prac,
            "prev_exam_marks": prev_exam,
        },
        **result,
    })


@app.route("/api/predictions", methods=["GET"])
@require_auth()
def list_predictions():
    role = request.user.get("role")
    linked_sid = request.user.get("linked_student_id")
    category_filter = request.args.get("category", "All")

    with get_connection() as conn:
        cur = conn.cursor()
        if role in ("student", "parent") and linked_sid:
            cur.execute("SELECT * FROM predictions WHERE student_id = ? ORDER BY id DESC", (linked_sid,))
        elif category_filter != "All":
            cur.execute("SELECT * FROM predictions WHERE category = ? ORDER BY id DESC", (category_filter,))
        else:
            cur.execute("SELECT * FROM predictions ORDER BY id DESC")
        rows = [dict(r) for r in cur.fetchall()]
    return jsonify({"predictions": rows})


@app.route("/api/predictions", methods=["DELETE"])
@require_auth(roles=["admin"])
def clear_predictions():
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM predictions")
        conn.commit()
    return jsonify({"message": "Prediction history cleared."})


# ---------------------------------------------------------
# Students Directory & Faculty Management Endpoints
# ---------------------------------------------------------
@app.route("/api/students", methods=["GET"])
@require_auth(roles=["admin", "faculty"])
def list_students():
    search = request.args.get("q", "").strip().lower()
    category = request.args.get("category", "All")
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM students ORDER BY student_id ASC")
        rows = [dict(r) for r in cur.fetchall()]

    if category != "All":
        rows = [r for r in rows if r["category"] == category]
    if search:
        rows = [r for r in rows if search in r["student_id"].lower() or search in r["subject"].lower()]

    return jsonify({"students": rows})


@app.route("/api/faculty/attendance", methods=["POST"])
@require_auth(roles=["admin", "faculty"])
def bulk_attendance():
    data = request.get_json(silent=True) or {}
    att_date = str(data.get("date") or datetime.now().strftime("%Y-%m-%d")).strip()
    records = data.get("records", [])
    if not isinstance(records, list) or len(records) == 0:
        return jsonify({"error": "Attendance records list cannot be empty."}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    marked_by = request.user.get("full_name", "Faculty")
    updated_count = 0

    with get_connection() as conn:
        cur = conn.cursor()
        for item in records:
            sid = anonymize_id(item.get("student_id", ""))
            status = item.get("status", "Present")
            if status not in ("Present", "Absent"):
                continue

            cur.execute("SELECT * FROM students WHERE student_id = ?", (sid,))
            student = cur.fetchone()
            if not student:
                continue

            current_att = float(student["attendance"])
            session_val = 100.0 if status == "Present" else 0.0
            new_att = round((current_att * 24.0 + session_val) / 25.0, 1)
            new_att = max(0.0, min(100.0, new_att))

            cat, ovr, _, reason, _ = determine_category_and_reason(
                new_att, student["internal_1"], student["internal_2"], student["assignment"], student["practical"], student["prev_exam_marks"]
            )

            cur.execute(
                """
                UPDATE students
                SET attendance = ?, overall_score = ?, category = ?, main_reason = ?, updated_at = ?
                WHERE student_id = ?
                """,
                (new_att, ovr, cat, reason, now, sid),
            )
            cur.execute(
                """
                INSERT INTO attendance_logs (student_id, attendance_date, status, marked_by, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, att_date, status, marked_by, now),
            )
            updated_count += 1
        conn.commit()

    return jsonify({"message": f"Recorded attendance for {updated_count} student records.", "updated": updated_count})


@app.route("/api/faculty/marks", methods=["POST"])
@require_auth(roles=["admin", "faculty"])
def update_student_marks():
    data = request.get_json(silent=True) or {}
    sid = anonymize_id(data.get("student_id", ""))

    i1, err = parse_float(data, "internal_1", 0, 28, "Internal Test 1 (out of 28)")
    if err:
        return jsonify({"error": err}), 400
    i2, err = parse_float(data, "internal_2", 0, 42, "Internal Test 2 (out of 42)")
    if err:
        return jsonify({"error": err}), 400
    asn, err = parse_float(data, "assignment", 0, 10, "Assignment Score (out of 10)")
    if err:
        return jsonify({"error": err}), 400
    prac, err = parse_float(data, "practical", 0, 50, "Practical Marks (out of 50)")
    if err:
        return jsonify({"error": err}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    updated_by = request.user.get("full_name", "Faculty")

    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM students WHERE student_id = ?", (sid,))
        student = cur.fetchone()
        if not student:
            return jsonify({"error": f"Student record {sid} not found."}), 404

        cat, ovr, _, reason, _ = determine_category_and_reason(
            student["attendance"], i1, i2, asn, prac, student["prev_exam_marks"]
        )
        cur.execute(
            """
            UPDATE students
            SET internal_1 = ?, internal_2 = ?, assignment = ?, practical = ?, overall_score = ?, category = ?, main_reason = ?, updated_at = ?
            WHERE student_id = ?
            """,
            (i1, i2, asn, prac, ovr, cat, reason, now, sid),
        )
        for a_type, score_val, max_val in [
            ("Internal Test 1", i1, 28),
            ("Internal Test 2", i2, 42),
            ("Assignment", asn, 10),
            ("Practical", prac, 50),
        ]:
            cur.execute(
                """
                INSERT INTO marks_logs (student_id, assessment_type, score, max_score, updated_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, a_type, score_val, max_val, updated_by, now),
            )
        conn.commit()

    return jsonify({
        "message": f"Updated marks for {sid}.",
        "student_id": sid,
        "overall_score": ovr,
        "category": cat,
        "main_reason": reason,
    })


# ---------------------------------------------------------
# Remarks System with Read Tracking
# ---------------------------------------------------------
@app.route("/api/remarks", methods=["GET"])
@require_auth()
def list_remarks():
    role = request.user.get("role")
    linked_sid = request.user.get("linked_student_id")
    student_filter = request.args.get("student_id")

    with get_connection() as conn:
        cur = conn.cursor()
        if role in ("student", "parent") and linked_sid:
            cur.execute("SELECT * FROM remarks WHERE student_id = ? ORDER BY id DESC", (linked_sid,))
        elif student_filter:
            cur.execute("SELECT * FROM remarks WHERE student_id = ? ORDER BY id DESC", (anonymize_id(student_filter),))
        else:
            cur.execute("SELECT * FROM remarks ORDER BY id DESC")
        rows = [dict(r) for r in cur.fetchall()]

    return jsonify({"remarks": rows})


@app.route("/api/remarks", methods=["POST"])
@require_auth(roles=["admin", "faculty"])
def add_remark():
    data = request.get_json(silent=True) or {}
    sid = anonymize_id(data.get("student_id", ""))
    remark_text = str(data.get("remark_text", "")).strip()

    if not sid or sid == "S-0000":
        return jsonify({"error": "Valid Student ID is required."}), 400
    if not remark_text:
        return jsonify({"error": "Remark text cannot be empty."}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    faculty_name = request.user.get("full_name", "Faculty")

    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT category FROM students WHERE student_id = ?", (sid,))
        row = cur.fetchone()
        if not row:
            return jsonify({"error": f"Student {sid} not found."}), 404

        cur.execute(
            """
            INSERT INTO remarks (student_id, faculty_name, remark_text, category_snapshot, is_read, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (sid, faculty_name, remark_text, row["category"], now),
        )
        conn.commit()
        new_id = cur.lastrowid

    return jsonify({"message": "Faculty remark sent.", "id": new_id}), 201


@app.route("/api/remarks/<int:remark_id>/read", methods=["PATCH"])
@require_auth()
def mark_remark_read(remark_id):
    role = request.user.get("role")
    linked_sid = request.user.get("linked_student_id")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM remarks WHERE id = ?", (remark_id,))
        remark = cur.fetchone()
        if not remark:
            return jsonify({"error": "Remark not found."}), 404
        if role in ("student", "parent") and remark["student_id"] != linked_sid:
            return jsonify({"error": "Access denied."}), 403

        cur.execute("UPDATE remarks SET is_read = 1, read_at = ? WHERE id = ?", (now, remark_id))
        conn.commit()

    return jsonify({"message": "Marked as read.", "id": remark_id})


# ---------------------------------------------------------
# Student & Parent Personal Portal Endpoint
# ---------------------------------------------------------
@app.route("/api/portal/student", methods=["GET"])
@require_auth()
def student_portal_overview():
    role = request.user.get("role")
    linked_sid = request.user.get("linked_student_id")
    requested_sid = request.args.get("student_id")

    if role in ("student", "parent"):
        target_sid = linked_sid or "S-0A70-AL402"
    else:
        target_sid = anonymize_id(requested_sid) if requested_sid else "S-0A70-AL402"

    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM students WHERE student_id = ?", (target_sid,))
        student = cur.fetchone()
        if not student:
            return jsonify({"error": f"Student {target_sid} not found."}), 404
        student_dict = dict(student)

        cur.execute("SELECT * FROM remarks WHERE student_id = ? ORDER BY id DESC", (target_sid,))
        remarks = [dict(r) for r in cur.fetchall()]

        cur.execute("SELECT * FROM attendance_logs WHERE student_id = ? ORDER BY id DESC LIMIT 10", (target_sid,))
        att_logs = [dict(r) for r in cur.fetchall()]

    ml_info = ml_service.predict(
        student_dict["attendance"],
        student_dict["internal_1"],
        student_dict["internal_2"],
        student_dict["assignment"],
        student_dict["practical"],
        student_dict["prev_exam_marks"],
    )

    return jsonify({
        "student": student_dict,
        "prediction": ml_info,
        "remarks": remarks,
        "attendance_logs": att_logs,
        "unread_remarks": sum(1 for r in remarks if r["is_read"] == 0),
    })


# ---------------------------------------------------------
# Serve React Production Build
# ---------------------------------------------------------
@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_react(path):
    if path.startswith("api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    if os.path.exists(FRONTEND_DIST):
        full_path = os.path.join(FRONTEND_DIST, path)
        if path and os.path.isfile(full_path):
            return send_from_directory(FRONTEND_DIST, path)
        index_path = os.path.join(FRONTEND_DIST, "index.html")
        if os.path.isfile(index_path):
            return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({"message": "EduPredict Pro Flask API is running. Build frontend/dist to serve the React UI."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
