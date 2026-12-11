# SISTec-R Student Performance Prediction & Academic Analytics System

An institutional academic analytics, pre-exam early-warning, and mentoring platform built exclusively for **SISTec-R** using **Streamlit**, **SQLAlchemy**, **Plotly**, **Scikit-learn**, **XGBoost**, and **SHAP**.

> **Architecture Note:** Active access is scoped to three SISTec-R roles (**Principal**, **HOD**, and **Faculty**). Super Admin and multi-college public onboarding are disabled in the active UI, while modular `college_id` relational keys remain intact in the schema for optional future expansion.

---

## Active Portals & Capabilities

### 1. Principal — College Administration (`college_admin`)
10-section college-wide sidebar workspace (`ui/principal_views.py`, `ui/college_admin_views.py`, `ui/ml_training_views.py`):
- **College Dashboard:** Institution-wide KPIs, risk distribution, faculty/class prediction summaries, and at-risk overview.
- **Department Management:** Create, edit, code, and manage SISTec-R academic departments.
- **HOD Management:** Provision department-assigned HOD accounts, reassign departments, toggle active/inactive status, and reset passwords.
- **Faculty Management:** Create, update, and manage Faculty accounts, statuses, and class/subject assignments across SISTec-R.
- **Student Management:** Enroll single students, bulk-import CSV/Excel rosters, edit names, transfer classes, toggle status, and export anonymised rosters.
- **Academic Setup:** Focused curriculum workspace for **Courses**, **Academic Sessions**, and **Classes & Subjects**.
- **College Analytics:** Interactive cross-department analytics hub with multi-dimensional filtering and Excel exports.
- **Reports:** Multi-format CSV, Excel, and landscape PDF institutional academic & mentoring reports.
- **Audit Logs:** College-wide audit trail across authentication, master data, ML training, uploads, and mentoring changes.
- **Settings:** College profile, automated SQLite backup snapshots, institutional labelling policy thresholds, historical ML training workspace, and Principal password security.

### 2. HOD — Department Administration (`hod`)
7-section strictly department-scoped sidebar workspace (`ui/hod_views.py`):
- **Department Dashboard & Password Security:** Department KPIs, pass/risk breakdown, and self-service password change.
- **Faculty Management:** Create/manage Faculty accounts and class-subject assignments strictly within the HOD's assigned department.
- **Class & Subjects:** Create and maintain classes/sections and subjects for department courses.
- **Student Management:** Enroll, bulk-import, transfer, and inspect students strictly within the assigned department.
- **Dept Analytics:** Interactive distribution charts and subject/class breakdowns scoped to the department.
- **At-Risk Monitoring:** Track at-risk learners and faculty mentoring progress across department subjects.
- **Department Reports:** Department-filtered CSV, Excel, and landscape PDF reports.

### 3. Faculty — Academic Management (`faculty`)
8-section assignment-scoped sidebar workspace (`ui/faculty_dashboard_views.py` and dedicated modules):
- **Dashboard:** Faculty KPIs, upload status, at-risk queues, and class cards.
- **My Classes:** Roster inspection and individual student academic & trajectory profiles (`ui/my_classes_views.py`).
- **Data Management:** Cascading `Course -> Session -> Semester -> Class -> Subject` uploads with strict row-level validation, template downloads, inline cell editing, and bulk attendance sheets (`ui/upload_views.py`).
- **Performance Prediction:** Batch pre-exam scoring, individual student prediction with calibrated probabilities & aligned SHAP feature attribution, counterfactual recourse plans, and What-If Simulator (`ui/prediction_views.py`).
- **Academic Analytics:** Interactive 8-chart cohort analytics dashboard with 5 cascading filters (`ui/analytics_views.py`).
- **Mentoring & Interventions:** Closed-loop action plans, follow-up tracking (`Open` / `In Progress` / `Completed`), and post-intervention score deltas (`ui/mentoring_views.py`).
- **Reports & History:** Student, class, subject, mentoring, upload, and prediction reports in CSV, Excel, and PDF (`ui/reports_views.py`).
- **My Profile & Settings:** Read-only profile/assignments summary, self-service password update, and notification preferences (`ui/profile_views.py`).

---

## Security & Pre-Exam ML Architecture

- **Strict RBAC & Scoping (`backend/security.py`, `backend/repositories.py`):**
  - Server-side `AuthContext` validation checks active user status, SISTec-R college scope, `department_id` boundaries for HODs, and `faculty_assignments` mappings for Faculty.
  - One-time initial Principal setup closes automatically once a Principal (`college_admin`) account exists (`repo.has_college_admin()`).
  - Passwords use salted `Werkzeug` hashes; student IDs are deterministically anonymised (`S-XXXX`) via SHA-256 hashing.
- **Leakage-Free 7-Algorithm ML Benchmark (`backend/ml_pipeline.py`, `ml_engine.py`):**
  - Trains and compares **Logistic Regression**, **Decision Tree**, **Random Forest**, **Gradient Boosting**, **XGBoost**, **SVM (RBF)**, and **KNN** (plus **Pre-Exam Random Forest Regressor**) exclusively on verified **Historical Labelled Data** (`actual_results`).
  - Uses pre-exam inputs only (`attendance`, `internal_marks`, `assignment_marks`, `practical_marks`, `previous_performance`, `previous_backlogs`), calibrated probabilities via Stratified CV (`CalibratedClassifierCV`), and aligned SHAP attribution (`LinearExplainer` / `TreeExplainer` / `KernelExplainer`) matching the active classifier.
  - Current unlabelled semester sheets never trigger auto-training; predictions fall back cleanly to the institutional policy rule when no trained bundle is active.

---

## Project Structure

- `app.py` — Streamlit entry point, 3-portal SISTec-R login UI, one-time Principal setup, and role sidebar routing.
- `config.py` — Environment configuration (`DATABASE_URL`, `EDUPREDICT_SECRET_KEY`).
- `database.py` — Backward-compatible database facade over `backend/`.
- `ml_engine.py` — Preprocessing, policy classification, counterfactual recovery plans, and single-student SHAP prediction interface.
- `backend/`
  - `db.py` — SQLAlchemy engine/session manager (SQLite with `PRAGMA foreign_keys=ON`; PostgreSQL-ready).
  - `models.py` — Normalized relational ORM schema.
  - `security.py` — `AuthContext` checks, role enforcement, `department_id` & `faculty_assignments` isolation.
  - `migrations.py` — Safe idempotent schema migrations and single-college SISTec-R migration (`migrate_to_single_college_sistecr`).
  - `repositories.py` — CRUD, master hierarchy, uploads, mentoring, reports, and audit logging repositories.
  - `upload_validator.py` — Row-by-row validation and downloadable CSV/Excel templates.
  - `ml_pipeline.py` — Historical ingestion, 7-algorithm benchmarking/calibration, aligned SHAP, and model registry.
  - `recover_principal.py` — Server-side CLI-only emergency Principal password recovery utility.
- `ui/`
  - `shared.py`, `principal_views.py`, `hod_views.py`, `college_admin_views.py`, `faculty_dashboard_views.py`, `my_classes_views.py`, `upload_views.py`, `prediction_views.py`, `analytics_views.py`, `mentoring_views.py`, `reports_views.py`, `profile_views.py`, `ml_training_views.py`
  - `super_admin_views.py` — Preserved dormant (not routed in `app.py`).
- `tests/` — Automated verification suites across all phases (`test_phase2_*.py` through `test_phase9_*.py`, including `test_phase5_e2e_sistecr.py`).

---

## Setup & Running Locally

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Configure PostgreSQL & secrets
copy .env.example .env

# 3. Run the complete automated test suite
python -m unittest discover -s tests -p "test_*.py" -v

# 4. Launch the Streamlit web application on port 5000
python -m streamlit run app.py --server.port 5000
```

Open **http://localhost:5000** in your browser. If no Principal account exists yet in a clean database, **College Administration -> Principal Portal** exposes a one-time initial Principal setup form that closes automatically once completed.

### Principal Account CLI Recovery (Host-Only)
Because public self-registration locks once a Principal exists and Super Admin login is disabled, a locked-out or forgotten Principal password can be recovered locally by a server administrator without touching web routes or other accounts:

```powershell
python -m backend.recover_principal --username Ayra
```

The utility verifies the target user holds `college_admin` role, updates the Werkzeug password hash securely, writes a `PRINCIPAL_CLI_RECOVERY` audit entry, and refuses HOD, Faculty, or Super Admin usernames.

