# Data Dictionary & Upload Templates — SISTec-R EduPredict

## 1. Supported Downloadable Templates

| Template Name | Location in UI / Backend | Format | Purpose |
|---|---|---|---|
| Historical Training Dataset Template | Faculty `Model Training -> 1. Training Dataset` / `backend.ml_validation.get_historical_training_template_bytes` | CSV / XLSX | Historical labelled student-subject academic records for supervised ML training |
| Synthetic Demonstration Dataset | Faculty `Model Training -> 1. Training Dataset` / `backend.ml_validation.generate_synthetic_demo_historical_df` | CSV / XLSX | Safely watermarked synthetic pipeline test data (strictly blocked from production activation) |
| Current Pre-Exam Prediction Template | Faculty `Data Management` & `Performance Prediction -> 3. Batch Prediction` / `backend.upload_validator.get_sample_template_bytes` | CSV / XLSX | Pre-examination batch prediction & academic record import (excludes final marks) |
| Attendance Import Template | Faculty `Data Management` / `backend.upload_validator.get_attendance_template_bytes` | CSV / XLSX | Bulk attendance updates by class & subject |
| Actual Examination Outcome Template | Faculty `Performance Prediction -> 7. Actual vs Predicted` / `backend.upload_validator.get_actual_outcome_template_bytes` | CSV / XLSX | Post-exam final marks & verified outcome labels for `Actual vs Predicted` evaluation |
| Student Enrollment Template | Faculty `Data Management` / `backend.upload_validator.get_student_enrollment_template_bytes` | CSV / XLSX | Student enrollment roster metadata |

## 2. Canonical Feature & Schema Dictionary

| Field | Category | Type / Range | Role in ML | Leakage & Privacy Rule |
|---|---|---|---|---|
| `Student_ID` | Identifier | Alphanumeric string (`^[A-Za-z0-9][A-Za-z0-9_\-/.]{1,63}$`) | Grouping & linkage only (`S-<32HEX>` HMAC-SHA-256 pseudonym) | **Excluded** from predictive features; original ID never exposed in ML outputs/XAI |
| `Attendance` | Pre-Exam Input | Float `0.0 – 100.0` (%) | Required core feature | Pre-exam availability only |
| `Internal_1` | Pre-Exam Input | Float `0.0 – internal_1_max` (default `28.0`) | Required core feature | Pre-exam availability only |
| `Internal_2` | Pre-Exam Input | Float `0.0 – internal_2_max` (default `42.0`) | Required core feature | Pre-exam availability only |
| `Assignment` | Pre-Exam Input | Float `0.0 – assignment_max` (default `10.0`) | Required core feature | Pre-exam availability only |
| `Quiz_Marks` | Pre-Exam Input | Float `0.0 – quiz_max` (default `10.0`) | Optional pre-exam feature | Kept separate from Assignment; zero-imputed/median-imputed per pipeline when optional |
| `Practical` | Pre-Exam Input | Float `0.0 – practical_max` (default `50.0`) | Required core feature (pre-final practical/termwork) | Pre-exam availability only |
| `Previous_Performance` | Pre-Exam Context | Float `0.0 – 100.0` (%) | Optional core feature | Strictly prior semester results before target exam; locked in What-If |
| `Previous_Backlogs` | Pre-Exam Context | Integer `0 – 20` | Optional core feature | Prior accumulated backlogs; locked in What-If |
| `Academic_Year` / `Academic_Session` / `Department` / `Semester` / `Subject` | Institutional Context | Categorical strings | Scoping, authorization & chronological splitting | Included as OHE/native categorical predictive inputs only if explicitly trained |
| `Performance_Label` | Historical Target | `Good` \| `Average` \| `At Risk` | Supervised multiclass target (`Training` / `ActualResult` only) | **Blocked** if present in pre-exam prediction inputs |
| `Final_Marks` | Post-Exam Outcome | Float `0.0 – final_max` (default `100.0`) | Auxiliary regression target / `ActualResult` audit only | **Strictly blocked** from pre-exam classification inputs |
