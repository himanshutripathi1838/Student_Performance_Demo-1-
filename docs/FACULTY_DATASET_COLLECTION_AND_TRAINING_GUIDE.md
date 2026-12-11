# Practical Institutional Dataset Collection & Faculty Model Training Guide — SISTec-R

This guide helps SISTec-R Faculty collect, format, validate, and train genuine machine learning models using the existing CSV/XLSX templates without introducing data leakage, fabricated marks, or synthetic test records.

---

## 1. Choosing the Right Downloadable Template

| Workflow Stage | Download Location in Portal | Template Filename | Labelled Outcome Required? |
|---|---|---|---|
| **Historical Model Training** | `Model Training -> 1. Training Dataset -> Historical Labelled Template` | `historical_training_template.csv` / `.xlsx` | **Yes** (`Performance_Label` required; `Final_Marks` optional unless training auxiliary regressor) |
| **Current Pre-Exam Prediction** | `Data Management` or `Performance Prediction -> 3. Batch Prediction` | `class_upload_template.csv` / `.xlsx` / `current_prediction_template.csv` | **No** (strictly excludes `Final_Marks` & `Performance_Label`) |
| **Post-Exam Actual Outcomes** | `Performance Prediction -> 7. Actual vs Predicted -> Outcome Template` | `actual_outcomes_template.csv` / `.xlsx` | **Yes** (`Final_Marks` + `Target_Exam_Date` `<=` today) |

> **Important:** Never upload the *Synthetic Demonstration Dataset* (`120 rows`) as institutional records or attempt to deploy it for live student predictions; synthetic models are strictly blocked by content-based detection and provenance gates.

---

## 2. Historical Training Dataset Schema (`historical_training_template.csv` / `.xlsx`)

### A. Required Columns
1. **`Student_ID`**: Valid enrollment/roll number matching `^[A-Za-z0-9][A-Za-z0-9_\-/.]{1,63}$` (e.g., `0191CS240001`). Converted automatically via 128-bit HMAC-SHA-256 into `S-<32HEX>` pseudonymous keys for grouping across sessions and strictly **excluded** from predictive model features. Avoid legacy 16-bit codes (`S-XXXX`).
2. **`Attendance`**: Pre-exam attendance percentage (`0.0 – 100.0`, `%` symbol optional).
3. **`Internal_1`**: Mid-sem / Internal Test 1 marks (`0.0 – internal_1_max`, default `28.0`). Kept strictly separate from Internal 2.
4. **`Internal_2`**: Mid-sem / Internal Test 2 marks (`0.0 – internal_2_max`, default `42.0`).
5. **`Assignment`**: Continuous assignment marks (`0.0 – assignment_max`, default `10.0`).
6. **`Practical`**: Pre-final laboratory / practical / termwork marks (`0.0 – practical_max`, default `50.0`).
7. **`Performance_Label`**: Verified historical target class — strictly one of **`Good`**, **`Average`**, or **`At Risk`**.

### B. Optional Pre-Exam Features & Context Columns
- **`Quiz_Marks`** (`0.0 – quiz_max`, default `10.0`): Optional; preserved separately and never silently merged with `Assignment`.
- **`Previous_Performance`** (`0.0 – 100.0`): Aggregate percentage from genuinely prior completed semesters before the target exam.
- **`Previous_Backlogs`** (`0 – 20` integer): Count of active prior backlogs known before the target exam.
- **`Final_Marks`** (`0.0 – final_max`, default `100.0`): Genuine historical end-semester marks. Strictly **excluded** from pre-exam classification inputs; used only to train the separate auxiliary Random Forest Regressor or verify label consistency when provided. Never backfill fake marks (e.g., `82/62/40`) when numerical marks are missing.
- **Institutional Context Columns (`Academic_Year`, `Academic_Session`, `Department`, `Semester`, `Subject`):**
  - `Department` accepts either your full department name (e.g., `Computer Science & Engineering`) or your department code (`CSE`).
  - `Subject` accepts either subject name (`Machine Learning`) or subject code (`CS501`).
  - Cross-department or unassigned-subject rows fail validation (`Scope Mismatch`).

---

## 3. Institutional Mark Scales & Target Category Consistency
- Default institutional maximum scales in `ml_validation.py` are:
  - `Internal_1`: **28**, `Internal_2`: **42**, `Assignment`: **10**, `Quiz_Marks`: **10**, `Practical`: **50**, `Final_Marks`: **100**.
- If a subject or curriculum uses custom maximums (e.g., Internal 1 out of `20` or `30`), expand **`Configure Institutional Mark Scales`** in `Model Training -> 1. Training Dataset` before uploading so percentages normalize accurately across sessions.
- **Target Label Rule (`Performance_Label`):** Use your verified actual outcome categories (`Good`, `Average`, `At Risk`) from official university/college exam results without mixing attendance-only heuristic labels with exam grades. If `Final_Marks` is also included and contradicts `Performance_Label` beyond institutional thresholds, the validator flags conflicting rows for manual resolution.

---

## 4. Sample Size, Historical Sessions & Readiness Tiers

| Readiness Tier | Minimum Cohort Size | Independent Test Requirement | Allowed Usage |
|---|---|---|---|
| **Blocked / Unfit for Training** | `< 15` valid rows or `< 2` per class | Missing class / `< 9` total or `< 2` in any of `Good`/`Average`/`At Risk` | Rejected cleanly; collect more records |
| **Technically Eligible (`Limited Institutional Evidence`)** | `15 – 119` valid rows | `>= 9` total test samples and `>= 2` in every class (`Good`, `Average`, `At Risk`) | **Pilot / Monitored Use Only** (displays pilot warning banner) |
| **Operational (`Sufficient Institutional Evidence`)** | **`>= 120` valid rows** (ideally `>= 40` per class across `2+` prior sessions) | **`>= 30` independent test samples** and `>= 2` in every class | Recommended institutional operational advising |

- **Historical vs Current Session Workflow:**
  1. Upload cohorts from **past completed sessions** (e.g., `2024-25`, `2025-26` — all institutional sessions appear in Tab 1 `Academic Session`).
  2. In `Step 3`, verify and click **`Confirm Institutional Provenance`** with an audit note referencing the official examination source.
  3. In Tab 3 `Model Training`, prefer **Chronological Split** when `2+` historical sessions exist (earlier sessions train, latest completed session evaluates), or **Student-Grouped Split** when multiple semester rows exist for the same student (`0%` student overlap between train and test).
  4. In Tab 6 `Model Registry & Management`, review metrics, activate manually targeting the **current deployment session** (e.g., `2026-27`), leaving historical training metadata immutable.

---

## 5. Data Validation Checklist (Before Saving & Training)
- Zero blank required numeric cells, out-of-scale marks, negative values, or attendance `> 100%`.
- Zero duplicate rows for the same `(Student_ID, Academic_Session, Semester, Subject)`.
- Zero leaked post-exam or output columns (`predicted_category`, `predicted_final_marks`, `overall_score`, `model_version`, `post_exam`, etc.).
- At least **2** samples per class in the untouched independent test split (`Good`, `Average`, `At Risk`) and **verified institutional provenance** before production activation.
