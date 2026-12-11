# Technical Documentation — SISTec-R AI Student Performance Prediction & Academic Analytics System

## 1. System Architecture & Institutional Scope
- **Institution:** Single-college deployment (`SISTec-R`) implemented with **Python**, **Streamlit**, **SQLAlchemy**, **SQLite** (default local storage, PostgreSQL-ready SQLAlchemy URL configuration), **Pandas**, **NumPy**, **Scikit-learn**, **XGBoost**, **LightGBM**, **CatBoost**, **SHAP**, and **Plotly**.
- **Design Pattern:** Separation of UI presentation (`ui/*.py`, `app.py`), domain & authorization services (`backend/*.py`), SQLAlchemy ORM (`backend/models.py`), schema migrations (`backend/migrations.py`), and immutable versioned ML bundles (`models/candidates/*.joblib`).

## 2. Role Hierarchy & Backend Authorization
Authorization is enforced server-side on every backend operation via `backend.security.verify_auth_context`, `require_roles`, `enforce_college_scope`, `enforce_department_scope`, and `enforce_faculty_assignment`:
1. **Principal / College Administration (`college_admin`):** Institutional governance, department & HOD account lifecycle, academic session & examination policy configuration, college-wide analytics, pre-declared evaluation cutoff policy lock (`set_prediction_eval_policy`), and **read-only** ML/XAI governance oversight. Cannot execute Faculty model training or student predictions.
2. **HOD (`hod`):** Department-scoped faculty, student, class, subject, and faculty-assignment administration, department analytics, and **read-only** ML/evaluation/registry/XAI monitoring. Isolated strictly to `actor.department_id`.
3. **Faculty (`faculty`):** Class & subject data uploads, historical dataset uploads/provenance confirmation, 10-algorithm ML training & evaluation, manual scope-isolated model activation/rollback, single & batch pre-exam performance predictions, Global & Local SHAP explainability, What-If simulations, mentoring interventions, and post-exam `ActualResult` outcome recording. Strictly isolated to active `FacultyAssignment` rows; revoking an assignment immediately blocks model/explanation access (including cached explanations).

## 3. End-to-End Machine Learning Lifecycle (Phases G1–G8)
1. **Historical Dataset Isolation & Validation (`backend/ml_validation.py`):** Uploaded historical cohorts reside in `historical_datasets` / `historical_training_records` separate from live student records. Content-based synthetic detection (`detect_synthetic_dataset`) blocks synthetic/demo datasets from production model activation, while production readiness requires explicit `provenance_confirmed=True` by authorized Faculty.
2. **Preprocessing & Leakage Prevention (`backend/ml_preprocessing.py`):** Eight pre-examination features (`attendance`, `internal_1`, `internal_2`, `assignment_marks`, `quiz_marks` optional, `practical_marks`, `previous_performance`, `previous_backlogs`). Student IDs, post-exam `Final_Marks`, `Performance_Label`, and previous model outputs are strictly excluded from model inputs. Preprocessing transformers fit strictly inside training folds.
3. **Splitting (`backend/ml_splitter.py`):** Prefers chronological splitting across academic sessions where feasible, then student-grouped (`StratifiedGroupKFold`) splitting to guarantee zero student overlap across Train / Validation / Independent Test splits.
4. **10 Classification Algorithms (`backend/ml_trainer.py`):**
   - Traditional: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Support Vector Machine (SVM-RBF), K-Nearest Neighbors (KNN), Gaussian Naive Bayes.
   - Gradient Boosted Trees: XGBoost, LightGBM, CatBoost.
   - Target labels: multiclass `Good`, `Average`, `At Risk` (with auxiliary Random Forest Regressor kept strictly separate and trained only when genuine numerical `final_marks` exist).
5. **Evaluation & Calibration (`backend/ml_evaluation.py`):** Model selection uses validation/CV metrics only (`Balanced Accuracy`, `Macro-F1`, `At-Risk Recall`). Independent test evaluation computes genuine per-class precision/recall/F1, confusion matrices, OvR ROC-AUC, Precision-Recall AP, learning curves (Train/Val only), Wilson/Bootstrap confidence intervals, and grouped probability calibration. When calibration sample thresholds are unmet, calibrated confidence displays explicitly as `N/A` rather than fabricated `0%`.
6. **Versioned Registry & Atomic Activation (`backend/ml_registry.py`):**
   - Requires all 3 target classes (`Good`, `Average`, `At Risk`) to have independent test `support >= 2` alongside 15+ eligibility, provenance, non-synthetic, acceptance, and SHA-256 artifact checksum checks.
   - Surfaces **Technical Eligibility** alongside **Institutional Evidence Sufficiency** (`Sufficient Institutional Evidence` for `>= 120` cohort rows & `>= 30` independent test samples vs `Limited Institutional Evidence (Pilot / Small Cohort)`).
   - Never auto-activates post-training or post-restore; supports atomic single-active-per-exact-scope activation (`college:dept:subject:deploy_session`), historical session preservation, and audited same-scope rollback.
7. **Centralized Production Inference (`backend/ml_prediction_service.py`):**
   - Resolves only active scope-verified models via `ml_registry.resolve_active_model_for_scope` (no global fallback, no silent rule substitution presented as ML).
   - Stores immutable input snapshots (`input_snapshot_json`), batch idempotency hashes, examination cutoff checks against `target_exam_date`, deduplicated early-warning alerts, and locked `ActualResult` evaluation selection (`latest_pre_exam` or `earliest_pre_exam`, locked once outcomes exist).
8. **Explainable AI & What-If Support (`backend/ml_explainer.py`):**
   - Computes verified Global and Local SHAP attributions (`TreeExplainer` for trees, `LinearExplainer` for Logistic Regression, bounded `PermutationExplainer` for SVM/KNN/Naive Bayes/context pipelines) with additivity verification, original-feature OHE aggregation, PII-free background slices, and `prediction_explanations` DB persistence bound to exact historical `(model_id, artifact_sha256, explained_class)`.
   - Provides bounded What-If simulation, feasible path search, and Faculty-reviewed Mentoring Intervention conversion.

## 4. Responsible Use & Known Boundaries
- Predictions and SHAP explanations reflect historical statistical patterns—**not causal certainty**—and must support **early academic advising only**, never automated grading, exclusion, or punitive action.
- Current Principal Portal non-ML institutional intelligence dashboards remain separate from the G1–G8 ML lifecycle scope.
- PostgreSQL ORM & migration syntax compatibility is built into SQLAlchemy/migrations, while runtime verification in this Windows environment was performed empirically against SQLite.
