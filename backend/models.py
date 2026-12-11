from datetime import datetime
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def utcnow_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Base(DeclarativeBase):
    pass


class College(Base):
    __tablename__ = "colleges"

    college_id = Column(Integer, primary_key=True, autoincrement=True)
    college_name = Column(String(200), nullable=False)
    college_code = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(200), nullable=True)
    address = Column(Text, nullable=True)
    status = Column(String(32), nullable=False, default="active", index=True)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=True, index=True)
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="SET NULL"), nullable=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    name = Column(String(200), nullable=False)
    email = Column(String(200), unique=True, nullable=True, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, index=True)  # college_admin (Principal), hod, faculty, dormant super_admin
    status = Column(String(32), nullable=False, default="active", index=True)
    employee_id = Column(String(64), nullable=True)
    designation = Column(String(120), nullable=True)
    must_change_password = Column(Boolean, nullable=False, default=False)
    session_version = Column(Integer, nullable=False, default=1)
    notification_prefs = Column(Text, nullable=False, default="{}")
    created_at = Column(String(32), nullable=False, default=utcnow_str)

    college = relationship("College", foreign_keys=[college_id])
    department = relationship("Department", foreign_keys=[department_id])


class Department(Base):
    __tablename__ = "departments"
    __table_args__ = (
        UniqueConstraint("college_id", "department_name", name="uq_dept_college_name"),
    )

    department_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    department_name = Column(String(150), nullable=False)
    department_code = Column(String(32), nullable=False, default="")
    status = Column(String(32), nullable=False, default="active")


class Course(Base):
    __tablename__ = "courses"
    __table_args__ = (
        UniqueConstraint("college_id", "department_id", "course_name", name="uq_course_college_dept_name"),
    )

    course_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="CASCADE"), nullable=False, index=True)
    course_name = Column(String(150), nullable=False)
    duration_years = Column(Integer, nullable=False, default=4)
    total_semesters = Column(Integer, nullable=False, default=8)
    status = Column(String(32), nullable=False, default="active")


class AcademicSession(Base):
    __tablename__ = "academic_sessions"
    __table_args__ = (
        UniqueConstraint("college_id", "session_name", name="uq_session_college_name"),
    )

    session_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    session_name = Column(String(100), nullable=False)
    academic_year = Column(String(32), nullable=True)
    start_date = Column(String(32), nullable=True)
    end_date = Column(String(32), nullable=True)
    status = Column(String(32), nullable=False, default="active")
    is_current = Column(Boolean, nullable=False, default=False)


class SemesterConfig(Base):
    __tablename__ = "semester_configs"
    __table_args__ = (
        Index("ix_sem_cfg_college_session", "college_id", "session_id"),
    )

    semester_config_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=True, index=True)
    semester_number = Column(Integer, nullable=False, default=1)
    semester_name = Column(String(64), nullable=False)
    term_type = Column(String(32), nullable=False, default="Odd")
    start_date = Column(String(32), nullable=True)
    end_date = Column(String(32), nullable=True)
    status = Column(String(32), nullable=False, default="active")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class ExamPolicy(Base):
    __tablename__ = "exam_policies"
    __table_args__ = (
        Index("ix_exam_policy_college_session", "college_id", "session_id"),
    )

    exam_policy_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=True, index=True)
    exam_type = Column(String(100), nullable=False)
    assessment_structure = Column(Text, nullable=False, default="")
    max_marks = Column(Float, nullable=False, default=100.0)
    passing_marks = Column(Float, nullable=False, default=35.0)
    weightage_pct = Column(Float, nullable=False, default=100.0)
    policy_notes = Column(Text, nullable=False, default="")
    effective_from = Column(String(32), nullable=True)
    status = Column(String(32), nullable=False, default="active")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class AcademicCalendarEvent(Base):
    __tablename__ = "academic_calendar_events"
    __table_args__ = (
        Index("ix_acad_cal_college_session", "college_id", "session_id"),
    )

    event_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=True, index=True)
    semester_name = Column(String(64), nullable=True)
    event_title = Column(String(200), nullable=False)
    event_category = Column(String(64), nullable=False, default="Academic Event")
    start_date = Column(String(32), nullable=False)
    end_date = Column(String(32), nullable=True)
    description = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False, default="scheduled")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class ClassGroup(Base):
    __tablename__ = "classes"
    __table_args__ = (
        UniqueConstraint("college_id", "course_id", "semester", "section", "session_id", name="uq_class_identity"),
    )

    class_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=False, index=True)
    semester = Column(String(50), nullable=False)
    section = Column(String(50), nullable=False, default="A")
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    class_name = Column(String(150), nullable=False)
    status = Column(String(32), nullable=False, default="active")


class Subject(Base):
    __tablename__ = "subjects"
    __table_args__ = (
        UniqueConstraint("college_id", "course_id", "semester", "subject_code", name="uq_subject_college_code"),
    )

    subject_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(Integer, ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=False, index=True)
    semester = Column(String(50), nullable=False)
    subject_name = Column(String(150), nullable=False)
    subject_code = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False, default="active")


class Student(Base):
    __tablename__ = "students"
    __table_args__ = (
        UniqueConstraint("college_id", "class_id", "student_code", name="uq_student_college_class_code"),
        Index("ix_students_college_code", "college_id", "student_code"),
    )

    student_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    class_id = Column(Integer, ForeignKey("classes.class_id", ondelete="CASCADE"), nullable=False, index=True)
    student_code = Column(String(64), nullable=False)
    student_name = Column(String(150), nullable=False)
    status = Column(String(32), nullable=False, default="active")


class FacultyAssignment(Base):
    __tablename__ = "faculty_assignments"
    __table_args__ = (
        UniqueConstraint("college_id", "faculty_id", "class_id", "subject_id", name="uq_fac_assignment"),
        Index("ix_fac_assign_lookup", "college_id", "faculty_id"),
    )

    assignment_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    faculty_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    class_id = Column(Integer, ForeignKey("classes.class_id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="CASCADE"), nullable=False, index=True)


class Upload(Base):
    __tablename__ = "uploads"
    __table_args__ = (
        Index("ix_uploads_college_faculty", "college_id", "faculty_id"),
    )

    upload_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    faculty_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    class_id = Column(Integer, ForeignKey("classes.class_id", ondelete="SET NULL"), nullable=True, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="SET NULL"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True)
    file_name = Column(String(255), nullable=False)
    file_type = Column(String(32), nullable=False)
    upload_status = Column(String(32), nullable=False, default="processed")
    row_count = Column(Integer, nullable=False, default=0)
    good_count = Column(Integer, nullable=False, default=0)
    avg_count = Column(Integer, nullable=False, default=0)
    risk_count = Column(Integer, nullable=False, default=0)
    uploaded_at = Column(String(32), nullable=False, default=utcnow_str)


class AcademicRecord(Base):
    __tablename__ = "academic_records"
    __table_args__ = (
        UniqueConstraint("upload_id", "student_id", "subject_id", name="uq_record_upload_stu_subj"),
        Index("ix_records_college_subject", "college_id", "subject_id"),
    )

    record_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    upload_id = Column(Integer, ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True)
    student_id = Column(Integer, ForeignKey("students.student_id", ondelete="CASCADE"), nullable=False, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="CASCADE"), nullable=False, index=True)
    attendance = Column(Float, nullable=False)
    internal_marks = Column(Float, nullable=False)
    internal_1 = Column(Float, nullable=False, default=0.0)
    internal_2 = Column(Float, nullable=False, default=0.0)
    assignment_marks = Column(Float, nullable=False)
    practical_marks = Column(Float, nullable=False)
    previous_performance = Column(Float, nullable=True)
    previous_backlogs = Column(Integer, nullable=False, default=0)
    exam_marks = Column(Float, nullable=False, default=0.0)
    overall_score = Column(Float, nullable=False, default=0.0)
    category = Column(String(32), nullable=False, default="Average")
    main_reason = Column(Text, nullable=False, default="")
    recovery_plan = Column(Text, nullable=False, default="")
    updated_at = Column(String(32), nullable=False, default=utcnow_str)


class ActualResult(Base):
    __tablename__ = "actual_results"

    result_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    record_id = Column(Integer, ForeignKey("academic_records.record_id", ondelete="CASCADE"), unique=True, nullable=True)
    student_code = Column(String(64), nullable=True, index=True)
    department_id = Column(Integer, nullable=True, index=True)
    class_id = Column(Integer, nullable=True, index=True)
    subject_id = Column(Integer, nullable=True, index=True)
    session_id = Column(Integer, nullable=True, index=True)
    target_exam = Column(String(100), nullable=False, default="End-Semester Examination")
    target_exam_date = Column(String(32), nullable=True)
    final_marks = Column(Float, nullable=False)
    performance_label = Column(String(32), nullable=False)
    recorded_by_user_id = Column(Integer, nullable=True)
    outcome_source = Column(String(64), nullable=False, default="manual_entry")
    outcome_category_basis = Column(String(64), nullable=False, default="actual_exam_marks")
    target_policy_version = Column(String(64), nullable=False, default="")
    recorded_at = Column(String(32), nullable=False, default=utcnow_str)


class MLTrainingDataset(Base):
    __tablename__ = "ml_training_datasets"
    __table_args__ = (
        Index("ix_ml_td_college_dept_sess", "college_id", "department_id", "session_id"),
    )

    dataset_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="SET NULL"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="SET NULL"), nullable=True, index=True)
    uploaded_by_user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    dataset_name = Column(String(200), nullable=False)
    dataset_version = Column(Integer, nullable=False, default=1)
    file_name = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    source_type = Column(String(64), nullable=False, default="historical_upload")
    academic_year = Column(String(64), nullable=True)
    academic_session = Column(String(100), nullable=True)
    department_name = Column(String(150), nullable=True)
    semester = Column(String(50), nullable=True)
    subject_name = Column(String(150), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    valid_row_count = Column(Integer, nullable=False, default=0)
    duplicate_row_count = Column(Integer, nullable=False, default=0)
    missing_summary_json = Column(Text, nullable=False, default="{}")
    class_distribution_json = Column(Text, nullable=False, default="{}")
    scale_config_json = Column(Text, nullable=False, default="{}")
    validation_status = Column(String(32), nullable=False, default="passed")
    validation_warnings_json = Column(Text, nullable=False, default="[]")
    eda_summary_json = Column(Text, nullable=False, default="{}")
    provenance_confirmed = Column(Boolean, nullable=False, default=False)
    provenance_confirmed_by = Column(Integer, nullable=True)
    provenance_confirmed_at = Column(String(32), nullable=True)
    provenance_notes = Column(Text, nullable=False, default="")
    is_active = Column(Boolean, nullable=False, default=True)
    uploaded_at = Column(String(32), nullable=False, default=utcnow_str)


class MLTrainingRecord(Base):
    __tablename__ = "ml_training_records"
    __table_args__ = (
        Index("ix_ml_tr_dataset_label", "dataset_id", "performance_label"),
        Index("ix_ml_tr_college_rowhash", "college_id", "row_hash"),
    )

    training_record_id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("ml_training_datasets.dataset_id", ondelete="CASCADE"), nullable=False, index=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="SET NULL"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="SET NULL"), nullable=True, index=True)
    student_identifier_hash = Column(String(64), nullable=False, index=True)
    academic_year = Column(String(64), nullable=True)
    academic_session = Column(String(100), nullable=True)
    department_name = Column(String(150), nullable=True)
    semester = Column(String(50), nullable=True)
    subject_name = Column(String(150), nullable=True)
    attendance = Column(Float, nullable=True)
    internal_1 = Column(Float, nullable=True)
    internal_2 = Column(Float, nullable=True)
    internal_marks = Column(Float, nullable=True)
    assignment_marks = Column(Float, nullable=True)
    quiz_marks = Column(Float, nullable=True)
    practical_marks = Column(Float, nullable=True)
    previous_performance = Column(Float, nullable=True)
    previous_backlogs = Column(Integer, nullable=True, default=0)
    final_marks = Column(Float, nullable=True)
    performance_label = Column(String(32), nullable=False)
    row_hash = Column(String(64), nullable=False, index=True)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class MLModelRegistry(Base):
    __tablename__ = "ml_models"

    model_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="SET NULL"), nullable=True, index=True)
    training_dataset_id = Column(Integer, ForeignKey("ml_training_datasets.dataset_id", ondelete="SET NULL"), nullable=True, index=True)
    trained_by_user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="SET NULL"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="SET NULL"), nullable=True, index=True)
    scope_type = Column(String(32), nullable=False, default="subject")
    status = Column(String(32), nullable=False, default="candidate")
    model_name = Column(String(120), nullable=False)
    model_version = Column(String(64), nullable=False)
    training_dataset_reference = Column(String(255), nullable=False)
    training_dataset_version = Column(Integer, nullable=True)
    dataset_source_type = Column(String(64), nullable=False, default="historical_upload")
    training_mode = Column(String(32), nullable=False, default="quick")
    target_definition = Column(Text, nullable=False, default="")
    feature_schema = Column(Text, nullable=False, default="[]")
    evaluation_metrics = Column(Text, nullable=False, default="{}")
    evaluation_artifacts_json = Column(Text, nullable=False, default="{}")
    hyperparameters_json = Column(Text, nullable=False, default="{}")
    validation_strategy = Column(String(64), nullable=False, default="stratified_kfold")
    split_details_json = Column(Text, nullable=False, default="{}")
    training_duration_sec = Column(Float, nullable=True)
    selection_score = Column(Float, nullable=True)
    baseline_macro_f1 = Column(Float, nullable=True)
    acceptance_passed = Column(Boolean, nullable=False, default=False)
    acceptance_notes = Column(Text, nullable=False, default="")
    model_file_reference = Column(String(255), nullable=False)
    scope_key = Column(String(160), nullable=False, default="", index=True)
    deployed_session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True, index=True)
    deployment_scope_key = Column(String(160), nullable=False, default="", index=True)
    artifact_sha256 = Column(String(64), nullable=False, default="")
    artifact_size_bytes = Column(Integer, nullable=True)
    dependency_versions_json = Column(Text, nullable=False, default="{}")
    feature_schema_version = Column(String(32), nullable=False, default="g3_8feat_v1")
    target_policy_version = Column(String(64), nullable=False, default="")
    is_archived = Column(Boolean, nullable=False, default=False)
    activated_at = Column(String(32), nullable=True)
    activated_by_user_id = Column(Integer, nullable=True)
    deactivated_at = Column(String(32), nullable=True)
    is_active = Column(Boolean, nullable=False, default=False)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class TrainingHistory(Base):
    __tablename__ = "training_history"

    training_id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("ml_models.model_id", ondelete="CASCADE"), nullable=False, index=True)
    training_dataset_id = Column(Integer, ForeignKey("ml_training_datasets.dataset_id", ondelete="SET NULL"), nullable=True, index=True)
    training_dataset_version = Column(Integer, nullable=True)
    dataset_source_type = Column(String(64), nullable=False, default="historical_upload")
    department_id = Column(Integer, ForeignKey("departments.department_id", ondelete="SET NULL"), nullable=True, index=True)
    session_id = Column(Integer, ForeignKey("academic_sessions.session_id", ondelete="SET NULL"), nullable=True, index=True)
    subject_id = Column(Integer, ForeignKey("subjects.subject_id", ondelete="SET NULL"), nullable=True, index=True)
    training_status = Column(String(32), nullable=False)
    training_mode = Column(String(32), nullable=False, default="quick")
    selected_algorithm = Column(String(120), nullable=False, default="")
    dataset_reference = Column(String(255), nullable=False)
    algorithms_run_json = Column(Text, nullable=False, default="[]")
    validation_strategy = Column(String(64), nullable=False, default="stratified_kfold")
    split_details_json = Column(Text, nullable=False, default="{}")
    completed_count = Column(Integer, nullable=False, default=0)
    failed_count = Column(Integer, nullable=False, default=0)
    skipped_count = Column(Integer, nullable=False, default=0)
    training_duration_sec = Column(Float, nullable=True)
    notes = Column(Text, nullable=False, default="")
    trained_by_user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    trained_at = Column(String(32), nullable=False, default=utcnow_str)


class MLAlgorithmEvaluation(Base):
    __tablename__ = "ml_algorithm_evaluations"
    __table_args__ = (
        Index("ix_ml_eval_model_algo", "model_id", "algorithm_name"),
    )

    eval_id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("ml_models.model_id", ondelete="CASCADE"), nullable=False, index=True)
    training_id = Column(Integer, ForeignKey("training_history.training_id", ondelete="SET NULL"), nullable=True, index=True)
    training_dataset_id = Column(Integer, ForeignKey("ml_training_datasets.dataset_id", ondelete="SET NULL"), nullable=True, index=True)
    algorithm_name = Column(String(100), nullable=False)
    status = Column(String(32), nullable=False, default="Completed")
    error_message = Column(Text, nullable=False, default="")
    split_role = Column(String(32), nullable=False, default="validation")
    accuracy = Column(Float, nullable=False, default=0.0)
    balanced_accuracy = Column(Float, nullable=False, default=0.0)
    macro_precision = Column(Float, nullable=False, default=0.0)
    macro_recall = Column(Float, nullable=False, default=0.0)
    macro_f1 = Column(Float, nullable=False, default=0.0)
    weighted_f1 = Column(Float, nullable=False, default=0.0)
    train_macro_f1 = Column(Float, nullable=True)
    at_risk_precision = Column(Float, nullable=False, default=0.0)
    at_risk_recall = Column(Float, nullable=False, default=0.0)
    at_risk_f1 = Column(Float, nullable=False, default=0.0)
    roc_auc_ovr = Column(Float, nullable=True)
    pr_auc_at_risk = Column(Float, nullable=True)
    brier_score = Column(Float, nullable=True)
    log_loss_val = Column(Float, nullable=True)
    cv_macro_f1 = Column(Float, nullable=True)
    cv_at_risk_f1 = Column(Float, nullable=True)
    cv_std = Column(Float, nullable=True)
    cv_fold_scores_json = Column(Text, nullable=False, default="[]")
    fit_time_sec = Column(Float, nullable=True)
    inference_ms_per_100 = Column(Float, nullable=True)
    confusion_matrix_json = Column(Text, nullable=False, default="[]")
    per_class_metrics_json = Column(Text, nullable=False, default="{}")
    classification_report_text = Column(Text, nullable=False, default="")
    hyperparameters_json = Column(Text, nullable=False, default="{}")
    is_selected = Column(Boolean, nullable=False, default=False)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class ModelActivationHistory(Base):
    __tablename__ = "model_activation_history"
    __table_args__ = (
        Index("ix_model_act_college_time", "college_id", "created_at"),
    )

    activation_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    model_id = Column(Integer, ForeignKey("ml_models.model_id", ondelete="CASCADE"), nullable=False, index=True)
    action = Column(String(32), nullable=False)
    actor_user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    previous_model_id = Column(Integer, nullable=True)
    new_model_id = Column(Integer, nullable=True)
    actor_role = Column(String(32), nullable=False, default="faculty")
    scope_key = Column(String(160), nullable=False, default="")
    operation_result = Column(String(32), nullable=False, default="success")
    failure_reason = Column(Text, nullable=False, default="")
    reason = Column(Text, nullable=False, default="")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class PredictionBatch(Base):
    __tablename__ = "prediction_batches"
    __table_args__ = (
        Index("ix_pred_batches_college_created", "college_id", "created_at"),
    )

    batch_id = Column(String(64), primary_key=True)
    idempotency_key = Column(String(128), nullable=True, unique=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    faculty_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    department_id = Column(Integer, nullable=True, index=True)
    class_id = Column(Integer, nullable=True, index=True)
    subject_id = Column(Integer, nullable=True, index=True)
    session_id = Column(Integer, nullable=True, index=True)
    target_exam = Column(String(100), nullable=False, default="End-Semester Examination")
    source_type = Column(String(32), nullable=False, default="csv")
    file_name = Column(String(255), nullable=False, default="")
    model_id = Column(Integer, ForeignKey("ml_models.model_id", ondelete="SET NULL"), nullable=True)
    model_name = Column(String(120), nullable=False, default="")
    model_version = Column(String(64), nullable=False, default="")
    total_rows = Column(Integer, nullable=False, default=0)
    valid_rows = Column(Integer, nullable=False, default=0)
    invalid_rows = Column(Integer, nullable=False, default=0)
    good_count = Column(Integer, nullable=False, default=0)
    average_count = Column(Integer, nullable=False, default=0)
    at_risk_count = Column(Integer, nullable=False, default=0)
    status = Column(String(32), nullable=False, default="completed")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_college_created", "college_id", "created_at"),
        Index("ix_predictions_scope_stu", "college_id", "subject_id", "session_id", "student_code"),
    )

    prediction_id = Column(Integer, primary_key=True, autoincrement=True)
    batch_id = Column(String(64), nullable=True, index=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    record_id = Column(Integer, ForeignKey("academic_records.record_id", ondelete="SET NULL"), nullable=True, index=True)
    model_id = Column(Integer, ForeignKey("ml_models.model_id", ondelete="SET NULL"), nullable=True)
    department_id = Column(Integer, nullable=True, index=True)
    class_id = Column(Integer, nullable=True, index=True)
    subject_id = Column(Integer, nullable=True, index=True)
    session_id = Column(Integer, nullable=True, index=True)
    target_exam = Column(String(100), nullable=False, default="End-Semester Examination")
    model_version = Column(String(64), nullable=False, default="")
    training_dataset_version = Column(String(64), nullable=False, default="")
    feature_schema_version = Column(String(64), nullable=False, default="")
    target_policy_version = Column(String(64), nullable=False, default="")
    student_code = Column(String(64), nullable=False)
    attendance = Column(Float, nullable=False, default=0.0)
    internal_1 = Column(Float, nullable=False, default=0.0)
    internal_2 = Column(Float, nullable=False, default=0.0)
    assignment = Column(Float, nullable=False, default=0.0)
    quiz = Column(Float, nullable=True)
    quiz_marks = Column(Float, nullable=True)
    practical = Column(Float, nullable=False, default=0.0)
    previous_performance = Column(Float, nullable=True)
    previous_backlogs = Column(Integer, nullable=False, default=0)
    exam_marks = Column(Float, nullable=False, default=0.0)
    overall_score = Column(Float, nullable=False, default=0.0)
    predicted_final_marks = Column(Float, nullable=True, default=0.0)
    expected_final_marks_available = Column(Boolean, nullable=False, default=False)
    predicted_category = Column(String(32), nullable=False)
    ml_category = Column(String(32), nullable=False, default="Average")
    confidence = Column(Float, nullable=False, default=0.0)
    confidence_available = Column(Boolean, nullable=False, default=False)
    feature_completeness_pct = Column(Float, nullable=False, default=100.0)
    explanation_method = Column(String(64), nullable=False, default="Policy")
    prediction_probabilities = Column(Text, nullable=False, default="{}")
    input_snapshot_json = Column(Text, nullable=False, default="{}")
    reliability_warnings_json = Column(Text, nullable=False, default="[]")
    main_reason = Column(Text, nullable=False, default="")
    data_cutoff_at = Column(String(32), nullable=False, default="")
    prediction_mode = Column(String(32), nullable=False, default="single")
    review_status = Column(String(32), nullable=False, default="Pending Review")
    reviewed_by_user_id = Column(Integer, nullable=True)
    reviewed_at = Column(String(32), nullable=True)
    review_notes = Column(Text, nullable=False, default="")
    is_prediction_snapshot = Column(Boolean, nullable=False, default=True)
    created_by = Column(String(100), nullable=False)
    created_by_user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_college_time", "college_id", "timestamp"),
    )

    log_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=True, index=True)
    action = Column(String(120), nullable=False)
    details = Column(Text, nullable=True)
    timestamp = Column(String(32), nullable=False, default=utcnow_str)


class CollegeSetting(Base):
    __tablename__ = "college_settings"
    __table_args__ = (
        UniqueConstraint("college_id", "key", name="uq_setting_college_key"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    key = Column(String(100), nullable=False)
    value = Column(Float, nullable=False)
    updated_at = Column(String(32), nullable=False, default=utcnow_str)


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True)
    student_id = Column(String(64), nullable=False)
    attendance_date = Column(String(32), nullable=False)
    status = Column(String(32), nullable=False)
    marked_by = Column(String(150), nullable=False)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class MarksLog(Base):
    __tablename__ = "marks_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("uploads.upload_id", ondelete="CASCADE"), nullable=False, index=True)
    student_id = Column(String(64), nullable=False)
    assessment_type = Column(String(64), nullable=False)
    score = Column(Float, nullable=False)
    max_score = Column(Float, nullable=False)
    updated_by = Column(String(150), nullable=False)
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class Intervention(Base):
    __tablename__ = "interventions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("uploads.upload_id", ondelete="SET NULL"), nullable=True, index=True)
    class_id = Column(Integer, nullable=True, index=True)
    subject_id = Column(Integer, nullable=True, index=True)
    student_id = Column(String(64), nullable=False)
    subject = Column(String(150), nullable=False)
    faculty_name = Column(String(150), nullable=False)
    faculty_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    reason_for_intervention = Column(Text, nullable=False, default="")
    suggested_support = Column(Text, nullable=False, default="")
    action_plan = Column(Text, nullable=False)
    action_taken = Column(Text, nullable=False, default="")
    follow_up_date = Column(String(32), nullable=False, default="")
    follow_up_outcome = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False, default="Open")
    baseline_overall = Column(Float, nullable=False)
    latest_overall = Column(Float, nullable=False)
    baseline_attendance = Column(Float, nullable=False, default=0.0)
    latest_attendance = Column(Float, nullable=False, default=0.0)
    prediction_id = Column(Integer, nullable=True, index=True)
    scenario_id = Column(Integer, nullable=True, index=True)
    support_goal = Column(String(255), nullable=False, default="")
    review_confirmed = Column(Boolean, nullable=False, default=True)
    created_at = Column(String(32), nullable=False, default=utcnow_str)
    updated_at = Column(String(32), nullable=False, default=utcnow_str)


class PredictionExplanation(Base):
    __tablename__ = "prediction_explanations"
    __table_args__ = (
        Index("ix_pred_expl_pred_cls", "prediction_id", "explained_class"),
    )

    explanation_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    prediction_id = Column(Integer, ForeignKey("predictions.prediction_id", ondelete="CASCADE"), nullable=False, index=True)
    model_id = Column(Integer, nullable=True, index=True)
    model_version = Column(String(64), nullable=False, default="")
    artifact_sha256 = Column(String(128), nullable=False, default="")
    feature_schema_version = Column(String(64), nullable=False, default="")
    explained_class = Column(String(32), nullable=False, default="At Risk")
    explainer_method = Column(String(80), nullable=False, default="")
    output_space = Column(String(64), nullable=False, default="base_model_probability")
    background_ref = Column(String(160), nullable=False, default="")
    base_value = Column(Float, nullable=True)
    explained_output = Column(Float, nullable=True)
    additivity_delta = Column(Float, nullable=True)
    contributions_json = Column(Text, nullable=False, default="[]")
    limitations_json = Column(Text, nullable=False, default="[]")
    nlg_summary = Column(Text, nullable=False, default="")
    created_at = Column(String(32), nullable=False, default=utcnow_str)


class WhatIfScenario(Base):
    __tablename__ = "what_if_scenarios"
    __table_args__ = (
        Index("ix_whatif_college_pred", "college_id", "prediction_id"),
    )

    scenario_id = Column(Integer, primary_key=True, autoincrement=True)
    college_id = Column(Integer, ForeignKey("colleges.college_id", ondelete="CASCADE"), nullable=False, index=True)
    prediction_id = Column(Integer, ForeignKey("predictions.prediction_id", ondelete="CASCADE"), nullable=False, index=True)
    faculty_id = Column(Integer, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True)
    department_id = Column(Integer, nullable=True, index=True)
    class_id = Column(Integer, nullable=True, index=True)
    subject_id = Column(Integer, nullable=True, index=True)
    session_id = Column(Integer, nullable=True, index=True)
    student_code = Column(String(64), nullable=False, index=True)
    model_id = Column(Integer, nullable=True)
    model_version = Column(String(64), nullable=False, default="")
    scenario_label = Column(String(150), nullable=False, default="Academic Support Simulation")
    original_inputs_json = Column(Text, nullable=False, default="{}")
    modified_inputs_json = Column(Text, nullable=False, default="{}")
    original_category = Column(String(32), nullable=False, default="Average")
    simulated_category = Column(String(32), nullable=False, default="Average")
    original_probs_json = Column(Text, nullable=False, default="{}")
    simulated_probs_json = Column(Text, nullable=False, default="{}")
    feasibility_status = Column(String(32), nullable=False, default="feasible")
    feasibility_notes = Column(Text, nullable=False, default="")
    recommendation_summary = Column(Text, nullable=False, default="")
    is_hypothetical = Column(Boolean, nullable=False, default=True)
    created_at = Column(String(32), nullable=False, default=utcnow_str)
