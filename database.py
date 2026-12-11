import pandas as pd
from backend import repositories as repo
from backend.migrations import run_migrations
from backend.security import AuthContext, anonymize_student_code


def init_db():
    run_migrations()


def anonymize_id(student_id: str) -> str:
    return anonymize_student_code(student_id)


def auth_context_from_user(user_dict: dict | None) -> AuthContext | None:
    return repo.auth_context_from_user_dict(user_dict)


def get_thresholds(college_id: int | None = None) -> dict:
    return repo.get_college_thresholds(college_id=college_id)


def update_thresholds(
    risk_att: float,
    risk_score: float,
    good_att: float,
    good_score: float,
    auth_ctx: AuthContext | None = None,
):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required to update college thresholds.")
    repo.update_college_thresholds(auth_ctx, risk_att, risk_score, good_att, good_score)


def authenticate_user(username: str, password: str, expected_role: str = None):
    return repo.authenticate_user(username, password, expected_role=expected_role)


def create_user(
    username: str,
    password: str,
    role: str,
    full_name: str,
    email: str | None = None,
    auth_ctx: AuthContext | None = None,
    department_id: int | None = None,
    employee_id: str | None = None,
    designation: str | None = None,
    must_change_password: bool = False,
):
    if auth_ctx is None:
        return None, "Authentication context is required to create accounts."
    return repo.create_college_user(
        auth_ctx,
        username,
        password,
        role,
        full_name,
        email=email,
        department_id=department_id,
        employee_id=employee_id,
        designation=designation,
        must_change_password=must_change_password,
    )


def update_user_password(user_id: int, new_password: str, auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        return False, "Authentication context is required to update passwords."
    return repo.update_user_password(auth_ctx, user_id, new_password)


def update_user_status(user_id: int, status: str, auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        return False, "Authentication context is required to update status."
    return repo.update_user_status(auth_ctx, user_id, status)


def get_all_users(auth_ctx: AuthContext | None = None) -> pd.DataFrame:
    if auth_ctx is None:
        return pd.DataFrame()
    return repo.get_college_users_df(auth_ctx)


def delete_user_by_id(user_id: int, current_username: str = "", auth_ctx: AuthContext | None = None) -> bool:
    if auth_ctx is None:
        return False
    return repo.delete_college_user(auth_ctx, user_id)


def save_uploaded_dataset(
    dataset_name: str,
    class_name: str,
    subject: str,
    semester: str,
    uploaded_by: str,
    records_df: pd.DataFrame,
    replace_existing: bool = True,
    auth_ctx: AuthContext | None = None,
    class_id: int | None = None,
    subject_id: int | None = None,
    model_id: int | None = None,
    generate_predictions: bool = True,
) -> int:
    if auth_ctx is None:
        raise PermissionError("Authentication context is required to save uploaded records.")
    return repo.save_uploaded_class_records(
        auth_ctx=auth_ctx,
        dataset_name=dataset_name,
        class_name=class_name,
        subject=subject,
        semester=semester,
        records_df=records_df,
        replace_existing=replace_existing,
        class_id=class_id,
        subject_id=subject_id,
        model_id=model_id,
        generate_predictions=generate_predictions,
    )


def generate_predictions_for_upload(
    upload_id: int,
    apply_predictions_fn,
    auth_ctx: AuthContext | None = None,
) -> dict:
    if auth_ctx is None:
        raise PermissionError("Authentication context is required to generate predictions.")
    return repo.generate_predictions_for_upload(auth_ctx, upload_id, apply_predictions_fn)


def get_datasets(uploaded_by: str = None, auth_ctx: AuthContext | None = None) -> pd.DataFrame:
    if auth_ctx is None:
        return pd.DataFrame()
    return repo.get_uploads_df(auth_ctx, only_own=bool(uploaded_by))


def delete_dataset(dataset_id: int, auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required to delete an upload.")
    repo.delete_upload(auth_ctx, dataset_id)


def get_students(
    dataset_id: int = None,
    uploaded_by: str = None,
    auth_ctx: AuthContext | None = None,
) -> pd.DataFrame:
    # Global ML trainer may call get_students() without auth_ctx; UI always passes auth_ctx
    return repo.get_academic_records_df(
        auth_ctx=auth_ctx,
        upload_id=dataset_id,
        only_own=bool(uploaded_by),
    )


def recalculate_all_students(classify_fn, auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    repo.recalculate_college_records(auth_ctx, classify_fn)


def record_bulk_attendance(
    dataset_id: int,
    att_date: str,
    records: list,
    marked_by: str,
    classify_fn,
    auth_ctx: AuthContext | None = None,
) -> int:
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    return repo.record_bulk_attendance(auth_ctx, dataset_id, att_date, records, classify_fn)


def update_student_marks(
    dataset_id: int,
    sid: str,
    i1: float,
    i2: float,
    asn: float,
    prac: float,
    exam: float,
    updated_by: str,
    classify_fn,
    auth_ctx: AuthContext | None = None,
):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    return repo.update_student_marks(auth_ctx, dataset_id, sid, i1, i2, asn, prac, exam, classify_fn)


def add_intervention(
    dataset_id: int,
    student_id: str,
    subject: str,
    faculty_name: str,
    action_plan: str,
    baseline_overall: float,
    auth_ctx: AuthContext | None = None,
):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    repo.add_intervention(auth_ctx, dataset_id, student_id, subject, action_plan, baseline_overall)


def update_intervention_status(intervention_id: int, status: str, auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    repo.update_intervention_status(auth_ctx, intervention_id, status)


def get_interventions(faculty_name: str = None, auth_ctx: AuthContext | None = None) -> pd.DataFrame:
    if auth_ctx is None:
        return pd.DataFrame()
    return repo.get_interventions_df(auth_ctx, only_own=bool(faculty_name))


def insert_prediction(
    student_id,
    attendance,
    internal_1,
    internal_2,
    assignment,
    practical,
    exam_marks,
    overall_score,
    predicted_final_marks,
    category,
    ml_category,
    confidence,
    main_reason,
    created_by,
    auth_ctx: AuthContext | None = None,
    record_id: int | None = None,
    model_id: int | None = None,
    probabilities: dict | None = None,
):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required to save predictions.")
    return repo.insert_prediction(
        auth_ctx=auth_ctx,
        student_id=student_id,
        attendance=attendance,
        internal_1=internal_1,
        internal_2=internal_2,
        assignment=assignment,
        practical=practical,
        exam_marks=exam_marks,
        overall_score=overall_score,
        predicted_final_marks=predicted_final_marks,
        category=category,
        ml_category=ml_category,
        confidence=confidence,
        main_reason=main_reason,
        record_id=record_id,
        model_id=model_id,
        probabilities=probabilities,
    )


def get_predictions(
    limit: int = None,
    category: str = "All",
    created_by: str = None,
    auth_ctx: AuthContext | None = None,
) -> pd.DataFrame:
    if auth_ctx is None:
        return pd.DataFrame()
    return repo.get_predictions_df(auth_ctx, limit=limit, category=category, only_own=bool(created_by))


def clear_predictions(auth_ctx: AuthContext | None = None):
    if auth_ctx is None:
        raise PermissionError("Authentication context is required.")
    repo.clear_predictions(auth_ctx)


init_db()
