import html
import streamlit as st
from backend import repositories as repo
from ui.shared import clear_auth_query_params, render_html, status_pill_html


def render_faculty_profile_settings(user: dict, auth_ctx):
    """Phase 8: Faculty Profile, Read-Only College/Assignments, Change Password, Notification Prefs & Logout."""
    render_html(
        """
        <div class="page-title">My Profile &amp; Settings</div>
        <div class="page-subtitle">Manage your display details, password, and notification preferences while inspecting your authorized college scope.</div>
        """
    )

    profile = repo.get_faculty_profile_info(auth_ctx)
    prefs = profile.get("notification_prefs") or {}

    t_prof, t_sec, t_notif = st.tabs([
        "Profile & Assigned Scope",
        "Security & Change Password",
        "Notification Preferences & Session",
    ])

    # ---------------------------------------------------------
    # TAB 1: Profile & Read-Only College/Department Assignments
    # ---------------------------------------------------------
    with t_prof:
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Faculty Profile</div>', unsafe_allow_html=True)
                pill = status_pill_html(profile["status"])
                render_html(
                    f"""
                    <div style="font-size:13.5px; line-height:1.85; color:#334155; margin-bottom:10px;">
                        <strong>Username:</strong> <code>{html.escape(str(profile['username']))}</code><br/>
                        <strong>Assigned Role:</strong> {html.escape(str(profile['role']))} (Locked)<br/>
                        <strong>Account Status:</strong> {pill}
                    </div>
                    """
                )
                with st.form("fac_profile_edit_form"):
                    new_name = st.text_input("Display Name", value=str(profile["name"]))
                    new_email = st.text_input("Email Address", value=str(profile["email"] or ""))
                    st.text_input("Role (Read-Only)", value=str(profile["role"]), disabled=True)
                    st.text_input("College Affiliation (Read-Only)", value=f"{profile['college_name']} ({profile['college_code']})", disabled=True)
                    if st.form_submit_button("Save Profile Details", type="primary"):
                        ok, msg = repo.update_own_profile_preferences(
                            auth_ctx, full_name=new_name, email=new_email
                        )
                        if ok:
                            st.session_state.user["full_name"] = new_name.strip()
                            st.session_state.user["name"] = new_name.strip()
                            st.session_state.user["email"] = new_email.strip()
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                st.caption("Faculty cannot modify their role or college/subject assignments. Contact your Department HOD for assignment updates.")

        with col_right:
            with st.container(border=True):
                st.markdown('<div class="card-heading">College &amp; Department Details</div>', unsafe_allow_html=True)
                depts = ", ".join(profile["departments"]) if profile["departments"] else "No department assignments yet"
                courses = ", ".join(profile["courses"]) if profile["courses"] else "No course assignments yet"
                sessions = ", ".join(profile["sessions"]) if profile["sessions"] else "No sessions assigned yet"
                addr = profile["college_address"] or "Address not set"
                c_email = profile["college_email"] or "Not specified"
                render_html(
                    f"""
                    <div style="font-size:13.5px; line-height:1.9; color:#334155;">
                        <strong>College:</strong> {html.escape(str(profile['college_name']))} (<code>{html.escape(str(profile['college_code']))}</code>)<br/>
                        <strong>College Email:</strong> {html.escape(str(c_email))}<br/>
                        <strong>Address:</strong> {html.escape(str(addr))}<br/>
                        <strong>Departments:</strong> {html.escape(depts)}<br/>
                        <strong>Courses:</strong> {html.escape(courses)}<br/>
                        <strong>Academic Sessions:</strong> {html.escape(sessions)}<br/>
                        <strong>Assigned Scope:</strong> {profile['assigned_classes_count']} Classes &bull; {profile['assigned_subjects_count']} Subjects &bull; {profile['assigned_students_count']} Students
                    </div>
                    """
                )

        with st.container(border=True):
            st.markdown('<div class="card-heading">Assigned Classes &amp; Subjects</div>', unsafe_allow_html=True)
            assign_df = profile["assignments_df"]
            if assign_df.empty:
                st.info("No classes or subjects have been assigned to your account yet.")
            else:
                disp = assign_df[
                    ["session_name", "department_name", "course_name", "class_name", "semester", "section", "subject_code", "subject_name"]
                ].rename(
                    columns={
                        "session_name": "Session",
                        "department_name": "Department",
                        "course_name": "Course",
                        "class_name": "Class",
                        "semester": "Semester",
                        "section": "Section",
                        "subject_code": "Subject Code",
                        "subject_name": "Subject",
                    }
                )
                st.dataframe(disp, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Assigned Scope (CSV)",
                    data=disp.to_csv(index=False).encode("utf-8"),
                    file_name=f"faculty_assignments_{profile['username']}.csv",
                    mime="text/csv",
                    key="prof_dl_assign_csv",
                )

    # ---------------------------------------------------------
    # TAB 2: Change Password
    # ---------------------------------------------------------
    with t_sec:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Change Your Account Password</div>', unsafe_allow_html=True)
            st.caption("Minimum 8 characters required. Your college and role assignments remain unchanged.")
            with st.form("fac_change_pwd_form", clear_on_submit=True):
                cur_pwd = st.text_input("Current Password", type="password")
                new_pwd = st.text_input("New Password (min 8 chars)", type="password")
                cnf_pwd = st.text_input("Confirm New Password", type="password")
                if st.form_submit_button("Update Password", type="primary"):
                    ok, msg = repo.change_own_password(auth_ctx, cur_pwd, new_pwd, cnf_pwd)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    # ---------------------------------------------------------
    # TAB 3: Notification Preferences & Logout
    # ---------------------------------------------------------
    with t_notif:
        c_n, c_s = st.columns([1.5, 1.0], gap="medium")
        with c_n:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Notification Preferences</div>', unsafe_allow_html=True)
                with st.form("fac_notif_prefs_form"):
                    p_risk = st.checkbox("At-Risk Student Review Alerts", value=bool(prefs.get("at_risk_alerts", True)))
                    p_ment = st.checkbox("Mentoring Follow-Up Reminders", value=bool(prefs.get("mentoring_reminders", True)))
                    p_up = st.checkbox("Dataset Upload & Validation Summaries", value=bool(prefs.get("upload_summaries", True)))
                    p_dig = st.checkbox("Weekly Cohort Analytics Digest", value=bool(prefs.get("weekly_digest", False)))
                    if st.form_submit_button("Save Notification Preferences", type="primary"):
                        ok, msg = repo.update_own_profile_preferences(
                            auth_ctx,
                            prefs={
                                "at_risk_alerts": p_risk,
                                "mentoring_reminders": p_ment,
                                "upload_summaries": p_up,
                                "weekly_digest": p_dig,
                            },
                        )
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

        with c_s:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Session Control</div>', unsafe_allow_html=True)
                st.write(f"Signed in as **{profile['name']}** (`{profile['username']}`).")
                if st.button("Logout / Sign Out", key="prof_logout_btn", type="secondary", use_container_width=True):
                    st.session_state.user = None
                    st.session_state.selected_role = None
                    st.session_state.auth_mode = "login"
                    st.session_state.pop("selected_class_ds_id", None)
                    clear_auth_query_params()
                    st.rerun()

    render_html('<div class="footer-note">Faculty role and college assignments are strictly read-only and enforced on the backend.</div>')
