import sqlite3

import streamlit as st

from due_diligence_rag.domain.workspace import Account
from due_diligence_rag.storage.catalog import Catalog
from due_diligence_rag.ui.auth import hash_password
from due_diligence_rag.ui.styles import page_header, panel_header


def render_admin(catalog: Catalog, actor: Account) -> None:
    grades = catalog.admin_grades(actor)
    users = catalog.users(actor)
    grade_names = {grade["grade_id"]: grade["name"] for grade in grades}
    st.markdown(
        page_header(
            "Administration",
            "Manage accounts, access grades, and temporary passwords.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        panel_header("Accounts", "Active users and their assigned grades."),
        unsafe_allow_html=True,
    )
    st.dataframe(
        [
            {
                "Username": user["username"],
                "Grade": grade_names[user["grade_id"]],
                "Administrator": bool(user["is_admin"]),
                "Active": bool(user["is_active"]),
            }
            for user in users
        ],
        hide_index=True,
        width="stretch",
    )
    create_column, manage_column = st.columns(2, gap="large")
    with create_column:
        st.markdown(
            panel_header("Create account", "Provision a user with a temporary password."),
            unsafe_allow_html=True,
        )
        with st.form("create_account", clear_on_submit=True):
            username = st.text_input("Username", max_chars=80)
            grade_id = st.selectbox(
                "Grade", list(grade_names), format_func=grade_names.__getitem__
            )
            password = st.text_input("Temporary password", type="password")
            is_admin = st.checkbox("Administrator")
            submitted = st.form_submit_button(
                "Create account", icon=":material/person_add:"
            )
        if submitted:
            try:
                catalog.create_user(
                    actor,
                    username,
                    hash_password(password),
                    grade_id,
                    is_admin,
                )
            except (ValueError, sqlite3.IntegrityError):
                st.error(
                    "Check the username, grade, and password requirements."
                )
            else:
                st.rerun()
    with manage_column:
        st.markdown(
            panel_header("Manage account", "Update role, grade, or reset access."),
            unsafe_allow_html=True,
        )
        user_by_id = {user["user_id"]: user for user in users}
        selected_id = st.selectbox(
            "Account",
            list(user_by_id),
            format_func=lambda value: user_by_id[value]["username"],
        )
        selected = user_by_id[selected_id]
        with st.form(f"edit_account_{selected_id}"):
            updated_grade = st.selectbox(
                "Assigned grade",
                list(grade_names),
                index=list(grade_names).index(selected["grade_id"]),
                format_func=grade_names.__getitem__,
            )
            updated_admin = st.checkbox(
                "Administrator", value=bool(selected["is_admin"])
            )
            updated_active = st.checkbox(
                "Active", value=bool(selected["is_active"])
            )
            saved = st.form_submit_button(
                "Save account", icon=":material/save:"
            )
        if saved:
            try:
                catalog.update_user(
                    actor,
                    selected_id,
                    updated_grade,
                    updated_admin,
                    updated_active,
                )
            except (ValueError, sqlite3.IntegrityError) as error:
                st.error(
                    str(error)
                    if isinstance(error, ValueError)
                    else "Account could not be updated."
                )
            else:
                st.rerun()
        with st.form("reset_password", clear_on_submit=True):
            temporary = st.text_input(
                "New temporary password", type="password"
            )
            reset = st.form_submit_button(
                "Reset password", icon=":material/password:"
            )
        if reset:
            try:
                catalog.change_password(
                    actor, selected_id, hash_password(temporary), reset=True
                )
            except ValueError as error:
                st.error(str(error))
            else:
                st.success(
                    "Password reset. Existing sessions are invalidated."
                )
                st.rerun()
    st.divider()
    st.markdown(
        panel_header(
            "Grades",
            "Seniority controls library access. Existing grades stay fixed.",
        ),
        unsafe_allow_html=True,
    )
    st.dataframe(
        [
            {"Grade": grade["name"], "Seniority": grade["seniority"]}
            for grade in grades
        ],
        hide_index=True,
        width="stretch",
    )
    with st.form("create_grade", clear_on_submit=True):
        name = st.text_input("Grade name", max_chars=80)
        seniority = st.number_input(
            "Seniority",
            min_value=-1000,
            max_value=1000,
            step=1,
            help="Larger values are more senior. Existing grades are fixed.",
        )
        created = st.form_submit_button("Create grade", icon=":material/add:")
    if created:
        try:
            catalog.create_grade(actor, name, seniority)
        except (ValueError, sqlite3.IntegrityError):
            st.error("Enter a unique grade name and seniority.")
        else:
            st.rerun()
