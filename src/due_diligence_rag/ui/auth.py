import argparse
import getpass
import secrets
import time
from functools import lru_cache

import streamlit as st
from streamlit_authenticator import Hasher

from due_diligence_rag.config import WorkspaceSettings
from due_diligence_rag.domain.workspace import Account
from due_diligence_rag.storage.catalog import AccessDenied, Catalog
from due_diligence_rag.ui.styles import PRODUCT_TAGLINE, hero_block, page_header

# This function validates a new password and converts it into a secure password hash.
def hash_password(password: str) -> str:
    if len(password) < 12 or len(password.encode("utf-8")) > 72:
        raise ValueError(
            "Use at least 12 characters and at most 72 UTF-8 bytes."
        )
    return Hasher.hash(password)


@lru_cache(maxsize=1)
def dummy_hash() -> str:
    return Hasher.hash(secrets.token_urlsafe(32))


def authenticate(
    catalog: Catalog, username: str, password: str
) -> Account | None:
    record = catalog.login_record(username)
    encoded_length = len(password.encode("utf-8"))
    valid_length = 0 < encoded_length <= 72
    valid = (
        Hasher.check_pw(
            password if valid_length else "invalid-password",
            record["password_hash"] if record is not None else dummy_hash(),
        )
        and valid_length
    )
    if record is None or record["locked_until"] > time.time():
        valid = False
    catalog.record_login(username, valid)
    if not valid or record is None:
        return None
    try:
        return catalog.finish_login(
            username, record["password_hash"], record["session_revision"]
        )
    except AccessDenied:
        return None


def clear_session() -> None:
    st.session_state.clear()


def actor_for_session(
    catalog: Catalog, options: WorkspaceSettings, *, touch: bool = True
) -> Account:
    actor = st.session_state.get("actor")
    now = time.time()
    if (
        actor is None
        or now - st.session_state.get("last_activity", 0)
        > options.idle_timeout_seconds
        or now - st.session_state.get("login_started", 0)
        > options.session_timeout_seconds
    ):
        clear_session()
        raise AccessDenied("Your session expired. Sign in again.")
    try:
        current = catalog.refresh(actor)
    except AccessDenied:
        clear_session()
        raise
    if touch:
        st.session_state["last_activity"] = now
    return current


def login_screen(catalog: Catalog) -> None:
    st.markdown(
        hero_block(tagline=PRODUCT_TAGLINE),
        unsafe_allow_html=True,
    )
    _left, form_column, _right = st.columns([1, 1.35, 1])
    with form_column:
        with st.form("login", clear_on_submit=True):
            username = st.text_input("Username", max_chars=80)
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button(
                "Sign in", icon=":material/login:", width="stretch"
            )
        if submitted:
            account = authenticate(catalog, username, password)
            if account is None:
                st.error(
                    "Sign-in failed. Check your credentials or try later."
                )
                return
            clear_session()
            st.session_state["actor"] = account
            st.session_state["login_started"] = time.time()
            st.session_state["last_activity"] = time.time()
            st.rerun()


def password_form(
    catalog: Catalog,
    actor: Account,
    *,
    title: str = "Change password",
    subtitle: str = "Use a strong password of at least 12 characters.",
) -> None:
    st.markdown(page_header(title, subtitle), unsafe_allow_html=True)
    with st.form("change_password", clear_on_submit=True):
        current_password = st.text_input("Current password", type="password")
        new_password = st.text_input("New password", type="password")
        confirmation = st.text_input("Confirm new password", type="password")
        submitted = st.form_submit_button(
            "Change password", icon=":material/password:"
        )
    if submitted:
        verified = authenticate(catalog, actor.username, current_password)
        if (
            verified is None
            or verified.session_revision != actor.session_revision
        ):
            st.error("Current password could not be verified.")
            return
        if new_password != confirmation or new_password == current_password:
            st.error("Passwords must match and differ from the old password.")
            return
        try:
            catalog.change_password(
                actor, actor.user_id, hash_password(new_password)
            )
        except ValueError as error:
            st.error(str(error))
            return
        clear_session()
        st.rerun()


def bootstrap_admin() -> None:
    parser = argparse.ArgumentParser(description="Create initial admin")
    parser.add_argument("--username", required=True)
    parser.add_argument("--grade", required=True)
    parser.add_argument("--seniority", type=int, required=True)
    arguments = parser.parse_args()
    if not arguments.username.strip() or not arguments.grade.strip():
        parser.error("Username and grade cannot be empty.")
    password = getpass.getpass("Initial administrator password: ")
    if password != getpass.getpass("Confirm password: "):
        parser.error("Passwords do not match.")
    options = WorkspaceSettings()
    Catalog(options.workspace_root / "catalog.sqlite3").bootstrap(
        arguments.username,
        hash_password(password),
        arguments.grade,
        arguments.seniority,
    )
    print(
        "Initial administrator created. No password was stored in plaintext."
    )


if __name__ == "__main__":
    bootstrap_admin()
