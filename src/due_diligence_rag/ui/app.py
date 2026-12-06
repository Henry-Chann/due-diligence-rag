import logging
import sqlite3
import uuid
from datetime import UTC, datetime

import streamlit as st

from due_diligence_rag.application.workspace import WorkspaceService
from due_diligence_rag.config import WorkspaceSettings, get_settings
from due_diligence_rag.domain.workspace import Account
from due_diligence_rag.storage.catalog import AccessDenied, Record
from due_diligence_rag.ui.admin import render_admin
from due_diligence_rag.ui.auth import (
    actor_for_session,
    clear_session,
    login_screen,
    password_form,
)

logger = logging.getLogger(__name__)

# This tells Streamlit to create the service once and reuse it across reruns.
# Without caching, a new WorkspaceService and possibly new database connections 
# or processing resources could be created after every interaction like every clicking.
@st.cache_resource
def get_service() -> WorkspaceService:
    return WorkspaceService(get_settings(), WorkspaceSettings())

# This function validates or refreshes the current session when the user interacts with certain widgets.
def touch_session() -> None:
    service = get_service()
    try:
        actor_for_session(service.catalog, service.options)
    except AccessDenied:
        clear_session()


def current_actor(service: WorkspaceService) -> Account:
    try:
        return actor_for_session(service.catalog, service.options, touch=False)
    except AccessDenied:
        clear_session()
        st.rerun(scope="app")


@st.dialog("Upload PDF", width="large")
def upload_dialog(
    service: WorkspaceService, document: Record | None = None
) -> None:
    actor = current_actor(service)
    if document is not None:
        versions = service.catalog.versions(actor, document["document_id"])
        st.text(document["title"])
        st.caption(f"Library: {document['grade_name']}")
        if not versions:
            st.stop()
    else:
        grades = service.catalog.grades(actor)
        own_grade = next(
            grade for grade in grades if grade["grade_id"] == actor.grade_id
        )
        st.caption(f"Library: {own_grade['name']}")
    target = document["document_id"] if document is not None else "new"
    token_key = f"upload_token_{target}"
    if token_key not in st.session_state:
        st.session_state[token_key] = str(uuid.uuid4())
    with st.form("upload_pdf", clear_on_submit=True):
        uploaded = st.file_uploader("PDF document", type=["pdf"])
        submitted = st.form_submit_button(
            "Add version" if document is not None else "Upload",
            icon=":material/upload:",
            on_click=touch_session,
        )
    if submitted:
        if uploaded is None:
            st.error("Select a PDF document.")
            return
        try:
            actor = current_actor(service)
            service.upload(
                actor,
                uploaded.name,
                uploaded.getvalue(),
                st.session_state[token_key],
                document_id=document["document_id"] if document else None,
            )
        except (ValueError, sqlite3.Error, OSError) as error:
            st.error(
                str(error)
                if isinstance(error, ValueError)
                else "Upload failed. Contact the server administrator."
            )
        else:
            del st.session_state[token_key]
            st.rerun(scope="app")


@st.dialog("Version history", width="large")
def history_dialog(service: WorkspaceService, document: Record) -> None:
    actor = current_actor(service)
    versions = service.catalog.versions(actor, document["document_id"])
    st.text(document["title"])
    by_id = {version["version_id"]: version for version in versions}
    version_id = st.selectbox(
        "Version",
        list(by_id),
        format_func=lambda value: (
            f"v{by_id[value]['version_number']} - {by_id[value]['state']}"
        ),
        on_change=touch_session,
    )
    version = by_id[version_id]
    st.text(version["filename"])
    created_at = datetime.fromtimestamp(version["created_at"], tz=UTC)
    st.caption(
        f"Uploaded by {version['uploader']} | {created_at:%Y-%m-%d %H:%M UTC}"
    )
    latest_document = next(
        item
        for item in service.catalog.documents(actor)
        if item["document_id"] == document["document_id"]
    )
    if version_id == latest_document["active_version_id"]:
        st.success("Current version")
    st.caption("SHA-256")
    st.code(version["sha256"], language=None)
    if version["error_message"]:
        st.error(version["error_message"])
    if version["state"] in {"failed", "interrupted"}:
        if st.button(
            "Retry processing",
            icon=":material/refresh:",
            on_click=touch_session,
        ):
            service.retry(current_actor(service), version_id)
            st.rerun(scope="app")
    if version["chunks_path"]:
        with st.expander("Passages"):
            for text in service.history_text(
                current_actor(service), document["document_id"], version_id
            ):
                st.text(text)
                st.divider()


def render_library(
    service: WorkspaceService, actor: Account, documents: list[Record]
) -> None:
    st.subheader("Documents")
    search_column, upload_column = st.columns([3, 1])
    with search_column:
        search = st.text_input(
            "Find document",
            label_visibility="collapsed",
            placeholder="Find document",
            on_change=touch_session,
        )
    with upload_column:
        if st.button(
            "Upload PDF",
            icon=":material/upload:",
            width="stretch",
            on_click=touch_session,
        ):
            upload_dialog(service)
    grades = service.catalog.grades(actor)
    grade_names = {grade["grade_id"]: grade["name"] for grade in grades}
    selected_grade = st.selectbox(
        "Library",
        ["all", *grade_names],
        format_func=lambda value: (
            "All accessible grades" if value == "all" else grade_names[value]
        ),
        on_change=touch_session,
    )
    visible = [
        document
        for document in documents
        if search.lower() in document["title"].lower()
        and (selected_grade == "all" or document["grade_id"] == selected_grade)
    ]
    if not visible:
        st.info("No documents found.")
        return
    selection = st.dataframe(
        [
            {
                "Document": document["title"],
                "Grade": document["grade_name"],
                "Current": (
                    f"v{document['current_version']}"
                    if document["current_version"]
                    else "-"
                ),
                "Latest status": document["latest_state"],
                "Updated": datetime.fromtimestamp(
                    document["updated_at"], tz=UTC
                ).strftime("%Y-%m-%d %H:%M"),
            }
            for document in visible
        ],
        width="stretch",
        hide_index=True,
        height=420,
        on_select=touch_session,
        selection_mode="single-row",
        key="documents_table",
    )
    selected_rows = selection.selection.rows
    selected = (
        visible[selected_rows[0]]
        if selected_rows and selected_rows[0] < len(visible)
        else None
    )
    update_column, history_column = st.columns(2)
    with update_column:
        if (
            st.button(
                "Add version",
                icon=":material/upload_file:",
                disabled=selected is None,
                on_click=touch_session,
                width="stretch",
            )
            and selected is not None
        ):
            upload_dialog(service, selected)
    with history_column:
        if (
            st.button(
                "History",
                icon=":material/history:",
                disabled=selected is None,
                on_click=touch_session,
                width="stretch",
            )
            and selected is not None
        ):
            history_dialog(service, selected)


def render_questions(
    service: WorkspaceService, actor: Account, documents: list[Record]
) -> None:
    st.subheader("Questions")
    ready = {
        document["document_id"]: document
        for document in documents
        if document["active_version_id"]
    }
    scope_signature = tuple(
        sorted(
            (key, value["active_version_id"]) for key, value in ready.items()
        )
    )
    saved = st.session_state.get("evidence")
    if saved is not None and saved["scope_signature"] != scope_signature:
        st.session_state.pop("evidence", None)
        st.info("Current documents changed. Ask your question again.")
    scope = st.segmented_control(
        "Search scope",
        ["All accessible", "Selected documents"],
        default="All accessible",
        on_change=touch_session,
    )
    selected_ids = None
    if scope == "Selected documents":
        selected_ids = st.multiselect(
            "Documents",
            list(ready),
            format_func=lambda key: (
                f"{ready[key]['title']} ({ready[key]['grade_name']})"
            ),
            on_change=touch_session,
        )
    with st.form("question"):
        query = st.text_area("Question", max_chars=4000, height=100)
        submitted = st.form_submit_button(
            "Search passages",
            icon=":material/search:",
            disabled=not ready,
            on_click=touch_session,
        )
    if not ready:
        st.info("No accessible documents are ready for search.")
    if submitted:
        if selected_ids == []:
            st.error("Select at least one document.")
            return
        try:
            with st.spinner("Searching current documents..."):
                results = service.search(
                    current_actor(service), query, selected_ids
                )
        except ValueError as error:
            st.error(str(error))
            return
        except AccessDenied:
            clear_session()
            st.rerun(scope="app")
        except Exception:
            logger.exception("Workspace retrieval failed")
            st.error("Search is unavailable. Contact the administrator.")
            return
        st.session_state["evidence"] = {
            "scope_signature": scope_signature,
            "query": query,
            "results": results,
        }
    saved = st.session_state.get("evidence")
    if saved is not None:
        current_actor(service)
        st.divider()
        st.text(saved["query"])
        if not saved["results"]:
            st.info("No source passages were found.")
        for result in saved["results"]:
            st.text(result.filename)
            pages = ", ".join(map(str, result.page_numbers))
            st.caption(
                f"v{result.version_number} | "
                f"Pages: {pages if pages else 'not available'}"
            )
            if result.headings:
                st.text(" / ".join(result.headings))
            st.text(result.text)
            with st.expander("Source context"):
                st.text(result.contextualized_text)
            st.divider()


@st.fragment(run_every="3s")
def render_workspace(service: WorkspaceService) -> None:
    actor = current_actor(service)
    documents = service.catalog.documents(actor)
    library_column, question_column = st.columns([2, 3], gap="large")
    with library_column:
        render_library(service, actor, documents)
    with question_column:
        render_questions(service, actor, documents)


def main() -> None:
    st.set_page_config(
        page_title="Due Diligence",
        page_icon=":material/folder_open:",
        layout="wide",
    )
    try:
        service = get_service()
    except Exception:
        logger.exception("Workspace startup failed")
        st.error("Workspace unavailable. Contact the server administrator.")
        st.stop()
    if st.session_state.get("actor") is None:
        login_screen(service.catalog)
        st.stop()
    try:
        actor = actor_for_session(service.catalog, service.options)
        if actor.must_change_password:
            st.title("Change temporary password")
            password_form(service.catalog, actor)
            if st.button("Sign out", icon=":material/logout:"):
                clear_session()
                st.rerun()
            st.stop()
        with st.sidebar:
            st.title("Due Diligence")
            st.text(actor.username)
            grades = service.catalog.grades(actor)
            st.caption(
                next(
                    grade["name"]
                    for grade in grades
                    if grade["grade_id"] == actor.grade_id
                )
            )
            pages = ["Workspace", "Password"]
            if actor.is_admin:
                pages.append("Administration")
            page = st.radio("Navigation", pages)
            if st.button("Sign out", icon=":material/logout:"):
                clear_session()
                st.rerun()
        if page == "Administration":
            render_admin(service.catalog, actor)
        elif page == "Password":
            st.title("Change password")
            password_form(service.catalog, actor)
        else:
            st.title("Due Diligence")
            render_workspace(service)
    except AccessDenied:
        clear_session()
        st.rerun()
    except sqlite3.Error:
        logger.exception("Workspace catalog failed")
        st.error("Workspace unavailable. Contact the administrator.")


if __name__ == "__main__":
    main()
