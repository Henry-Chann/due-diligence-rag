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
from due_diligence_rag.ui.styles import (
    PRODUCT_NAME,
    answer_block,
    brand_mark,
    chip,
    format_status_label,
    identity_strip,
    inject_styles,
    page_header,
    panel_header,
    query_label,
    source_card,
    status_legend,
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
    # Gets the current authenticated actor.
    actor = current_actor(service)
    if document is not None:
        versions = service.catalog.versions(actor, document["document_id"])
        st.markdown(f"**{document['title']}**")
        st.caption(f"Library: {document['grade_name']}")
        if not versions:
            st.stop()
    else:
        # Finds that actor’s own grade.
        grades = service.catalog.grades(actor)
        own_grade = next(
            grade for grade in grades if grade["grade_id"] == actor.grade_id
        )
        # Display the library associated with the actor's own grade.
        st.caption(f"Library: {own_grade['name']}")
    target = document["document_id"] if document is not None else "new"
    # Creates a unique submission token in session state.
    # Streamlit can rerun, browsers can resubmit, and users may click more than once. In Catalog.submit(), the system checks whether the submission_token already exists. If it does, it returns the previously created version ID instead of inserting a duplicate processing job.
    token_key = f"upload_token_{target}"
    if token_key not in st.session_state:
        st.session_state[token_key] = str(uuid.uuid4())
    # Shows a PDF file uploader and the upload submission button.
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
                # This retrieves the content of the uploaded PDF file as bytes.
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
    st.markdown(f"**{document['title']}**")
    by_id = {version["version_id"]: version for version in versions}
    version_id = st.selectbox(
        "Version",
        list(by_id),
        format_func=lambda value: (
            f"v{by_id[value]['version_number']} · "
            f"{format_status_label(by_id[value]['state'])}"
        ),
        on_change=touch_session,
    )
    version = by_id[version_id]
    st.markdown(f"**{version['filename']}**")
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
        st.markdown(
            f'<div class="dd-status-ok">{chip("Current version", "ready")}</div>',
            unsafe_allow_html=True,
        )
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
    st.markdown(
        panel_header(
            "Documents",
            "Search libraries, upload PDFs, and track processing status.",
        ),
        unsafe_allow_html=True,
    )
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
    st.markdown(status_legend(), unsafe_allow_html=True)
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
                "Latest status": format_status_label(document["latest_state"]),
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
    st.markdown(
        panel_header(
            "Questions",
            "Ask across ready documents and inspect cited source passages.",
        ),
        unsafe_allow_html=True,
    )

    # List out all the available documents for searching for the current actor.
    # Note that when the new version document is being processed, the old version one will still be available.
    ready = {
        document["document_id"]: document
        for document in documents
        if document["active_version_id"]
    }

    # Create a signature representing the current document versions.
    scope_signature = tuple(
        sorted(
            (key, value["active_version_id"]) for key, value in ready.items()
        )
    )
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
    context_signature = (
        actor.user_id,
        actor.session_revision,
        scope_signature,
        None if selected_ids is None else tuple(sorted(selected_ids)),
        service.settings.generation_model_name,
    )
    saved = st.session_state.get("evidence")
    if saved is not None and (
        saved.get("context_signature") != context_signature
    ):
        st.session_state.pop("evidence", None)
        st.info("Question scope changed. Ask your question again.")
    with st.form("question"):
        query = st.text_area("Question", max_chars=4000, height=100)
        submitted = st.form_submit_button(
            "Ask question",
            icon=":material/question_answer:",
            disabled=not ready,
            on_click=touch_session,
        )
    if not ready:
        st.info("No accessible documents are ready for search.")
    if submitted:
        st.session_state.pop("evidence", None)
        if selected_ids == []:
            st.error("Select at least one document.")
            return
        try:
            with st.spinner("Searching documents and generating an answer..."):
                answer = service.answer(
                    current_actor(service), query, selected_ids
                )
                current_actor(service)
        except ValueError as error:
            st.error(str(error))
            return
        except AccessDenied:
            clear_session()
            st.rerun(scope="app")
        except (OSError, RuntimeError, sqlite3.Error, MemoryError):
            logger.error("Workspace question processing failed")
            st.error("Questions are unavailable. Contact the administrator.")
            return
        st.session_state["evidence"] = {
            "context_signature": context_signature,
            "query": query,
            "answer": answer,
        }
    saved = st.session_state.get("evidence")
    if saved is not None:
        current_actor(service)
        st.divider()
        st.markdown(query_label(saved["query"]), unsafe_allow_html=True)
        answer = saved["answer"]
        if answer.status == "unavailable":
            st.warning(answer.text)
        elif answer.status == "insufficient_evidence":
            st.info(answer.text)
        else:
            st.markdown(answer_block(answer.text), unsafe_allow_html=True)
        st.caption(f"Model: {answer.model}")
        excerpts = {
            excerpt.source.chunk_id: excerpt for excerpt in answer.excerpts
        }
        for result in answer.sources:
            excerpt = excerpts.get(result.chunk_id)
            label = f"[{excerpt.source_id}] " if excerpt else ""
            pages = ", ".join(map(str, result.page_numbers))
            st.markdown(
                source_card(
                    title=f"{label}{result.filename}",
                    meta=(
                        f"v{result.version_number} · "
                        f"Pages: {pages if pages else 'not available'}"
                    ),
                    headings=" / ".join(result.headings)
                    if result.headings
                    else None,
                    body=result.text,
                ),
                unsafe_allow_html=True,
            )
            with st.expander("Source context"):
                st.text(result.contextualized_text)
            if excerpt is not None:
                with st.expander(f"Model context [{excerpt.source_id}]"):
                    st.text(excerpt.text)


# This means the workspace fragment refreshes every three seconds. The main reason is to update document processing.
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
        page_title=PRODUCT_NAME,
        page_icon=":material/folder_open:",
        layout="wide",
    )
    inject_styles()
    try:
        service = get_service()
    except Exception:
        logger.exception("Workspace startup failed")
        st.error("Workspace unavailable. Contact the server administrator.")
        st.stop()
    if st.session_state.get("actor") is None:
        login_screen(service.catalog)
        #st.stop() prevents the rest of the workspace from appearing before authentication succeeds.
        st.stop()
    try:
        actor = actor_for_session(service.catalog, service.options)
        if actor.must_change_password:
            password_form(
                service.catalog,
                actor,
                title="Change temporary password",
                subtitle="Replace the temporary password before opening the workspace.",
            )
            if st.button("Sign out", icon=":material/logout:"):
                clear_session()
                st.rerun()
            st.stop()

        #Below define the sidebar layout.
        with st.sidebar:
            st.markdown(brand_mark(compact=True), unsafe_allow_html=True)
            grades = service.catalog.grades(actor)
            grade_name = next(
                grade["name"]
                for grade in grades
                if grade["grade_id"] == actor.grade_id
            )
            st.markdown(
                identity_strip(actor.username, grade_name),
                unsafe_allow_html=True,
            )
            pages = ["Workspace", "Password"]
            # Administration page is only for administrators.
            if actor.is_admin:
                pages.append("Administration")
            page = st.radio("Navigation", pages, label_visibility="collapsed")
            if st.button("Sign out", icon=":material/logout:", width="stretch"):
                clear_session()
                st.rerun()
        if page == "Administration":
            render_admin(service.catalog, actor)
        elif page == "Password":
            password_form(service.catalog, actor)
        else:
            st.markdown(
                page_header(
                    PRODUCT_NAME,
                    "Upload versioned PDFs, monitor indexing, and ask with citations.",
                ),
                unsafe_allow_html=True,
            )
            render_workspace(service)
    except AccessDenied:
        clear_session()
        st.rerun()
    except sqlite3.Error:
        logger.exception("Workspace catalog failed")
        st.error("Workspace unavailable. Contact the administrator.")


if __name__ == "__main__":
    main()
