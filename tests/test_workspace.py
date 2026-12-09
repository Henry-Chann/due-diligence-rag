import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from due_diligence_rag.application.workspace import WorkspaceService
from due_diligence_rag.config import Settings
from due_diligence_rag.domain.answer import AnswerResult
from due_diligence_rag.domain.document import RetrievalResult
from due_diligence_rag.domain.workspace import Account
from due_diligence_rag.embeddings.dense import DenseEmbeddingService
from due_diligence_rag.generation.service import OllamaAnswerGenerator
from due_diligence_rag.storage.catalog import AccessDenied, Catalog
from due_diligence_rag.storage.dense_store import DenseVectorStore


@pytest.fixture
def hierarchy(tmp_path: Path) -> tuple[Catalog, dict[str, Account]]:
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    catalog.bootstrap("chief", "test-hash", "Senior", 100)
    chief_record = catalog.login_record("chief")
    assert chief_record is not None
    chief = catalog.account_for_login(chief_record["user_id"])
    catalog.create_grade(chief, "Middle", 50)
    catalog.create_grade(chief, "Junior", 0)
    grades = {
        grade["name"]: grade["grade_id"]
        for grade in catalog.admin_grades(chief)
    }
    accounts = {"chief": chief}
    for username, grade in [
        ("middle", "Middle"),
        ("peer", "Middle"),
        ("junior", "Junior"),
    ]:
        catalog.create_user(chief, username, "test-hash", grades[grade], False)
        record = catalog.login_record(username)
        assert record is not None
        actor = catalog.account_for_login(record["user_id"])
        catalog.change_password(actor, actor.user_id, "changed-test-hash")
        accounts[username] = catalog.account_for_login(actor.user_id)
    return catalog, accounts


def submit(
    catalog: Catalog,
    actor: Account,
    tmp_path: Path,
    document_id: str | None = None,
    checksum: str = "first-content",
) -> str:
    return catalog.submit(
        actor,
        document_id=document_id,
        version_id=str(uuid.uuid4()),
        filename="report.pdf",
        sha256=checksum,
        raw_path=tmp_path / "source.pdf",
        submission_token=str(uuid.uuid4()),
    )


def activate(
    catalog: Catalog, actor: Account, version_id: str, tmp_path: Path
) -> None:
    catalog.job_state(version_id, "indexing")
    catalog.activate(actor, version_id, tmp_path / "chunks.jsonl")


def test_grade_matrix_and_equal_grade_sharing(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    for name in ["chief", "middle", "junior"]:
        version = submit(catalog, accounts[name], tmp_path)
        activate(catalog, accounts[name], version, tmp_path)
    assert len(catalog.scope(accounts["chief"])) == 3
    assert len(catalog.scope(accounts["middle"])) == 2
    assert len(catalog.scope(accounts["peer"])) == 2
    assert len(catalog.scope(accounts["junior"])) == 1


def test_guessed_higher_grade_document_is_denied(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    version = submit(catalog, accounts["chief"], tmp_path)
    activate(catalog, accounts["chief"], version, tmp_path)
    document = catalog.documents(accounts["chief"])[0]
    for actor in [accounts["middle"], accounts["junior"]]:
        with pytest.raises(AccessDenied):
            catalog.versions(actor, document["document_id"])
        with pytest.raises(AccessDenied):
            submit(catalog, actor, tmp_path, document["document_id"])
        assert catalog.scope(actor, [document["document_id"]]) == {}


def test_superior_update_keeps_library_grade_and_history(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    first = submit(catalog, accounts["junior"], tmp_path)
    activate(catalog, accounts["junior"], first, tmp_path)
    document = catalog.documents(accounts["junior"])[0]
    second = submit(
        catalog,
        accounts["chief"],
        tmp_path,
        document["document_id"],
        "second-content",
    )
    activate(catalog, accounts["chief"], second, tmp_path)
    updated = catalog.documents(accounts["junior"])[0]
    assert updated["grade_id"] == accounts["junior"].grade_id
    assert updated["active_version_id"] == second
    assert set(catalog.scope(accounts["junior"])) == {second}
    assert (
        len(catalog.versions(accounts["junior"], document["document_id"])) == 2
    )


def test_failed_update_preserves_current_version(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    first = submit(catalog, actor, tmp_path)
    activate(catalog, actor, first, tmp_path)
    document = catalog.documents(actor)[0]
    second = submit(
        catalog, actor, tmp_path, document["document_id"], "second-content"
    )
    catalog.job_state(second, "failed", "Failure")
    assert set(catalog.scope(actor)) == {first}


def test_concurrent_updates_require_explicit_retry(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    first = submit(catalog, actor, tmp_path)
    activate(catalog, actor, first, tmp_path)
    document_id = catalog.documents(actor)[0]["document_id"]
    second = submit(catalog, actor, tmp_path, document_id, "second-content")
    third = submit(
        catalog, accounts["peer"], tmp_path, document_id, "third-content"
    )
    activate(catalog, actor, second, tmp_path)
    with pytest.raises(ValueError, match="Another version"):
        activate(catalog, accounts["peer"], third, tmp_path)
    assert set(catalog.scope(actor)) == {second}
    catalog.job_state(third, "failed")
    catalog.retry(accounts["peer"], third)
    activate(catalog, accounts["peer"], third, tmp_path)
    assert set(catalog.scope(actor)) == {third}


def test_identical_content_has_independent_version_ids(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    first = submit(catalog, accounts["chief"], tmp_path)
    second = submit(catalog, accounts["junior"], tmp_path)
    assert first != second
    activate(catalog, accounts["chief"], first, tmp_path)
    activate(catalog, accounts["junior"], second, tmp_path)
    assert set(catalog.scope(accounts["junior"])) == {second}


def test_disable_and_demotion_revoke_existing_session(hierarchy):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    catalog.update_user(
        accounts["chief"],
        actor.user_id,
        accounts["junior"].grade_id,
        False,
        True,
    )
    with pytest.raises(AccessDenied):
        catalog.documents(actor)
    new_actor = catalog.account_for_login(actor.user_id)
    catalog.update_user(
        accounts["chief"],
        new_actor.user_id,
        new_actor.grade_id,
        False,
        False,
    )
    with pytest.raises(AccessDenied):
        catalog.refresh(new_actor)


def test_admin_permission_is_separate_from_document_grade(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    first = submit(catalog, accounts["chief"], tmp_path)
    activate(catalog, accounts["chief"], first, tmp_path)
    actor = accounts["junior"]
    catalog.update_user(
        accounts["chief"], actor.user_id, actor.grade_id, True, True
    )
    actor = catalog.account_for_login(actor.user_id)
    assert catalog.users(actor)
    assert catalog.documents(actor) == []
    with pytest.raises(AccessDenied):
        catalog.users(accounts["middle"])


def test_reset_requires_password_change_and_last_admin_is_protected(hierarchy):
    catalog, accounts = hierarchy
    chief = accounts["chief"]
    with pytest.raises(ValueError, match="administrator"):
        catalog.update_user(chief, chief.user_id, chief.grade_id, False, True)
    actor = accounts["middle"]
    catalog.change_password(chief, actor.user_id, "reset-hash", reset=True)
    with pytest.raises(AccessDenied):
        catalog.refresh(actor)
    reset_actor = catalog.account_for_login(actor.user_id)
    with pytest.raises(AccessDenied, match="temporary password"):
        catalog.documents(reset_actor)


def test_submission_token_is_idempotent_and_pending_scope_is_empty(
    hierarchy, tmp_path
):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    token = str(uuid.uuid4())
    kwargs = dict(
        document_id=None,
        filename="report.pdf",
        sha256="same-content",
        raw_path=tmp_path / "source.pdf",
        submission_token=token,
    )
    first = catalog.submit(actor, version_id=str(uuid.uuid4()), **kwargs)
    second = catalog.submit(actor, version_id=str(uuid.uuid4()), **kwargs)
    assert first == second
    assert len(catalog.documents(actor)) == 1
    assert catalog.scope(actor) == {}


def test_interrupted_job_is_retryable(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    version_id = submit(catalog, actor, tmp_path)
    assert catalog.claim_job()["version_id"] == version_id
    catalog.recover()
    document = catalog.documents(actor)[0]
    assert (
        catalog.versions(actor, document["document_id"])[0]["state"]
        == "interrupted"
    )
    catalog.retry(actor, version_id)
    assert catalog.claim_job()["version_id"] == version_id


def test_login_rejects_concurrent_password_reset(hierarchy):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    record = catalog.login_record(actor.username)
    assert record is not None
    catalog.change_password(
        accounts["chief"], actor.user_id, "reset-hash", reset=True
    )
    with pytest.raises(AccessDenied):
        catalog.finish_login(
            actor.username, record["password_hash"], record["session_revision"]
        )


def test_unindexed_version_cannot_become_current(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    version_id = submit(catalog, actor, tmp_path)
    with pytest.raises(ValueError, match="indexing"):
        catalog.activate(actor, version_id, tmp_path / "chunks.jsonl")
    assert catalog.scope(actor) == {}


def test_retry_obeys_queue_capacity(hierarchy, tmp_path):
    catalog, accounts = hierarchy
    actor = accounts["middle"]
    version_id = submit(catalog, actor, tmp_path)
    catalog.job_state(version_id, "failed")
    submit(catalog, actor, tmp_path)
    with pytest.raises(ValueError, match="queue is full"):
        catalog.retry(actor, version_id, maximum_pending_jobs=1)


@pytest.fixture
def answer_service(hierarchy, monkeypatch):
    catalog, _ = hierarchy
    service = WorkspaceService.__new__(WorkspaceService)
    service.settings = Settings(_env_file=None)
    service.catalog = catalog
    service._model_lock = threading.RLock()
    model = create_autospec(OllamaAnswerGenerator, instance=True)
    service._answer_generator = model
    embedding = create_autospec(DenseEmbeddingService, instance=True)
    embedding.dimension = 1
    embedding.embed_query.return_value = [0.1]
    store = create_autospec(DenseVectorStore, instance=True)
    store.search.return_value = []
    monkeypatch.setattr(service, "_embedding", lambda: embedding)
    monkeypatch.setattr(service, "_store", lambda dimension: store)
    with ThreadPoolExecutor(max_workers=1) as executor:
        service._io = executor
        yield service, embedding, store, model


def workspace_result(version, text="Revenue was 42."):
    return RetrievalResult(
        chunk_id=f"{version}:chunk:0",
        document_id=version,
        filename="report.pdf",
        score=0.8,
        text=text,
        contextualized_text=text,
        headings=["Revenue"],
        page_numbers=[2],
    )


def test_answer_empty_scope_skips_embeddings_and_generation(
    answer_service, hierarchy
):
    service, embedding, store, model = answer_service
    _, accounts = hierarchy
    result = service.answer(accounts["junior"], "Revenue?", [])
    assert result.status == "insufficient_evidence"
    embedding.embed_query.assert_not_called()
    store.search.assert_not_called()
    model.generate.assert_not_called()


def test_answer_only_receives_authorized_active_evidence(
    answer_service, hierarchy, tmp_path
):
    service, _, store, model = answer_service
    catalog, accounts = hierarchy
    actor = accounts["junior"]
    first = submit(catalog, actor, tmp_path)
    activate(catalog, actor, first, tmp_path)
    document = catalog.documents(actor)[0]["document_id"]
    current = submit(catalog, actor, tmp_path, document, "updated-content")
    activate(catalog, actor, current, tmp_path)
    restricted = submit(catalog, accounts["chief"], tmp_path)
    activate(catalog, accounts["chief"], restricted, tmp_path)
    store.search.return_value = [
        workspace_result(restricted, "Private text."),
        workspace_result(first, "Obsolete text."),
        workspace_result(current),
    ]
    expected = AnswerResult("Revenue was 42. [S1]", "answered", "qwen2.5:3b")
    model.generate.return_value = expected
    assert service.answer(actor, "Revenue?", [document]) is expected
    received = model.generate.call_args.args[1]
    assert len(received) == 1
    assert received[0].version_id == current
    assert received[0].version_number == 2
    assert received[0].document_id == document
    assert received[0].chunk_id == f"{current}:chunk:0"
    assert store.search.call_args.kwargs["document_ids"] == [current]


@pytest.mark.parametrize("model_failure", [False, True])
def test_version_change_during_generation_discards_everything(
    answer_service, hierarchy, tmp_path, model_failure
):
    service, _, store, model = answer_service
    catalog, accounts = hierarchy
    actor = accounts["junior"]
    first = submit(catalog, actor, tmp_path)
    activate(catalog, actor, first, tmp_path)
    document = catalog.documents(actor)[0]["document_id"]
    second = submit(catalog, actor, tmp_path, document, "updated-content")
    store.search.return_value = [workspace_result(first)]

    def generate(query, sources):
        activate(catalog, actor, second, tmp_path)
        if model_failure:
            raise RuntimeError("Inference failed.")
        return AnswerResult("Stale answer.", "answered", "qwen2.5:3b")

    model.generate.side_effect = generate
    with pytest.raises(ValueError, match="Current documents changed"):
        service.answer(actor, "Revenue?")


def test_account_revoked_during_generation_cannot_receive_answer(
    answer_service, hierarchy, tmp_path
):
    service, _, store, model = answer_service
    catalog, accounts = hierarchy
    actor = accounts["junior"]
    version = submit(catalog, actor, tmp_path)
    activate(catalog, actor, version, tmp_path)
    store.search.return_value = [workspace_result(version)]

    def generate(query, sources):
        catalog.update_user(
            accounts["chief"], actor.user_id, actor.grade_id, False, False
        )
        return AnswerResult("Private answer.", "answered", "qwen2.5:3b")

    model.generate.side_effect = generate
    with pytest.raises(AccessDenied):
        service.answer(actor, "Revenue?")


def test_generation_holds_the_shared_ingestion_model_lock(
    answer_service, hierarchy, tmp_path
):
    service, _, store, model = answer_service
    catalog, accounts = hierarchy
    actor = accounts["junior"]
    version = submit(catalog, actor, tmp_path)
    activate(catalog, actor, version, tmp_path)
    store.search.return_value = [workspace_result(version)]

    def probe_lock():
        acquired = service._model_lock.acquire(blocking=False)
        if acquired:
            service._model_lock.release()
        return acquired

    def generate(query, sources):
        with ThreadPoolExecutor(max_workers=1) as other_thread:
            assert not other_thread.submit(probe_lock).result(timeout=5)
        return AnswerResult("Revenue was 42. [S1]", "answered", "qwen2.5:3b")

    model.generate.side_effect = generate
    assert service.answer(actor, "Revenue?").status == "answered"
