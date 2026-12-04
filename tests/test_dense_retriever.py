from types import SimpleNamespace
from unittest.mock import create_autospec

from qdrant_client import QdrantClient

from due_diligence_rag.embeddings.dense import DenseEmbeddingService
from due_diligence_rag.retrieval.dense_retriever import DenseRetriever
from due_diligence_rag.storage.dense_store import DenseVectorStore


def test_empty_document_scope_does_not_call_qdrant():
    client = create_autospec(QdrantClient, instance=True)
    store = DenseVectorStore(
        client=client, collection_name="test", vector_dimension=1
    )
    assert store.search(query_embedding=[0.1], limit=5, document_ids=[]) == []
    client.query_points.assert_not_called()


def test_document_filter_is_applied_in_qdrant_query():
    client = create_autospec(QdrantClient, instance=True)
    client.query_points.return_value = SimpleNamespace(points=[])
    store = DenseVectorStore(
        client=client, collection_name="test", vector_dimension=1
    )
    store.search(query_embedding=[0.1], limit=5, document_ids=["version-1"])
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["limit"] == 5
    condition = kwargs["query_filter"].must[0]
    assert condition.key == "document_id"
    assert condition.match.any == ["version-1"]


def test_legacy_search_remains_unfiltered():
    client = create_autospec(QdrantClient, instance=True)
    client.query_points.return_value = SimpleNamespace(points=[])
    store = DenseVectorStore(
        client=client, collection_name="test", vector_dimension=1
    )
    store.search(query_embedding=[0.1], limit=5)
    assert client.query_points.call_args.kwargs["query_filter"] is None


def test_retriever_forwards_scope_and_skips_empty_scope():
    embedding = create_autospec(DenseEmbeddingService, instance=True)
    store = create_autospec(DenseVectorStore, instance=True)
    embedding.embed_query.return_value = [0.1]
    store.search.return_value = []
    retriever = DenseRetriever(embedding_service=embedding, vector_store=store)
    assert retriever.retrieve("question", document_ids=[]) == []
    embedding.embed_query.assert_not_called()
    store.search.assert_not_called()
    assert retriever.retrieve("question", document_ids=["version-1"]) == []
    store.search.assert_called_once_with(
        query_embedding=[0.1], limit=5, document_ids=["version-1"]
    )
