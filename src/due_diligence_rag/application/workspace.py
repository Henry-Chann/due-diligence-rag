from __future__ import annotations

import atexit
import hashlib
import json
import logging
import shutil
import sys
import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from due_diligence_rag.config import Settings, WorkspaceSettings
from due_diligence_rag.domain.answer import AnswerResult, AnswerSource
from due_diligence_rag.domain.workspace import Account, Evidence
from due_diligence_rag.generation.service import (
    OllamaAnswerGenerator,
    insufficient_text,
)
from due_diligence_rag.storage.catalog import Catalog

if TYPE_CHECKING:
    from due_diligence_rag.embeddings.dense import DenseEmbeddingService
    from due_diligence_rag.storage.dense_store import DenseVectorStore

logger = logging.getLogger(__name__)


class WorkspaceService:
    def __init__(
        self, settings: Settings, workspace_settings: WorkspaceSettings
    ) -> None:
        self.settings = settings
        self.options = workspace_settings
        self.root = self.options.workspace_root
        self.root.mkdir(parents=True, exist_ok=True)
        self._process_lock = (self.root / "workspace.lock").open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                self._process_lock.seek(0)
                if self._process_lock.read(1) == b"":
                    self._process_lock.write(b"0")
                    self._process_lock.flush()
                self._process_lock.seek(0)
                msvcrt.locking(self._process_lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(
                    self._process_lock.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
        except OSError as error:
            self._process_lock.close()
            raise RuntimeError(
                "This workspace is already open in another process."
            ) from error
        self.catalog = Catalog(self.root / "catalog.sqlite3")
        self.catalog.recover()
        self._embedding_service: DenseEmbeddingService | None = None
        self._vector_store: DenseVectorStore | None = None
        self._converter: Any = None
        self._chunker: Any = None
        self._answer_generator: OllamaAnswerGenerator | None = None
        self._model_lock = threading.RLock()
        self._io = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="workspace-vector"
        )
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._run_jobs, name="workspace-ingestion", daemon=True
        )
        self._worker.start()
        atexit.register(self.close)

    def _embedding(self) -> DenseEmbeddingService:
        if self._embedding_service is None:
            from due_diligence_rag.embeddings.dense import (
                DenseEmbeddingService,
            )

            self._embedding_service = DenseEmbeddingService(
                self.settings.embedding_model_name,
                device=self.settings.embedding_device,
                batch_size=self.settings.embedding_batch_size,
            )
        return self._embedding_service

    def _store(self, dimension: int) -> DenseVectorStore:
        if self._vector_store is None:
            from qdrant_client import QdrantClient

            from due_diligence_rag.storage.dense_store import (
                DenseVectorStore,
            )

            manifest = self.root / "embedding.json"
            expected = {
                "model": self.settings.embedding_model_name,
                "dimension": dimension,
            }
            if manifest.exists():
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                if saved != expected:
                    raise ValueError(
                        "Embedding configuration changed. Use a new "
                        "workspace root rather than mixing indexes."
                    )
            client = QdrantClient(path=str(self.root / "vectors"))
            store = DenseVectorStore(
                client=client,
                collection_name="workspace_versions",
                vector_dimension=dimension,
            )
            try:
                store.ensure_collection()
                if not manifest.exists():
                    manifest.write_text(json.dumps(expected), encoding="utf-8")
            except Exception:
                client.close()
                raise
            self._vector_store = store
        return self._vector_store

    def upload(
        self,
        actor: Account,
        filename: str,
        content: bytes,
        submission_token: str,
        document_id: str | None = None,
    ) -> str:
        self.catalog.refresh(actor)
        # Normalizes the filename, and check its format and its size.
        filename = filename.replace("\\", "/").split("/")[-1]
        filename = "".join(
            character for character in filename if character.isprintable()
        ).strip()
        if not filename or len(filename) > 240:
            raise ValueError("Use a filename of 1 to 240 characters.")
        if Path(filename).suffix.lower() != ".pdf":
            raise ValueError("Only PDF documents are supported.")
        maximum = self.settings.maximum_pdf_size_mb * 1024 * 1024
        if not content or len(content) > maximum:
            raise ValueError(
                f"Choose a nonempty PDF up to "
                f"{self.settings.maximum_pdf_size_mb} MB."
            )
        if not content.startswith(b"%PDF-"):
            raise ValueError("The file does not have a PDF signature.")
        # Generates a version UUID and create the raw PDF directory.
        version_id = str(uuid.uuid4())
        raw_directory = self.root / "raw" / version_id
        raw_directory.mkdir(parents=True)
        raw_path = raw_directory / "source.pdf"
        try:
            # Writes the uploaded PDF content that is in byte form to the raw PDF file and saves it to the raw path.
            # Below calculates the SHA-256 hash of the PDF content for integrity verification.
            raw_path.write_bytes(content)
            stored_id = self.catalog.submit(
                actor,
                document_id=document_id,
                version_id=version_id,
                filename=filename,
                sha256=hashlib.sha256(content).hexdigest(),
                raw_path=raw_path,
                submission_token=submission_token,
                maximum_pending_jobs=self.options.maximum_pending_jobs,
            )
        except Exception:
            shutil.rmtree(raw_directory)
            raise
        if stored_id != version_id:
            shutil.rmtree(raw_directory)
        self._wake.set()
        return stored_id

    def retry(self, actor: Account, version_id: str) -> None:
        self.catalog.retry(
            actor,
            version_id,
            maximum_pending_jobs=self.options.maximum_pending_jobs,
        )
        self._wake.set()
    # A background thread runs below function to continuously claim  the oldest queued jobs from the catalog and then start to process it.
    def _run_jobs(self) -> None:
        while not self._stop.is_set():
            try:
                job = self.catalog.claim_job()
                if job is None:
                    self._wake.wait(timeout=2)
                    self._wake.clear()
                    continue
                #self.process do chunks generation and embedding for the claimed job.
                self._process(job)
            except Exception:
                logger.exception("Workspace job dispatcher failed")
                self._wake.wait(timeout=2)
                self._wake.clear()
                
    # This defines how a PDF is processed.
    def _process(self, job: dict[str, Any]) -> None:
        version_id = job["version_id"]
        try:
            actor = self.catalog.account_for_login(job["submitted_by"])
            if actor.session_revision != job["session_revision"]:
                raise PermissionError("Account changed during processing.")
            self.catalog.versions(actor, job["document_id"])
            self.catalog.job_state(version_id, "validating")
            raw_path = Path(job["raw_path"])
            content_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            if content_hash != job["sha256"]:
                raise ValueError("Stored PDF checksum changed.")
            with self._model_lock:
                # self._ingest processes the raw PDF and generates chunks for later embedding uses.
                chunks_path = self._ingest(version_id, raw_path)
                from due_diligence_rag.ingestion.chunk_loader import (
                    load_chunks,
                )

                chunks = [
                    chunk.model_copy(
                        update={
                            "document_id": version_id,
                            "chunk_id": (
                                f"{version_id}:chunk:{chunk.chunk_index}"
                            ),
                            "filename": job["filename"],
                        }
                    )
                    for chunk in load_chunks(chunks_path)
                ]
                self.catalog.job_state(version_id, "indexing")
                embedding = self._embedding()
                # Embeds the chunks generated above.
                vectors = embedding.embed_documents(
                    [chunk.contextualized_text for chunk in chunks]
                )
                self._io.submit(
                    lambda: self._store(embedding.dimension).upsert_chunks(
                        chunks=chunks, embeddings=vectors
                    )
                ).result()
            self.catalog.activate(actor, version_id, chunks_path)
        except Exception:
            logger.exception("Document version failed: %s", version_id)
            self.catalog.job_state(
                version_id,
                "failed",
                "Processing failed or the document changed. "
                "Your previous version remains current. Retry or "
                "contact the server administrator.",
            )

    def _ingest(self, version_id: str, raw_path: Path) -> Path:
        from due_diligence_rag.ingestion.chunker import (
            DoclingDocumentChunker,
        )
        from due_diligence_rag.ingestion.file_validator import (
            PDFFileValidator,
        )
        from due_diligence_rag.ingestion.parser import DoclingPDFParser
        from due_diligence_rag.ingestion.pipeline import (
            PDFIngestionPipeline,
        )

        self.catalog.job_state(version_id, "parsing / chunking")
        parser = DoclingPDFParser(
            output_directory=self.root / "parsed" / version_id,
            converter=self._converter,
        )
        self._converter = parser.converter
        if self._chunker is None:
            self._chunker = DoclingDocumentChunker(
                embedding_model_name=self.settings.embedding_model_name,
                maximum_chunk_tokens=self.settings.maximum_chunk_tokens,
            )
        parsed = PDFIngestionPipeline(
            validator=PDFFileValidator(self.settings.maximum_pdf_size_mb),
            parser=parser,
            chunker=self._chunker,
        ).ingest(raw_path)
        return parsed.markdown_path.parent / "chunks.jsonl"

    def search(
        self,
        actor: Account,
        query: str,
        document_ids: Sequence[str] | None = None,
    ) -> list[Evidence]:
        if not query.strip() or len(query) > 4000:
            raise ValueError("Enter a question of 1 to 4000 characters.")
        scope = self.catalog.scope(actor, document_ids)
        if not scope:
            return []
        with self._model_lock:
            embedding = self._embedding()
            vector = embedding.embed_query(query)
            results = self._io.submit(
                lambda: self._store(embedding.dimension).search(
                    query_embedding=vector,
                    limit=5,
                    document_ids=list(scope),
                )
            ).result()
        current = self.catalog.scope(actor, document_ids)
        return [
            Evidence(
                chunk_id=result.chunk_id,
                document_id=current[result.document_id]["document_id"],
                version_id=result.document_id,
                version_number=current[result.document_id]["current_version"],
                filename=result.filename,
                text=result.text,
                contextualized_text=result.contextualized_text,
                headings=result.headings,
                page_numbers=result.page_numbers,
            )
            for result in results
            if result.document_id in current
        ]

    def answer(
        self,
        actor: Account,
        query: str,
        document_ids: Sequence[str] | None = None,
    ) -> AnswerResult:
        with self._model_lock:
            evidence = self.search(actor, query, document_ids)
            self._check_answer_scope(actor, evidence, document_ids)
            try:
                if not evidence:
                    return AnswerResult(
                        insufficient_text(query),
                        "insufficient_evidence",
                        self.settings.generation_model_name,
                    )
                if self._answer_generator is None:
                    self._answer_generator = OllamaAnswerGenerator(
                        self.settings
                    )
                return self._answer_generator.generate(
                    query,
                    [AnswerSource.from_passage(item) for item in evidence],
                )
            finally:
                self._check_answer_scope(actor, evidence, document_ids)

    def _check_answer_scope(
        self,
        actor: Account,
        evidence: Sequence[Evidence],
        document_ids: Sequence[str] | None,
    ) -> None:
        current = self.catalog.scope(actor, document_ids)
        if any(
            item.version_id not in current
            or current[item.version_id]["document_id"] != item.document_id
            for item in evidence
        ):
            raise ValueError(
                "Current documents changed. Ask your question again."
            )

    def history_text(
        self, actor: Account, document_id: str, version_id: str
    ) -> list[str]:
        versions = self.catalog.versions(actor, document_id)
        version = next(
            (item for item in versions if item["version_id"] == version_id),
            None,
        )
        if version is None or not version["chunks_path"]:
            return []
        from due_diligence_rag.ingestion.chunk_loader import load_chunks

        chunks = load_chunks(Path(version["chunks_path"]))
        self.catalog.versions(actor, document_id)
        return [chunk.text for chunk in chunks]

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._wake.set()
        self._worker.join()
        if self._vector_store is not None:
            self._io.submit(self._vector_store.client.close).result()
        self._io.shutdown(wait=True)
        self._process_lock.close()
