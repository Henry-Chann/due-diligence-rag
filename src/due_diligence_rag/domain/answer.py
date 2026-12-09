from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from due_diligence_rag.domain.document import RetrievalResult
from due_diligence_rag.domain.workspace import Evidence


@dataclass(frozen=True)
class AnswerSource:
    chunk_id: str
    filename: str
    text: str
    contextualized_text: str
    headings: tuple[str, ...]
    page_numbers: tuple[int, ...]
    document_id: str
    version_id: str | None = None
    version_number: int | None = None

    @classmethod
    def from_passage(
        cls, passage: Evidence | RetrievalResult
    ) -> "AnswerSource":
        return cls(
            chunk_id=passage.chunk_id,
            filename=passage.filename,
            text=passage.text,
            contextualized_text=passage.contextualized_text,
            headings=tuple(passage.headings),
            page_numbers=tuple(passage.page_numbers),
            document_id=passage.document_id,
            version_id=(
                passage.version_id if isinstance(passage, Evidence) else None
            ),
            version_number=(
                passage.version_number
                if isinstance(passage, Evidence)
                else None
            ),
        )


@dataclass(frozen=True)
class SourceExcerpt:
    source_id: str
    source: AnswerSource
    text: str


@dataclass(frozen=True)
class AnswerResult:
    text: str
    status: Literal["answered", "insufficient_evidence", "unavailable"]
    model: str
    sources: tuple[AnswerSource, ...] = ()
    excerpts: tuple[SourceExcerpt, ...] = ()
    citations: tuple[str, ...] = ()
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str = Field(min_length=1, max_length=12000)
    insufficient_evidence: bool
    citations: list[str] = Field(max_length=10)
