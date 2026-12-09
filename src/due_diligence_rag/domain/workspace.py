from dataclasses import dataclass


@dataclass(frozen=True)
class Account:
    user_id: str
    username: str
    grade_id: str
    seniority: int
    is_admin: bool
    session_revision: int
    must_change_password: bool


@dataclass(frozen=True)
class Evidence:
    document_id: str
    version_id: str
    version_number: int
    filename: str
    text: str
    contextualized_text: str
    headings: list[str]
    page_numbers: list[int]
    chunk_id: str = ""
