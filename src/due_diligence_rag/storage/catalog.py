import sqlite3
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from due_diligence_rag.domain.workspace import Account

Record = dict[str, Any]


class AccessDenied(PermissionError):
    pass


class Catalog:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            schema_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]
            if schema_version not in {0, 1}:
                raise ValueError("Unsupported workspace catalog version.")
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS grades (
                    grade_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    seniority INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    grade_id TEXT NOT NULL REFERENCES grades,
                    is_admin INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    session_revision INTEGER NOT NULL DEFAULT 0,
                    must_change_password INTEGER NOT NULL DEFAULT 1,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    grade_id TEXT NOT NULL REFERENCES grades,
                    active_version_id TEXT REFERENCES document_versions,
                    created_by TEXT NOT NULL REFERENCES users,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_versions (
                    version_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents,
                    version_number INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    uploaded_by TEXT NOT NULL REFERENCES users,
                    created_at REAL NOT NULL,
                    raw_path TEXT NOT NULL,
                    chunks_path TEXT,
                    state TEXT NOT NULL DEFAULT 'queued',
                    error_message TEXT,
                    expected_active_id TEXT,
                    UNIQUE(document_id, version_number)
                );
                CREATE TABLE IF NOT EXISTS processing_jobs (
                    job_id TEXT PRIMARY KEY,
                    version_id TEXT NOT NULL UNIQUE
                        REFERENCES document_versions,
                    submitted_by TEXT NOT NULL REFERENCES users,
                    session_revision INTEGER NOT NULL,
                    submission_token TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL DEFAULT 'queued'
                );
                CREATE INDEX IF NOT EXISTS versions_document
                    ON document_versions(document_id);
                PRAGMA user_version=1;
                """
            )

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _account(
        self, connection: sqlite3.Connection, user_id: str
    ) -> Account:
        row = connection.execute(
            "SELECT u.*, g.seniority FROM users u JOIN grades g "
            "ON u.grade_id=g.grade_id WHERE user_id=? AND is_active=1",
            (user_id,),
        ).fetchone()
        if row is None:
            raise AccessDenied("Sign in again to continue.")
        return Account(
            user_id=row["user_id"],
            username=row["username"],
            grade_id=row["grade_id"],
            seniority=row["seniority"],
            is_admin=bool(row["is_admin"]),
            session_revision=row["session_revision"],
            must_change_password=bool(row["must_change_password"]),
        )

    def _require(
        self,
        connection: sqlite3.Connection,
        actor: Account,
        *,
        admin: bool = False,
        allow_password_change: bool = False,
    ) -> Account:
        current = self._account(connection, actor.user_id)
        if current.session_revision != actor.session_revision:
            raise AccessDenied("Sign in again to continue.")
        if current.must_change_password and not allow_password_change:
            raise AccessDenied("Change your temporary password first.")
        if admin and not current.is_admin:
            raise AccessDenied("Administrator access is required.")
        return current

    def refresh(self, actor: Account) -> Account:
        with self.connection() as connection:
            return self._require(connection, actor, allow_password_change=True)

    # Retrieves an active user by normalized username.
    def login_record(self, username: str) -> Record | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE username=? AND is_active=1",
                (username.strip().lower(),),
            ).fetchone()
            return dict(row) if row is not None else None

    def account_for_login(self, user_id: str) -> Account:
        with self.connection() as connection:
            return self._account(connection, user_id)

    # Verifies that the account is active, not locked, and still has the expected password hash and session revision.
    def finish_login(
        self, username: str, password_hash: str, session_revision: int
    ) -> Account:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM users WHERE username=? AND is_active=1",
                (username.strip().lower(),),
            ).fetchone()
            if (
                row is None
                or row["locked_until"] > time.time()
                or row["password_hash"] != password_hash
                or row["session_revision"] != session_revision
            ):
                raise AccessDenied("Sign-in failed. Try again.")
            return self._account(connection, row["user_id"])
        
    # Tracks failed attempts. After five failed attempts, the account is locked for 900 seconds, which is 15 minutes.
    def record_login(self, username: str, success: bool) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT failed_attempts, locked_until FROM users "
                "WHERE username=?",
                (username.strip().lower(),),
            ).fetchone()
            if row is None or row["locked_until"] > time.time():
                return
            attempts = 0 if success else row["failed_attempts"] + 1
            locked_until = time.time() + 900 if attempts >= 5 else 0
            connection.execute(
                "UPDATE users SET failed_attempts=?, locked_until=? "
                "WHERE username=?",
                (
                    0 if attempts >= 5 else attempts,
                    locked_until,
                    username.strip().lower(),
                ),
            )

    def grades(self, actor: Account) -> list[Record]:
        with self.connection() as connection:
            current = self._require(connection, actor)
            rows = connection.execute(
                "SELECT * FROM grades WHERE seniority<=? "
                "ORDER BY seniority DESC",
                (current.seniority,),
            ).fetchall()
            return [dict(row) for row in rows]

    def admin_grades(self, actor: Account) -> list[Record]:
        with self.connection() as connection:
            self._require(connection, actor, admin=True)
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM grades ORDER BY seniority DESC"
                )
            ]

    def create_grade(self, actor: Account, name: str, seniority: int) -> None:
        if not name.strip() or len(name.strip()) > 80:
            raise ValueError("Enter a grade name of 1 to 80 characters.")
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require(connection, actor, admin=True)
            connection.execute(
                "INSERT INTO grades VALUES (?, ?, ?)",
                (str(uuid.uuid4()), name.strip(), seniority),
            )

    def bootstrap(
        self,
        username: str,
        password_hash: str,
        grade_name: str,
        seniority: int,
    ) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM users").fetchone():
                raise ValueError("Initial administrator already exists.")
            grade_id = str(uuid.uuid4())
            connection.execute(
                "INSERT INTO grades VALUES (?, ?, ?)",
                (grade_id, grade_name.strip(), seniority),
            )
            connection.execute(
                "INSERT INTO users (user_id, username, password_hash, "
                "grade_id, is_admin, must_change_password) "
                "VALUES (?, ?, ?, ?, 1, 0)",
                (
                    str(uuid.uuid4()),
                    username.strip().lower(),
                    password_hash,
                    grade_id,
                ),
            )

    def users(self, actor: Account) -> list[Record]:
        with self.connection() as connection:
            self._require(connection, actor, admin=True)
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT user_id, username, grade_id, is_admin, "
                    "is_active FROM users ORDER BY username"
                )
            ]

    def create_user(
        self,
        actor: Account,
        username: str,
        password_hash: str,
        grade_id: str,
        is_admin: bool,
    ) -> None:
        username = username.strip().lower()
        if not username or len(username) > 80:
            raise ValueError("Enter a username of 1 to 80 characters.")
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require(connection, actor, admin=True)
            connection.execute(
                "INSERT INTO users (user_id, username, password_hash, "
                "grade_id, is_admin) VALUES (?, ?, ?, ?, ?)",
                (
                    str(uuid.uuid4()),
                    username,
                    password_hash,
                    grade_id,
                    int(is_admin),
                ),
            )

    def update_user(
        self,
        actor: Account,
        user_id: str,
        grade_id: str,
        is_admin: bool,
        is_active: bool,
    ) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require(connection, actor, admin=True)
            target = connection.execute(
                "SELECT * FROM users WHERE user_id=?", (user_id,)
            ).fetchone()
            if target is None:
                raise ValueError("Account not found.")
            admins = connection.execute(
                "SELECT COUNT(*) FROM users WHERE is_admin=1 AND is_active=1"
            ).fetchone()[0]
            if (
                target["is_admin"]
                and target["is_active"]
                and not (is_admin and is_active)
                and admins <= 1
            ):
                raise ValueError("Keep at least one active administrator.")
            connection.execute(
                "UPDATE users SET grade_id=?, is_admin=?, is_active=?, "
                "session_revision=session_revision+1 WHERE user_id=?",
                (grade_id, int(is_admin), int(is_active), user_id),
            )

    def change_password(
        self,
        actor: Account,
        user_id: str,
        password_hash: str,
        *,
        reset: bool = False,
    ) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._require(
                connection,
                actor,
                admin=reset,
                allow_password_change=not reset,
            )
            if not reset and user_id != current.user_id:
                raise AccessDenied("Cannot change another user's password.")
            connection.execute(
                "UPDATE users SET password_hash=?, must_change_password=?, "
                "session_revision=session_revision+1, failed_attempts=0, "
                "locked_until=0 WHERE user_id=?",
                (password_hash, int(reset), user_id),
            )

    def _document(
        self,
        connection: sqlite3.Connection,
        actor: Account,
        document_id: str,
    ) -> sqlite3.Row:
        current = self._require(connection, actor)
        row = connection.execute(
            "SELECT d.*, g.name AS grade_name FROM documents d "
            "JOIN grades g ON d.grade_id=g.grade_id "
            "WHERE document_id=? AND g.seniority<=?",
            (document_id, current.seniority),
        ).fetchone()
        if row is None:
            raise AccessDenied("Document is unavailable.")
        return row

    def documents(self, actor: Account) -> list[Record]:
        with self.connection() as connection:
            current = self._require(connection, actor)
            rows = connection.execute(
                "SELECT d.*, g.name AS grade_name, "
                "v.version_number AS current_version, "
                "(SELECT state FROM document_versions newest "
                "WHERE newest.document_id=d.document_id "
                "ORDER BY version_number DESC LIMIT 1) AS latest_state "
                "FROM documents d JOIN grades g ON d.grade_id=g.grade_id "
                "LEFT JOIN document_versions v "
                "ON d.active_version_id=v.version_id "
                "WHERE g.seniority<=? ORDER BY d.updated_at DESC",
                (current.seniority,),
            ).fetchall()
            return [dict(row) for row in rows]

    def versions(self, actor: Account, document_id: str) -> list[Record]:
        with self.connection() as connection:
            self._document(connection, actor, document_id)
            rows = connection.execute(
                "SELECT v.*, u.username AS uploader FROM document_versions "
                "v JOIN users u ON v.uploaded_by=u.user_id "
                "WHERE document_id=? ORDER BY version_number DESC",
                (document_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def scope(
        self, actor: Account, document_ids: Sequence[str] | None = None
    ) -> dict[str, Record]:
        documents = self.documents(actor)
        selected = set(document_ids) if document_ids is not None else None
        return {
            document["active_version_id"]: document
            for document in documents
            if document["active_version_id"] is not None
            and (selected is None or document["document_id"] in selected)
        }

    def submit(
        self,
        actor: Account,
        *,
        document_id: str | None,
        version_id: str,
        filename: str,
        sha256: str,
        raw_path: Path,
        submission_token: str,
        maximum_pending_jobs: int = 20,
    ) -> str:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._require(connection, actor)
            existing = connection.execute(
                "SELECT j.*, v.document_id FROM processing_jobs j "
                "JOIN document_versions v ON j.version_id=v.version_id "
                "WHERE submission_token=?",
                (submission_token,),
            ).fetchone()
            if existing:
                self._document(connection, actor, existing["document_id"])
                if existing["submitted_by"] != actor.user_id:
                    raise AccessDenied("Submission is unavailable.")
                return existing["version_id"]
            pending = connection.execute(
                "SELECT COUNT(*) FROM processing_jobs "
                "WHERE state IN ('queued', 'running')"
            ).fetchone()[0]
            if pending >= maximum_pending_jobs:
                raise ValueError("Processing queue is full. Try again later.")
            expected_active_id = None
            number = 1
            if document_id is not None:
                document = self._document(connection, actor, document_id)
                expected_active_id = document["active_version_id"]
                if expected_active_id:
                    active = connection.execute(
                        "SELECT sha256 FROM document_versions "
                        "WHERE version_id=?",
                        (expected_active_id,),
                    ).fetchone()
                    if active["sha256"] == sha256:
                        raise ValueError("This is already the current PDF.")
                number = connection.execute(
                    "SELECT COALESCE(MAX(version_number), 0)+1 "
                    "FROM document_versions WHERE document_id=?",
                    (document_id,),
                ).fetchone()[0]
            else:
                document_id = str(uuid.uuid4())
                connection.execute(
                    "INSERT INTO documents VALUES (?, ?, ?, NULL, ?, ?)",
                    (
                        document_id,
                        filename,
                        current.grade_id,
                        actor.user_id,
                        time.time(),
                    ),
                )
            connection.execute(
                "INSERT INTO document_versions (version_id, document_id, "
                "version_number, filename, sha256, uploaded_by, created_at, "
                "raw_path, expected_active_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    version_id,
                    document_id,
                    number,
                    filename,
                    sha256,
                    actor.user_id,
                    time.time(),
                    str(raw_path),
                    expected_active_id,
                ),
            )
            connection.execute(
                "INSERT INTO processing_jobs (job_id, version_id, "
                "submitted_by, session_revision, submission_token) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(uuid.uuid4()),
                    version_id,
                    actor.user_id,
                    actor.session_revision,
                    submission_token,
                ),
            )
            return version_id

    def claim_job(self) -> Record | None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT v.*, j.submitted_by, j.session_revision "
                "FROM processing_jobs j JOIN document_versions v "
                "ON j.version_id=v.version_id WHERE j.state='queued' "
                "ORDER BY v.created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE processing_jobs SET state='running' "
                "WHERE version_id=?",
                (row["version_id"],),
            )
            return dict(row)

    def job_state(
        self,
        version_id: str,
        state: str,
        error_message: str | None = None,
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE document_versions SET state=?, error_message=? "
                "WHERE version_id=?",
                (state, error_message, version_id),
            )
            if state in {"failed", "interrupted"}:
                connection.execute(
                    "UPDATE processing_jobs SET state=? WHERE version_id=?",
                    (state, version_id),
                )

    def activate(
        self, actor: Account, version_id: str, chunks_path: Path
    ) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require(connection, actor)
            version = connection.execute(
                "SELECT * FROM document_versions WHERE version_id=?",
                (version_id,),
            ).fetchone()
            if version is None:
                raise ValueError("Version is unavailable.")
            if version["state"] != "indexing":
                raise ValueError("Version has not reached indexing.")
            document = self._document(
                connection, actor, version["document_id"]
            )
            if document["active_version_id"] != version["expected_active_id"]:
                raise ValueError("Another version became current. Retry.")
            connection.execute(
                "UPDATE documents SET active_version_id=?, updated_at=? "
                "WHERE document_id=?",
                (version_id, time.time(), version["document_id"]),
            )
            connection.execute(
                "UPDATE document_versions SET state='ready', "
                "chunks_path=?, error_message=NULL WHERE version_id=?",
                (str(chunks_path), version_id),
            )
            connection.execute(
                "UPDATE processing_jobs SET state='ready' WHERE version_id=?",
                (version_id,),
            )

    def recover(self) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE document_versions SET state='interrupted', "
                "error_message='Processing was interrupted. Retry.' "
                "WHERE version_id IN (SELECT version_id FROM "
                "processing_jobs WHERE state='running')"
            )
            connection.execute(
                "UPDATE processing_jobs SET state='interrupted' "
                "WHERE state='running'"
            )

    def retry(
        self,
        actor: Account,
        version_id: str,
        maximum_pending_jobs: int = 20,
    ) -> None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute(
                "SELECT * FROM document_versions WHERE version_id=?",
                (version_id,),
            ).fetchone()
            if version is None:
                raise AccessDenied("Version is unavailable.")
            document = self._document(
                connection, actor, version["document_id"]
            )
            if version["state"] not in {"failed", "interrupted"}:
                raise ValueError("Only failed versions can be retried.")
            pending = connection.execute(
                "SELECT COUNT(*) FROM processing_jobs "
                "WHERE state IN ('queued', 'running')"
            ).fetchone()[0]
            if pending >= maximum_pending_jobs:
                raise ValueError("Processing queue is full. Try again later.")
            connection.execute(
                "UPDATE document_versions SET state='queued', "
                "error_message=NULL, expected_active_id=? "
                "WHERE version_id=?",
                (document["active_version_id"], version_id),
            )
            connection.execute(
                "UPDATE processing_jobs SET state='queued', "
                "submitted_by=?, session_revision=? WHERE version_id=?",
                (actor.user_id, actor.session_revision, version_id),
            )
