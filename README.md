# Due Diligence RAG

Desktop Streamlit workspace for uploading PDFs, retaining document versions,
and retrieving relevant source passages. It does not generate AI answers.
The existing Typer ingestion/index/retrieval CLI remains available.

## Install

Run these commands from the project root on the approved internal server:

```powershell
uv sync --python 3.12
Copy-Item .env.example .env
```

Set `RAG_UI_WORKSPACE_ROOT` in `.env` to an absolute, private local-disk path
before creating accounts. The default is `data/workspace`, resolved from the
launch directory. All app processes must use the same configured root.
Keep `.env`, the catalog, raw PDFs, and parsed artifacts outside source control.

## First Administrator

Create the initial account from the server console; the password is prompted
securely and is never supplied as a command-line argument:

```powershell
uv run python -m due_diligence_rag.ui.auth --username admin --grade "Senior" --seniority 100
```

The grade name and seniority are examples, not predefined business roles.
Larger seniority numbers are higher grades. Initial setup refuses to run again
once accounts exist. In Administration, add the actual grades, create accounts,
and assign their grades. Grade names and seniority values must be unique.
Existing grade order and document library assignments cannot be edited.

Passwords must have at least 12 characters and at most 72 UTF-8 bytes, the
bcrypt input limit. The approved `streamlit-authenticator` package supplies
bcrypt hashing/verification; Streamlit forms and server-side session state
provide the login UI. No credential dictionaries are globally cached, no
plaintext passwords are persisted, and no persistent login cookies are used.

Administrators set temporary passwords and deliver them through an approved
secure internal channel. Users must change them before accessing documents.
Password resets, grade changes, account disabling, and admin-right changes
invalidate existing sessions on their next interaction. Five failed attempts
lock an account's password login for 15 minutes, persistently across sessions.
Sessions expire after 30 minutes of inactivity or 8 hours total by default.

## Launch

```powershell
uv run streamlit run src/due_diligence_rag/ui/app.py
```

Open `http://127.0.0.1:8501` on the server. Streamlit is configured headless, so
it does not launch a browser. If the port is occupied, append
`--server.port 8502` and use the corresponding URL.

For internal team access, put the loopback-bound app behind an approved HTTPS
reverse proxy with WebSocket support, restrict access to the internal network,
and provision filesystem permissions for the server operator only. Do not
disable XSRF/CORS protection or expose the raw data directories as static files.
Proxy provisioning, certificates, and firewall changes are separate deployment
actions and are not performed by this implementation.

## Document Access

Each grade has one organization-wide shared library. Users can read, search,
and update documents in their own grade and every lower grade, but cannot
access higher-grade documents. New uploads enter the uploader's own library.
Updating a document retains its original library, even when a superior uploads
the new version. Changing a user's grade never moves their existing documents.
Administrator permission is independent of grade and does not bypass document
visibility. Account-management actions require administrator permission.

The Workspace displays Documents and Questions side by side for desktop
browsers. Select a document row to add a version or inspect history. Processing
states refresh automatically. Questions search all accessible current documents
or an explicit selected subset and display up to five passages with filenames,
version numbers, headings, and page references where the parser provides them.
Similarity is not presented as confidence. The semantic retriever may return
weak matches; users must inspect the passages rather than treating them as an
answer or a completeness guarantee.

Only nonempty, signature-valid PDFs within the configured size limit are
accepted. `RAG_MAXIMUM_PDF_SIZE_MB` controls backend validation;
`.streamlit/config.toml` sets the browser ingress ceiling to 100 MB. Raising
that limit requires coordinating both settings and reviewing server capacity.
Actual PDF parsing can still fail; a signature alone is not proof of validity.

## Versions and Processing

Logical documents and versions have independent UUIDs. Checksums identify
content, not ownership. Identical PDFs in different libraries do not overwrite
each other's vectors, filenames, or parsing artifacts. Re-uploading the active
PDF to the same logical document is rejected as a no-op.

One background ingestion worker processes a durable bounded job queue. GPU
models are initialized lazily and shared behind a lock; searches may wait
while ingestion uses the GPU. Qdrant has a dedicated owner thread. Only one
app process may own a workspace root; an OS-level lock rejects duplicates.
Do not scale this deployment by adding Streamlit workers or sharing SQLite on
network filesystems. Horizontal scaling requires a separately approved design.

The existing Docling parser uses CUDA/EasyOCR, and embeddings default to CUDA.
Use a compatible GPU/driver/PyTorch environment and provide model-cache storage.
Changing `RAG_EMBEDDING_DEVICE` alone does not make PDF OCR CPU-compatible.
Models may be downloaded from their upstream repositories when first used;
pre-provision approved local model caches where network access is restricted.

A new version becomes current only after parsing, chunking, and indexing
succeed. Failed/partial versions never enter normal search, and the previous
current version remains active. Jobs interrupted by a restart become retryable.
Simultaneous updates compare the expected current version: a stale update fails
instead of silently replacing a newer one. Authorized users can retry failures
from history. Historic versions remain stored and inspectable but are excluded
from normal search. There is no restore, deletion, or historical search action.

Search authorization is applied inside the Qdrant query, before ranking and
limiting. Empty scopes return no results; results are checked again against
current authorization. Cached evidence is per session and cleared when current
versions change. Already-delivered browser content cannot be retroactively
erased following a permission change.

## Storage and Recovery

The workspace root contains `catalog.sqlite3`, `raw/`, `parsed/`, `vectors/`,
`embedding.json`, and `workspace.lock`. Existing CLI data under `data/raw`,
`data/parsed`, and `data/qdrant` is not imported, exposed, or modified by the UI.
Legacy points need an explicitly approved grade/version migration before use.
The workspace rejects embedding model/dimension changes against an existing
index; use a separately approved migration or a fresh workspace root instead.

Back up the entire workspace with the process stopped, including historic raw
files, parsed artifacts, vectors, and the SQLite WAL if present. Protect backups
as sensitive document/account data and test recovery on the approved server.
Keep an operator-managed backup schedule: version retention grows disk usage.
The service records activation in SQLite after Qdrant succeeds; it does not
claim atomic transactions across those two stores. Staged orphan vectors remain
unsearchable because only catalog-authorized active version IDs are queried.

Errors shown to users omit server paths and internal exception details. Detailed
server logs are operator-only and may include document identifiers and paths;
do not publish them or log document text/passwords. Maintain at least one active
administrator. Resetting a forgotten admin password requires another admin or
an approved operational recovery procedure, not a public reset endpoint.

## Verification

Regression coverage is in `tests/test_workspace.py` and
`tests/test_dense_retriever.py`. Run only in an approved test environment:

```powershell
uv run pytest tests/test_workspace.py tests/test_dense_retriever.py
```

Coverage targets grade access, equal-grade sharing, superior updates, guessed
IDs, version isolation, failed/concurrent updates, recovery, session revocation,
separate admin rights, empty search scopes, and pre-ranking filters.
Before deployment, also validate real CUDA parsing/indexing, multiple concurrent
browser sessions, desktop layouts, HTTPS, secrets, storage permissions, and
backup/recovery. Static checks alone do not certify those runtime behaviors.

No mobile design, AI-generated answers, public signup, email delivery, MFA,
document deletion/restore, external sharing, or automatic CLI-data migration is
included. These require separate approval.
