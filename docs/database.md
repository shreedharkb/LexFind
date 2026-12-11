# Database Schema & Data Models

LexFind utilizes a dual-database persistence layer: **PostgreSQL** (with the `pgvector` extension) for relational data, session management, and private document storage, and **Qdrant** for the massive, read-heavy pre-indexed legal corpus.

---

## 1. Relational Schema (PostgreSQL)

The primary datastore is PostgreSQL. We use SQLAlchemy as the ORM. The domain model revolves around user accounts, active assistant sessions, message histories, and private document processing.

### Core Tables

#### `users`
Represents an authenticated user.
- **id**: UUID (Primary Key)
- **email**: String (Unique)
- **hashed_password**: String
- **role**: String (e.g., 'user', 'admin')
- *Relationships*: Owns `assistant_sessions` and uploaded `documents`.

#### `assistant_sessions`
A ChatGPT-style conversational thread.
- **id**: UUID (Primary Key)
- **user_id**: UUID (Foreign Key)
- **title**: String
- *Relationships*: Contains ordered `messages`. Can link to multiple `documents` via `session_documents`.

#### `messages`
A single turn in the conversation (persists the chat history for the LangGraph state).
- **id**: UUID (Primary Key)
- **session_id**: UUID (Foreign Key)
- **role**: Enum (`user`, `assistant`, `system`)
- **message_type**: Enum (`text`, `summary_card`, `event_card`, `legal_notice_card`)
- **content**: Text
- **citations**: JSON (Array of objects containing doc_name, page_number, excerpt)

---

### Document Processing & Vector Storage (pgvector)

LexFind allows users to upload their own PDFs. To ensure complete privacy and strict data isolation, uploaded documents are chunked and embedded directly into **PostgreSQL using `pgvector`**, keeping them completely separate from the public Qdrant corpus.

#### `documents`
Tracks a PDF resource. This table manages the async ingestion pipeline state.
- **id**: UUID (Primary Key)
- **owner_id**: UUID (Foreign Key, Nullable for public docs)
- **source_type**: Enum (`uploaded`, `legal_case`)
- **file_hash**: String (SHA-256 for per-owner deduplication via `uq_documents_owner_file_hash`)
- **status**: Enum (`uploaded`, `processing`, `ready`, `failed`)
- **blob_path**: String (Azure/Local file path)

#### `session_documents` (Join Table)
Many-to-many link between sessions and documents, allowing a user to query specific subsets of their uploaded files in a single chat.

#### `document_chunks`
Extracted text segments mapped sequentially.
- **document_id**: UUID (Foreign Key)
- **page_number**: Integer
- **chunk_index**: Integer
- **chunk_text**: Text

#### `document_embeddings`
The `pgvector` table for semantic search on user uploads.
- **chunk_id**: UUID (Foreign Key)
- **document_id**: UUID (Foreign Key - denormalized for fast B-tree filtering)
- **embedding**: Vector(768)
- *Index & Query Strategy:* Indexed by a B-tree on `document_id` (`ix_document_embeddings_document_id`), not an HNSW or IVFFlat index. Queries filter `WHERE document_id = :doc_id` first and run an exact cosine distance scan (`<=>`) over that single document's chunks. Because a single uploaded PDF typically holds tens to a few hundred chunks, an exact per-document scan is fast and avoids the recall loss of post-filtered global HNSW searches.

#### `legal_documents` & `legal_chunks`
Authoritative PostgreSQL tables for the pre-indexed corpus (isolated from user uploads; added in migrations `0003` and `0004`):
- `legal_documents`: Case metadata (`title`, `petitioner`, `respondent`, `court`, `state`, `year`, `date_of_judgment`, `judges`, `citation`, `acts_referred`, `case_type`, `page_count`, `quality_flag`, `chunk_strategy`, `qdrant_synced`).
- `legal_chunks`: Full corpus chunk text (`chunk_index`, `chunk_text`, `section_type`, `chunk_strategy`, `page_number`). Qdrant stores the vectors and metadata payload, while `chunk_text` lives here and is hydrated by `chunk_id` at query time.

---

## 2. Global Search Corpus (Qdrant)

While `pgvector` handles private user uploads, **Qdrant** serves the global corpus search. 

### Collection: `legal_corpus_hybrid`
This collection holds **1,162,730 chunk vectors** generated from 46,865 indexed judgments (44,958 tagged Supreme Court). 

- **Dense Vectors (`"dense"`):** 768-dimensional cosine vectors (`sentence-transformers/all-mpnet-base-v2`).
- **Sparse Vectors (`"sparse"`):** BM25 keyword vectors (`Qdrant/bm25` via `fastembed`).
- **Payload (Metadata):** `document_id`, `chunk_id`, `chunk_index`, `section_type`, `filename`, `title`, `petitioner`, `respondent`, `court`, `state`, `year`, `citation`, `case_type` (`chunk_text` is intentionally omitted and fetched from PostgreSQL `legal_chunks`).

*Qdrant performs the Hybrid Reciprocal Rank Fusion (RRF) search, utilizing payload-based pre-filtering (e.g., matching a specific year or court BEFORE performing the vector distance calculation).*
