CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title text NOT NULL,
    source_type text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    section_heading text,
    page_number integer CHECK (page_number > 0),
    content text NOT NULL,
    char_start integer NOT NULL CHECK (char_start >= 0),
    char_end integer NOT NULL CHECK (char_end > char_start),
    embedding vector(768) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);
-- Additive migration: retain the original generated column and index for existing users.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS context_prefix text;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS context_search_vector tsvector
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(context_prefix || E'\n\n', '') || content)) STORED;
CREATE INDEX IF NOT EXISTS chunks_context_search_vector_gin ON chunks USING gin (context_search_vector);
CREATE INDEX IF NOT EXISTS chunks_search_vector_gin ON chunks USING gin (search_vector);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);

-- Session-owned uploads are temporary; legacy NULL-session documents remain shared.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS session_id TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS is_sample BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS documents_session_hash_idx ON documents (session_id, content_hash);
CREATE INDEX IF NOT EXISTS documents_expires_idx ON documents (expires_at);
-- Transactional fallback ensures cache versions survive Redis outages and evictions.
CREATE TABLE IF NOT EXISTS document_cache_epochs (
    scope text PRIMARY KEY,
    epoch bigint NOT NULL DEFAULT 0,
    updated_at timestamptz NOT NULL DEFAULT now()
);
