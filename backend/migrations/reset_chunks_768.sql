-- DESTRUCTIVE: deletes every indexed chunk/embedding. Back up first.
-- Document metadata is retained. Uploaded files must be re-uploaded/re-ingested.
-- Recreating sample documents creates new document rows; old rows remain at zero chunks.
BEGIN;
DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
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
CREATE INDEX chunks_search_vector_gin ON chunks USING gin (search_vector);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_document_id_idx ON chunks (document_id);
COMMIT;
