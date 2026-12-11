export type DocumentItem = { id: number; title: string; source_type: string; chunk_count: number; is_sample?: boolean; session_id?: string | null; expires_at?: string | null };
export type Source = {
  citation: number; chunk_id: number; document_id: number; chunk_index: number;
  document_title: string; source_type: string; section_heading: string | null;
  page_number: number | null; content: string; char_start: number; char_end: number;
  context_prefix?: string | null; similarity?: number | null; rerank_score: number | null; rrf_score?: number | null; ranking_method?: 'rrf' | 'rrf_fallback' | 'cross_encoder' | 'summary'; document_metadata: Record<string, unknown>;
};
export type Telemetry = { latency_ms: number; ttft_ms?: number | null; cache_hit: boolean; retrieval_ms: number; rerank_ms: number; ranking_method?: 'rrf' | 'rrf_fallback' | 'cross_encoder' | 'summary'; route?: 'fact_lookup' | 'doc_summary' | 'comparison'; sub_queries?: string[] | null; rewritten_query?: string | null; refused?: boolean; invalid_citations?: number[] };
export type HistoryItem = { role: 'user' | 'assistant'; content: string };
export type ChatPayload = { query: string; document_ids?: number[]; history?: HistoryItem[] };

export type BenchmarkStrategy = {
  status: 'complete' | 'partial' | 'unavailable'; n: number;
  recall_at_5: number | null; mrr: number | null; citation_precision: number | null;
  refusal_accuracy: number | null; p50_retrieval_ms: number | null; p95_retrieval_ms: number | null;
};
export type BenchmarkData = {
  schema_version: number; status: 'not_run' | 'partial' | 'complete'; timestamp: string | null;
  dataset_size: number | null; total_dataset_size?: number; models?: Record<string, string | number>;
  methodology?: string; strategies?: Record<string, BenchmarkStrategy>;
  scale?: { kind?: string; chunks?: number; queries?: number; dimensions?: number; p50_hybrid_retrieval_ms?: number; p95_hybrid_retrieval_ms?: number; note?: string } | null;
  live?: { total_documents: number | null; total_chunks: number | null; embedding_model: string; chat_model: string; contextual_retrieval_enabled: boolean };
  live_status?: 'ok' | 'unavailable';
};

export type StreamHandlers = { sources: (sources: Source[]) => void; token: (text: string) => void; meta: (meta: Telemetry) => void; error: (message: string) => void };

function headers(apiKey: string): Record<string, string> {
  const result: Record<string, string> = apiKey ? { 'X-API-Key': apiKey } : {};
  if (typeof window !== 'undefined') {
    let id = localStorage.getItem('docmind_session_id');
    if (!id || !/^[A-Za-z0-9_-]{1,64}$/.test(id)) { id = crypto.randomUUID(); localStorage.setItem('docmind_session_id', id); }
    result['X-Session-Id'] = id;
  }
  return result;
}
export class ApiError extends Error { constructor(message: string, public status: number) { super(message); this.name = 'ApiError'; } }
async function assertOk(response: Response) {
  if (response.ok) return;
  if (response.status === 429) {
    const retry = response.headers.get('Retry-After');
    throw new ApiError(`Rate limit reached — ${retry && Number.isFinite(Number(retry)) ? `please retry in ${Math.max(1, Math.ceil(Number(retry) / 60))} minutes` : 'please retry later'}.`, response.status);
  }
  if (response.status === 401) throw new ApiError('Access denied. Check your API key and try again.', response.status);
  let detail = '';
  try { const data = await response.json(); if (typeof data.detail === 'string') detail = data.detail; } catch { /* non-JSON error response */ }
  throw new ApiError(detail || `The server returned an error (${response.status}). Please try again.`, response.status);
}
export async function getDocuments(apiKey: string, signal?: AbortSignal): Promise<DocumentItem[]> {
  const response = await fetch('/api/v1/documents', { headers: headers(apiKey), cache: 'no-store', signal });
  await assertOk(response);
  return (await response.json()).documents;
}
export async function getBenchmarks(apiKey: string, signal?: AbortSignal): Promise<BenchmarkData> {
  const response = await fetch('/api/v1/benchmarks', { headers: headers(apiKey), cache: 'no-store', signal });
  await assertOk(response);
  return response.json();
}
export async function uploadDocument(file: File, apiKey: string): Promise<{ deduplicated?: boolean }> {
  const form = new FormData(); form.append('file', file);
  const response = await fetch('/api/v1/documents/ingest', { method: 'POST', headers: headers(apiKey), body: form });
  await assertOk(response);
  return response.json();
}

export async function deleteDocument(id: number, apiKey: string): Promise<void> {
  const response = await fetch(`/api/v1/documents/${id}`, { method: 'DELETE', headers: headers(apiKey) });
  await assertOk(response);
}

/** Incremental SSE parser, tolerant of arbitrary chunk boundaries and CRLF. */
export async function streamChat(payload: ChatPayload, apiKey: string, handlers: StreamHandlers, signal: AbortSignal): Promise<void> {
  const response = await fetch('/api/v1/chat/stream', {
    method: 'POST', headers: { ...headers(apiKey), 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(payload), signal,
  });
  await assertOk(response);
  if (!response.body) throw new Error('Streaming is not supported by this browser.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sawMeta = false;
  let streamError: string | null = null;
  function dispatch(block: string) {
    let type = 'message';
    const data: string[] = [];
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) type = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
    }
    if (!data.length) return;
    let parsed: Record<string, unknown>;
    try { parsed = JSON.parse(data.join('\n')); } catch { throw new Error('Received an invalid streaming response.'); }
    if (type === 'sources' && Array.isArray(parsed.sources)) handlers.sources(parsed.sources as Source[]);
    else if (type === 'token' && typeof parsed.text === 'string') handlers.token(parsed.text);
    else if (type === 'meta') { sawMeta = true; handlers.meta(parsed as unknown as Telemetry); }
    else if (type === 'error') { streamError = typeof parsed.message === 'string' ? parsed.message : 'Generation failed.'; handlers.error(streamError); }
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      // Normalize CRLF only after the next chunk arrives (a CR may end a chunk).
      buffer = buffer.replace(/\r\n/g, '\n');
      let boundary: number;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) { dispatch(buffer.slice(0, boundary)); buffer = buffer.slice(boundary + 2); }
      if (done) break;
    }
    if (buffer.trim()) dispatch(buffer);
    if (!sawMeta && !streamError) throw new Error('The response ended unexpectedly. Please try again.');
  } finally { reader.releaseLock(); }
}
