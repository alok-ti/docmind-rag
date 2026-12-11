'use client';

import { Activity, ChevronDown, FileText, GitMerge, Timer, Zap } from 'lucide-react';
import type { Source, Telemetry } from '../lib/api';

type Props = { sources: Source[]; meta?: Telemetry; open: (source: Source) => void };

function Score({ label, value, max }: { label: string; value: number | null | undefined; max: number }) {
  const exists = typeof value === 'number' && Number.isFinite(value);
  const width = exists && max > 0 ? Math.min(Math.abs(value) / max * 100, 100) : 0;
  return <div className="score-cell"><div className="score-heading"><span>{label}</span><b>{exists ? value.toFixed(3) : '—'}</b></div><div className="score-track"><div style={{ width: `${width}%` }} /></div></div>;
}

export function TelemetryStrip({ meta, sourceCount }: { meta: Telemetry; sourceCount: number }) {
  const fallback = (meta.ranking_method ?? '').startsWith('rrf');
  return <div className="engineering-telemetry" aria-label="Response telemetry">
    <span className="telemetry-badge telemetry-method"><GitMerge size={12} />{meta.ranking_method === 'summary' ? 'Document overview' : meta.ranking_method ? (fallback ? 'RRF Fallback' : 'Cross-Encoder') : 'Hybrid retrieval'}</span>
    {meta.route && <span className="telemetry-badge">{meta.route === 'fact_lookup' ? 'Fact Lookup' : meta.route === 'doc_summary' ? 'Summary' : 'Comparison'}</span>}
    {meta.ttft_ms != null && <span className="telemetry-badge"><Timer size={12} />TTFT: {Math.round(meta.ttft_ms)}ms</span>}
    <span className="telemetry-badge">Retrieval: {Math.round(meta.retrieval_ms)}ms</span>
    <span className="telemetry-badge">Rerank: {Math.round(meta.rerank_ms)}ms</span>
    <span className="telemetry-badge">Total: {(meta.latency_ms / 1000).toFixed(2)}s</span>
    <span className="telemetry-badge">{sourceCount} {sourceCount === 1 ? 'source' : 'sources'}</span>
    {meta.cache_hit && <span className="telemetry-badge telemetry-hit"><Zap size={11} /> Redis Cache Hit</span>}
    {meta.refused && <span className="telemetry-badge telemetry-refused">Low Evidence — Refused</span>}
    {!!meta.invalid_citations?.length && <span className="telemetry-badge telemetry-refused">Invalid citations: {meta.invalid_citations.map(n => `[${n}]`).join(', ')}</span>}
  </div>;
}

export function PipelineInspector({ sources, meta, open }: Props) {
  const max = (metric: 'similarity' | 'rrf_score' | 'rerank_score') => Math.max(0, ...sources.map(source => Math.abs(source[metric] ?? 0)).filter(Number.isFinite));
  return <details className="pipeline-inspector">
    <summary><span><Activity size={14} /> Inspect Retrieval Pipeline <em>({sources.length} {sources.length === 1 ? 'source' : 'sources'})</em></span><ChevronDown size={14} className="inspector-chevron" /></summary>
    <div className="inspector-content">
      {meta?.route === 'comparison' && !!meta.sub_queries?.length && <div className="rewritten-query"><GitMerge size={13} /><span>Sub-queries: {meta.sub_queries.join(' · ')}</span></div>}
      {meta?.rewritten_query && <div className="rewritten-query"><GitMerge size={13} /><span>Rewritten query: <strong>“{meta.rewritten_query}”</strong></span></div>}
      {sources.length ? <><div className="inspector-hint">Returned source scores <span>Bars show relative absolute magnitude, not probabilities.</span></div>
        {sources.map(source => <div className="inspector-source" key={`${source.chunk_id}-${source.citation}`}>
          <button className="inspector-source-title" onClick={() => open(source)}><span className="inspector-citation">[{source.citation}]</span><FileText size={13} /><span><strong>{source.document_title.replace(/[-_]+/g, ' ')}</strong><small>{source.section_heading || 'Untitled section'}</small></span><span className="inspect-open">VIEW ↗</span></button>
          <div className="score-grid"><Score label="DENSE" value={source.similarity} max={max('similarity')} /><Score label="HYBRID · RRF" value={source.rrf_score} max={max('rrf_score')} /><Score label="CROSS-ENCODER" value={source.rerank_score} max={max('rerank_score')} /></div>
          {source.context_prefix && <div className="retrieval-context"><span>RETRIEVAL CONTEXT · NOT CITED</span><p>{source.context_prefix}</p></div>}
          {source.ranking_method?.startsWith('rrf') && <div className="fallback-note">RRF fallback · no cross-encoder score available</div>}
        </div>)}
      </> : <div className="inspector-empty">No sources were returned for this response.</div>}
    </div>
  </details>;
}
