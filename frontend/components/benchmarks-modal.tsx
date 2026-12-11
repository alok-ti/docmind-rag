'use client';

import { useEffect, useRef, useState } from 'react';
import { Activity, ArrowRight, BarChart3, Boxes, CircleAlert, Database, GitBranch, Layers, LoaderCircle, ShieldCheck, X, Zap } from 'lucide-react';
import { getBenchmarks, type BenchmarkData, type BenchmarkStrategy } from '../lib/api';

type Props = { apiKey: string; close: () => void };
const strategies = [
  { key: 'dense_only', label: 'Dense only', color: '#aab3c8' },
  { key: 'hybrid_rrf', label: 'Hybrid RRF', color: '#8d9ce0' },
  { key: 'hybrid_rrf_rerank', label: 'Hybrid + cross-encoder', color: '#606ed7' },
];
const metricLabels = [
  { key: 'recall_at_5', label: 'Recall@5' },
  { key: 'mrr', label: 'MRR' },
  { key: 'citation_precision', label: 'Citation precision' },
] as const;

export default function BenchmarksModal({ apiKey, close }: Props) {
  const [data, setData] = useState<BenchmarkData | null>(null);
  const [error, setError] = useState('');
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    closeRef.current?.focus();
    getBenchmarks(apiKey, controller.signal).then(setData).catch(err => {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Could not load benchmark data.');
    });
    return () => controller.abort();
  }, [apiKey]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') { event.stopPropagation(); close(); } };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [close]);
  const live = data?.live;
  const dataStatus = data?.status ?? 'unknown';
  const formatMs = (value: number | null | undefined) => value != null && Number.isFinite(value) ? `${value.toFixed(0)} ms` : '—';
  const result = (key: string): BenchmarkStrategy | undefined => data?.strategies?.[key];
  return <div className="benchmark-overlay" onMouseDown={event => { if (event.target === event.currentTarget) close(); }}>
    <section role="dialog" aria-modal="true" aria-labelledby="benchmark-title" className="benchmark-modal">
      <header className="benchmark-header"><div className="benchmark-header-left"><div className="benchmark-header-icon"><GitBranch size={18} /></div><div><div className="benchmark-eyebrow">UNDER THE HOOD <span> / </span> SYSTEM OVERVIEW</div><h2 id="benchmark-title">Architecture <span>&amp;</span> Evals</h2></div></div><button ref={closeRef} onClick={close} className="benchmark-close" aria-label="Close architecture and evaluations"><X size={18} /></button></header>
      <div className="benchmark-content">
        {error && <div className="benchmark-error" role="alert"><CircleAlert size={16} /> {error}</div>}
        {!data && !error && <div className="benchmark-loading"><LoaderCircle size={16} className="animate-spin" /> Loading live system information...</div>}
        <div className="benchmark-section-title"><div><span>01 / ARCHITECTURE</span><h3>A closer look at the pipeline<span>.</span></h3><p>From your question to an answer, with evidence at every step.</p></div><div className="benchmark-live"><span /> {live && data?.live_status === 'ok' ? 'LIVE SYSTEM' : 'SYSTEM OVERVIEW'}</div></div>
        <div className="architecture-flow" aria-label="Retrieval architecture">
          {[{ icon: <GitBranch size={16} />, title: 'Query', subtitle: 'Rewrite & scope' },
            { icon: <Database size={16} />, title: 'Hybrid search', subtitle: 'pgvector 768 + FTS' },
            { icon: <Layers size={16} />, title: 'RRF fusion', subtitle: 'Combine rankings' },
            { icon: <Activity size={16} />, title: 'Rerank', subtitle: 'Cohere · RRF fallback' },
            { icon: <ShieldCheck size={16} />, title: 'Confidence', subtitle: 'Evidence gate' },
            { icon: <Zap size={16} />, title: 'Generate', subtitle: `${live?.chat_model || 'Gemini 3.5 Flash-Lite'} · SSE` },
          ].map((step, index) => <div className="architecture-step-wrap" key={step.title}><div className="architecture-step"><div className="architecture-step-top"><span className="architecture-icon">{step.icon}</span><small>0{index + 1}</small></div><strong>{step.title}</strong><span>{step.subtitle}</span></div>{index < 5 && <ArrowRight className="architecture-arrow" size={13} />}</div>)}
        </div>
        <div className="architecture-cache"><span><Zap size={13} /> Redis context cache</span><i /> <span>Parallel dense + sparse retrieval</span><i /> <span>Inspectable source spans</span></div>
        <div className="live-stat-grid"><div><span>INDEXED DOCUMENTS</span><strong>{live?.total_documents?.toLocaleString() ?? '—'}</strong><small>documents</small></div><div><span>KNOWLEDGE CHUNKS</span><strong>{live?.total_chunks?.toLocaleString() ?? '—'}</strong><small>retrievable spans</small></div><div><span>EMBEDDING MODEL</span><strong className="live-stat-name">{live?.embedding_model || '—'}</strong><small>768 dimensions</small></div><div><span>CONTEXTUAL INDEXING</span><strong className="live-stat-name">{live ? (live.contextual_retrieval_enabled ? 'Enabled' : 'Disabled') : '—'}</strong><small>{data?.live_status === 'unavailable' ? 'database unavailable' : 'new ingestions'}</small></div></div>
        <div className="benchmark-rule" />
        <div className="benchmark-section-title evaluation-title"><div><span>02 / EVALUATION</span><h3>Measured, not assumed<span>.</span></h3><p>Comparing retrieval strategies on the DocMind evaluation dataset.</p></div><div className={`benchmark-result-status ${dataStatus === 'complete' ? 'benchmark-result-complete' : ''}`}>{dataStatus === 'complete' ? 'MEASURED' : dataStatus === 'partial' ? 'PARTIAL RUN' : dataStatus === 'not_run' ? 'NOT RUN' : error ? 'UNAVAILABLE' : 'LOADING'}</div></div>
        {!data ? <div className="benchmark-empty"><div className="benchmark-empty-icon"><BarChart3 size={20} /></div><div><strong>{error ? 'Benchmark status unavailable' : 'Loading benchmark status'}</strong><p>{error ? 'Could not verify benchmark results. Please try again later.' : 'Connecting to the backend…'}</p></div></div> : dataStatus === 'not_run' ? <div className="benchmark-empty"><div className="benchmark-empty-icon"><BarChart3 size={20} /></div><div><strong>No benchmark results yet</strong><p>Run the evaluation suite to generate a real, versioned artifact. No simulated scores are shown.</p><code>python -m evals.run_eval</code></div></div> : <>
          {dataStatus === 'partial' && <div className="benchmark-partial"><CircleAlert size={14} /> Partial run: some cases or the cross-encoder may be unavailable. Sample counts are shown below.</div>}
          <div className="benchmark-caption"><span>RETRIEVAL ABLATION</span><span>{data?.dataset_size ?? '—'} {data?.total_dataset_size ? `/ ${data.total_dataset_size}` : ''} QUESTIONS {data?.timestamp ? `· ${new Date(data.timestamp).toLocaleDateString()}` : ''}</span></div>
          <div className="benchmark-charts">{metricLabels.map(metric => <div className="benchmark-chart" key={metric.key}><div className="chart-title">{metric.label}</div>{strategies.map(strategy => { const row = result(strategy.key); const value = row?.[metric.key]; return <div className="chart-row" key={strategy.key}><div className="chart-label"><span>{strategy.label}</span><strong>{typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—'}</strong></div><div className="chart-track"><span style={{ width: `${typeof value === 'number' && Number.isFinite(value) ? Math.min(100, Math.max(0, value * 100)) : 0}%`, background: strategy.color }} /></div><small>{row?.status === 'unavailable' || !row ? 'Unavailable' : `n = ${row.n}${row.status === 'partial' ? ' · partial' : ''}`}</small></div>; })}</div>)}</div>
          <p className="benchmark-methodology">{data?.methodology || 'Recall and MRR use document-level reference labels. Citation precision is model-judged.'}</p>
        </>}
        <div className="benchmark-rule" />
        <div className="benchmark-section-title scale-title"><div><span>03 / PERFORMANCE</span><h3>Scale &amp; latency<span>.</span></h3><p>Retrieval only — excludes generation, judging, HTTP and cache.</p></div><Boxes size={19} /></div>
        <div className="latency-grid">{strategies.map(strategy => { const row = result(strategy.key); return <div className="latency-card" key={strategy.key}><span>{strategy.label}</span><div><strong>{formatMs(row?.p50_retrieval_ms)}</strong><small>p50</small></div><div><strong>{formatMs(row?.p95_retrieval_ms)}</strong><small>p95</small></div></div>; })}</div>
        {data?.scale ? <div className="scale-note"><Database size={14} /><span>Synthetic scale: <strong>{data.scale.chunks?.toLocaleString() ?? '—'} chunks</strong> · {data.scale.queries ?? '—'} queries · p50 {formatMs(data.scale.p50_hybrid_retrieval_ms)} · p95 {formatMs(data.scale.p95_hybrid_retrieval_ms)}. Not end-to-end latency.</span></div> : <div className="scale-note"><Database size={14} /><span>No synthetic scale benchmark has been recorded.</span></div>}
      </div>
      <footer className="benchmark-footer"><span><ShieldCheck size={14} /> Metrics are model-judged estimates; verify against sources.</span><button onClick={close}>Done <ArrowRight size={13} /></button></footer>
    </section>
  </div>;
}
