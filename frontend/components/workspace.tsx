'use client';

import { useCallback, useEffect, useRef, useState, Fragment, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import { ArrowDown, ArrowRight, ArrowUp, BarChart3, BookOpen, Check, ChevronDown, CircleHelp, Copy, FileText, Filter, KeyRound, Library, LoaderCircle, Menu, PanelLeftClose, Plus, ShieldCheck, Sparkles, Square, Trash2, UploadCloud, X } from 'lucide-react';
import { ApiError, deleteDocument, getDocuments, streamChat, uploadDocument, type DocumentItem, type HistoryItem, type Source, type Telemetry } from '../lib/api';
import { PipelineInspector, TelemetryStrip } from './pipeline-inspector';
import BenchmarksModal from './benchmarks-modal';

type Message = { id: string; role: 'user' | 'assistant'; text: string; sources: Source[]; meta?: Telemetry; error?: string; done?: boolean; failed?: boolean };
const starters = [
  { title: 'Incident response', question: 'What should we do in the first 15 minutes of a SEV1 incident?' },
  { title: 'API authentication', question: 'How should production API tokens be rotated?' },
  { title: 'Deployment policy', question: 'What is required before deploying to production?' },
];
const niceTitle = (title: string) => title.replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
const makeId = () => `${Date.now()}-${Math.random().toString(36).slice(2)}`;

function Logo({ small = false }: { small?: boolean }) {
  return <div className={`brand-mark ${small ? 'brand-mark-small' : ''}`} aria-hidden="true"><span /><span /><span /><span /></div>;
}
function Banner({ message, close }: { message: string; close: () => void }) {
  return <div className="error-banner" role="alert"><CircleHelp size={16} className="shrink-0" /><span>{message}</span><button onClick={close} aria-label="Dismiss error"><X size={15} /></button></div>;
}
function CiteText({ children, sources, open }: { children: ReactNode; sources: Source[]; open: (source: Source) => void }) {
  if (typeof children !== 'string') return <>{children}</>;
  return <>{children.split(/(\[\d+\])/g).map((part, index) => {
    const match = /^\[(\d+)\]$/.exec(part);
    const source = match && sources.find(s => s.citation === Number(match[1]));
    return source ? <button className="citation" key={index} onClick={() => open(source)} aria-label={`Open citation ${match![1]}: ${source.document_title}`}>[{match![1]}] <ArrowRight size={10} /></button> : <span key={index}>{part}</span>;
  })}</>;
}
function Answer({ text, sources, open }: { text: string; sources: Source[]; open: (source: Source) => void }) {
  const wrap = (children: ReactNode) => <CiteText sources={sources} open={open}>{children}</CiteText>;
  return <div className="answer-markdown"><ReactMarkdown components={{
    p: ({ children }) => <p>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</p>,
    li: ({ children }) => <li>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</li>,
    strong: ({ children }) => <strong>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</strong>,
    em: ({ children }) => <em>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</em>,
    h1: ({ children }) => <h1>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</h1>,
    h2: ({ children }) => <h2>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</h2>,
    h3: ({ children }) => <h3>{Array.isArray(children) ? children.map((c, i) => <Fragment key={i}>{wrap(c)}</Fragment>) : wrap(children)}</h3>,
    a: ({ children }) => <span>{children}</span>,
  }}>{text}</ReactMarkdown></div>;
}

export default function Workspace() {
  const [benchmarksOpen, setBenchmarksOpen] = useState(false);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [waking, setWaking] = useState(false);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [toast, setToast] = useState('');
  const [libraryError, setLibraryError] = useState('');
  const [chatError, setChatError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [mobileLibrary, setMobileLibrary] = useState(false);
  const [source, setSource] = useState<Source | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [apiKey, setApiKey] = useState('');
  const [keyDraft, setKeyDraft] = useState('');
  const [keyOpen, setKeyOpen] = useState(false);
  const [ready, setReady] = useState(false);
  const [showScroll, setShowScroll] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const aborter = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const loadAbort = useRef<AbortController | null>(null);
  const excerptRef = useRef<HTMLDivElement>(null);

  useEffect(() => { const saved = sessionStorage.getItem('docmind-api-key') || ''; setApiKey(saved); setKeyDraft(saved); setReady(true); return () => { aborter.current?.abort(); loadAbort.current?.abort(); }; }, []);
  const refreshDocuments = useCallback(async () => {
    loadAbort.current?.abort();
    const controller = new AbortController(); loadAbort.current = controller;
    setDocumentsLoading(true); setLibraryError(''); setWaking(false);
    const wakeTimer = window.setTimeout(() => { if (!controller.signal.aborted) setWaking(true); }, 3000);
    try {
      for (let attempt = 0; attempt < 3; attempt++) {
        const request = new AbortController();
        const cancel = () => request.abort();
        controller.signal.addEventListener('abort', cancel, { once: true });
        const timeout = window.setTimeout(cancel, 15000);
        try {
          const result = await getDocuments(apiKey, request.signal);
          if (controller.signal.aborted) return;
          setDocuments(result);
          return;
        } catch (error) {
          if (controller.signal.aborted) return;
          if (attempt === 2 || (error instanceof ApiError && error.status < 500 && error.status !== 408)) throw error;
          await new Promise<void>(resolve => window.setTimeout(resolve, 1000 * (attempt + 1)));
          if (controller.signal.aborted) return;
        } finally {
          window.clearTimeout(timeout);
          controller.signal.removeEventListener('abort', cancel);
        }
      }
    } catch (error) {
      if (!controller.signal.aborted) setLibraryError(error instanceof ApiError ? error.message : 'Could not connect to the document library. Please try again.');
    } finally {
      window.clearTimeout(wakeTimer);
      if (loadAbort.current === controller) { loadAbort.current = null; setDocumentsLoading(false); setWaking(false); }
    }
  }, [apiKey]);
  useEffect(() => { if (ready) void refreshDocuments(); return () => { loadAbort.current?.abort(); }; }, [ready, refreshDocuments]);
  useEffect(() => { if (!toast) return; const timeout = window.setTimeout(() => setToast(''), 3500); return () => window.clearTimeout(timeout); }, [toast]);
  useEffect(() => { if (!source) return; const timeout = window.setTimeout(() => excerptRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 260); return () => window.clearTimeout(timeout); }, [source]);
  useEffect(() => { if (follow.current && scrollRef.current) scrollRef.current.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'auto' }); }, [messages, busy]);

  const upload = async (file?: File) => {
    if (!file || uploading) return;
    if (!/\.(pdf|md|txt)$/i.test(file.name)) { setLibraryError('Please upload a PDF, Markdown, or text file.'); if (fileInput.current) fileInput.current.value = ''; return; }
    if (file.size > 5 * 1024 * 1024) { setLibraryError('This file exceeds the 5 MiB upload limit.'); if (fileInput.current) fileInput.current.value = ''; return; }
    setUploading(true); setLibraryError('');
    try { const result = await uploadDocument(file, apiKey); setToast(result.deduplicated ? 'Document already indexed — skipped duplicate embedding' : `${file.name} indexed successfully`); await refreshDocuments(); }
    catch (error) { const message = error instanceof Error ? error.message : 'Upload failed. Please try again.'; setLibraryError(message); setToast(error instanceof ApiError && error.status === 429 ? message : 'Upload failed'); }
    finally { setUploading(false); if (fileInput.current) fileInput.current.value = ''; }
  };
  const removeDocument = async (doc: DocumentItem) => {
    if (!window.confirm(`Delete ${doc.title} from this session?`)) return;
    try { await deleteDocument(doc.id, apiKey); setSelectedIds(ids => ids.filter(id => id !== doc.id)); setToast('Document deleted'); await refreshDocuments(); }
    catch (error) { setToast(error instanceof Error ? error.message : 'Unable to delete document'); }
  };
  const send = async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || busy) return;
    if (trimmed.length > 2000) { setChatError('Questions must be 2,000 characters or fewer.'); return; }
    setQuery(''); setChatError(''); setMobileLibrary(false); setSource(null); setBusy(true); follow.current = true; setShowScroll(false);
    const history: HistoryItem[] = messages.flatMap((message, index) => {
      if (message.role !== 'user') return [];
      const reply = messages[index + 1];
      if (!reply || reply.role !== 'assistant' || !reply.done || reply.failed || !reply.text.trim()) return [];
      return [{ role: 'user' as const, content: message.text.slice(0, 2000) }, { role: 'assistant' as const, content: reply.text.slice(0, 2000) }];
    }).slice(-6);
    const id = makeId();
    setMessages(prev => [...prev, { id: makeId(), role: 'user', text: trimmed, sources: [] }, { id, role: 'assistant', text: '', sources: [] }]);
    const controller = new AbortController(); aborter.current = controller;
    const update = (patch: Partial<Message> | ((message: Message) => Partial<Message>)) => setMessages(prev => prev.map(m => m.id === id ? { ...m, ...(typeof patch === 'function' ? patch(m) : patch) } : m));
    try {
      await streamChat({ query: trimmed, ...(selectedIds.length ? { document_ids: selectedIds } : {}), ...(history.length ? { history } : {}) }, apiKey, {
        sources: sources => update({ sources }),
        token: token => update(m => ({ text: m.text + token })),
        meta: meta => update({ meta }),
        error: message => update({ error: message, failed: true }),
      }, controller.signal);
    } catch (error) {
      if (controller.signal.aborted) update({ error: 'Response stopped.', failed: true });
      else { const message = error instanceof Error ? error.message : 'Something went wrong. Please try again.'; update({ error: message, failed: true }); if (error instanceof ApiError && error.status === 429) setToast(message); }
    } finally {
      update({ done: true });
      if (aborter.current === controller) { aborter.current = null; setBusy(false); }
    }
  };
  const newChat = () => { aborter.current?.abort(); aborter.current = null; setBusy(false); setMessages([]); setSource(null); setChatError(''); setMobileLibrary(false); follow.current = true; setTimeout(() => inputRef.current?.focus(), 0); };
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); newChat(); }
      if (event.key === 'Escape') { setSource(null); setMobileLibrary(false); setKeyOpen(false); }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });
  const copyExcerpt = async () => {
    if (!source) return;
    try { await navigator.clipboard.writeText(source.content); setToast('Excerpt copied to clipboard'); }
    catch { setToast('Unable to copy excerpt. Please select and copy the text.'); }
  };
  const saveKey = () => { const value = keyDraft.trim(); sessionStorage.setItem('docmind-api-key', value); setApiKey(value); setKeyOpen(false); };

  return <main className="workspace">
    {mobileLibrary && <button className="mobile-scrim" aria-label="Close library" onClick={() => setMobileLibrary(false)} />}
    <aside className={`sidebar ${mobileLibrary ? 'sidebar-open' : ''}`}>
      <div className="sidebar-brand"><div className="brand-lockup"><Logo /><div><div className="brand-name">DocMind<span>.</span></div><div className="brand-subtitle">DOCUMENT INTELLIGENCE</div></div></div><button className="mobile-close icon-button" onClick={() => setMobileLibrary(false)} aria-label="Close library"><PanelLeftClose size={18} /></button></div>
      <button className="new-chat" onClick={newChat}><Plus size={16} strokeWidth={2} /> <span>New conversation</span><span className="new-chat-hint">⌘ K</span></button>
      <div className="sidebar-scroll">
        <div className="side-label"><span>YOUR LIBRARY</span><span className="library-count">{documentsLoading ? '–' : documents.length}</span></div>
        <div className="library-intro"><div className="library-icon"><Library size={15} /></div><div><strong>Indexed documents</strong><p>Your knowledge base</p></div><ChevronDown size={14} className="library-chevron" /></div>
        {libraryError && <><Banner message={libraryError} close={() => setLibraryError('')} /><button className="library-retry" onClick={() => void refreshDocuments()}>Retry connection <ArrowRight size={12} /></button></>}
        {waking && <div className="waking-status" role="status"><LoaderCircle size={13} className="animate-spin" /> Waking up backend server... <small>Retrying if needed</small></div>}
        <div className="document-list">
          {!documentsLoading && !libraryError && documents.length > 0 && <button className={`all-documents ${selectedIds.length === 0 ? 'all-documents-active' : ''}`} onClick={() => setSelectedIds([])}><span className="all-doc-icon"><Library size={13} /></span> All Documents <span>{selectedIds.length === 0 ? 'ACTIVE' : 'CLEAR FILTER'}</span></button>}
          {documentsLoading ? [1, 2, 3, 4].map(i => <div className="doc-skeleton" key={i}><span /><div><b /><i /></div></div>) : documents.length ? documents.map(doc => <div className="document-row" key={doc.id}><label className={`document-item document-select ${selectedIds.includes(doc.id) ? 'document-selected' : ''}`} title={doc.title}><input type="checkbox" checked={selectedIds.includes(doc.id)} disabled={!selectedIds.includes(doc.id) && selectedIds.length >= 100} onChange={e => setSelectedIds(prev => e.target.checked ? [...prev, doc.id] : prev.filter(id => id !== doc.id))} aria-label={`Search ${niceTitle(doc.title)}`} /><FileText size={15} /><div><span>{niceTitle(doc.title)}</span><small>{doc.chunk_count} {doc.chunk_count === 1 ? 'chunk' : 'chunks'} · {doc.is_sample || !doc.session_id ? 'Sample' : 'Session • 24h'}</small></div></label>{!doc.is_sample && doc.session_id && <button className="document-delete" onClick={() => void removeDocument(doc)} aria-label={`Delete ${doc.title}`}><Trash2 size={13} /></button>}</div>) : !libraryError && <div className="empty-library">No documents indexed yet.<br />Add one below to get started.</div>}
        </div>
        <div className={`upload-zone ${dragging ? 'upload-zone-active' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={e => { e.preventDefault(); setDragging(false); }} onDrop={e => { e.preventDefault(); setDragging(false); void upload(e.dataTransfer.files[0]); }}>
          <input ref={fileInput} type="file" accept=".pdf,.md,.txt" className="sr-only" onChange={e => void upload(e.target.files?.[0])} />
          <button onClick={() => fileInput.current?.click()} disabled={uploading} aria-label="Upload a document">
            {uploading ? <LoaderCircle size={17} className="animate-spin" /> : <UploadCloud size={17} />}
            <span>{uploading ? 'Uploading & indexing…' : <><strong>Click to upload</strong> or drag & drop</>}</span><small>PDF, MD or TXT · up to 5 MB</small>
          </button>
        </div>
        <div className="side-label prompts-label"><span>TRY ASKING</span><Sparkles size={13} /></div>
        <div className="side-prompts">{starters.map(item => <button key={item.title} disabled={busy} onClick={() => void send(item.question)}><span>{item.question}</span><ArrowRight size={13} /></button>)}</div>
      </div>
      <div className="sidebar-footer"><button onClick={() => setKeyOpen(!keyOpen)}><span className="footer-avatar"><KeyRound size={14} /></span><span><strong>Workspace access</strong><small>{apiKey ? 'API key configured' : 'Public demo mode'}</small></span><ChevronDown size={14} /></button>{keyOpen && <div className="key-editor"><label htmlFor="api-key">API key <span>(optional)</span></label><input id="api-key" type="password" value={keyDraft} onChange={e => setKeyDraft(e.target.value)} placeholder="Enter your API key" /><p>Stored only for this browser session.</p><button onClick={saveKey}>Save key</button></div>}</div>
    </aside>

    <section className="main-panel">
      <header className="topbar"><div className="topbar-left"><button className="mobile-menu icon-button" onClick={() => setMobileLibrary(true)} aria-label="Open document library"><Menu size={19} /></button><div className="breadcrumb"><span>Workspace</span><span className="breadcrumb-slash">/</span><strong>Ask DocMind</strong></div></div><div className="topbar-right"><button className="architecture-button" onClick={() => setBenchmarksOpen(true)}><BarChart3 size={14} /> <span>Architecture &amp; Evals</span></button><span className="topbar-status"><span /> KNOWLEDGE WORKSPACE</span><button className="top-new" onClick={newChat}><Plus size={14} /> New chat</button></div></header>
      <div className="chat-scroll" ref={scrollRef} onScroll={e => { const el = e.currentTarget; const near = el.scrollHeight - el.scrollTop - el.clientHeight < 120; follow.current = near; setShowScroll(!near); }}>
        {messages.length === 0 ? <div className="welcome">
          <div className="welcome-eyebrow"><span className="eyebrow-dot" /> YOUR KNOWLEDGE, CONNECTED</div>
          <div className="hero-icon"><Logo /></div>
          <h1>Think less searching.<br /><span>Find more answers.</span></h1>
          <p className="hero-copy">Your documents have the answers. Ask a question and get clear, grounded insights with sources you can inspect.</p>
          <div className="hero-divider"><span>NOT SURE WHERE TO START?</span></div>
          <div className="starter-grid">{starters.map((item, index) => <button key={item.title} onClick={() => void send(item.question)}><span className="starter-number">0{index + 1}</span><span className="starter-title">{item.title}</span><span className="starter-question">{item.question}</span><ArrowRight className="starter-arrow" size={16} /></button>)}</div>
        </div> : <div className="conversation"><div className="conversation-kicker"><span /> CONVERSATION <span className="conversation-line" /></div>{messages.map(message => <div className={`message ${message.role}`} key={message.id}>
          <div className={`message-avatar ${message.role === 'assistant' ? 'assistant-avatar' : 'user-avatar'}`}>{message.role === 'assistant' ? <Logo small /> : 'Y'}</div>
          <div className="message-content"><div className="message-heading"><strong>{message.role === 'assistant' ? 'DocMind' : 'You'}</strong>{message.role === 'assistant' && <span>AI ASSISTANT</span>}</div>
            {message.role === 'user' ? <p className="user-text">{message.text}</p> : <>{!message.text && !message.done && !message.error ? <div className="answer-skeleton"><div /><div /><div /><span><LoaderCircle size={12} className="animate-spin" /> Searching your knowledge base</span></div> : <Answer text={message.text} sources={message.sources} open={setSource} />}{message.error && <Banner message={message.error} close={() => setMessages(prev => prev.map(m => m.id === message.id ? { ...m, error: undefined } : m))} />}{message.meta && <TelemetryStrip meta={message.meta} sourceCount={message.sources.length} />}{(message.done || message.sources.length > 0) && <PipelineInspector sources={message.sources} meta={message.meta} open={setSource} />}</>}
          </div></div>)}</div>}
      </div>
      {showScroll && <button className="scroll-bottom" onClick={() => { follow.current = true; scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' }); }} aria-label="Scroll to latest message"><ArrowDown size={16} /></button>}
      <div className="composer-area">{selectedIds.length > 0 && <div className="active-filter"><Filter size={12} /><span>Searching {selectedIds.length} selected {selectedIds.length === 1 ? 'document' : 'documents'}</span><button onClick={() => setSelectedIds([])} aria-label="Clear document filter"><X size={13} /></button></div>}{chatError && <Banner message={chatError} close={() => setChatError('')} />}<form className="composer" onSubmit={e => { e.preventDefault(); void send(query); }}><div className="composer-input"><textarea ref={inputRef} rows={1} maxLength={2000} value={query} onChange={e => setQuery(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(query); } }} placeholder="Ask anything about your documents..." aria-label="Ask a question" /><button type={busy ? 'button' : 'submit'} onClick={busy ? () => aborter.current?.abort() : undefined} disabled={!busy && !query.trim()} className="send-button" aria-label={busy ? 'Stop response' : 'Send question'}>{busy ? <Square size={15} fill="currentColor" /> : <ArrowUp size={19} />}</button></div><div className="composer-bottom"><span><Sparkles size={13} /> Grounded in your documents</span><span><kbd>↵</kbd> to send <span className="composer-shift">· &nbsp; <kbd>shift ↵</kbd> for new line</span></span></div></form><div className="disclaimer"><ShieldCheck size={12} /> Answers are AI-generated. Check cited sources for accuracy.</div></div>
    </section>

    <aside className={`source-panel ${source ? 'source-panel-open' : ''}`} aria-label="Source preview" aria-hidden={!source}>
      {source && <><div className="source-top"><div><div className="source-overline">THE DETAILS</div><h2>Source preview</h2></div><button className="icon-button" onClick={() => setSource(null)} aria-label="Close source preview"><X size={19} /></button></div><div className="source-body"><div className="source-badge"><BookOpen size={13} /> SOURCE {String(source.citation).padStart(2, '0')}</div><div className="source-file-icon"><FileText size={23} /></div><h3>{niceTitle(source.document_title)}</h3><div className="source-description">The document excerpt used to inform this answer.</div><div className="source-stats"><div><span>SECTION</span><strong>{source.section_heading || 'Untitled section'}</strong></div><div><span>DENSE SIMILARITY</span><strong>{source.similarity != null && Number.isFinite(source.similarity) ? source.similarity.toFixed(3) : '—'}</strong></div><div><span>RRF SCORE</span><strong>{source.rrf_score != null && Number.isFinite(source.rrf_score) ? source.rrf_score.toFixed(4) : '—'}</strong></div><div><span>RERANK SCORE</span><strong>{source.rerank_score != null && Number.isFinite(source.rerank_score) ? source.rerank_score.toFixed(3) : (source.ranking_method?.startsWith('rrf') ? 'Not reranked' : '—')}</strong></div>{source.page_number && <div><span>PAGE</span><strong>{source.page_number}</strong></div>}</div><div className="excerpt-label"><span>EXACT CITED EXCERPT</span><button className="copy-excerpt" onClick={() => void copyExcerpt()}><Copy size={12} /> Copy excerpt</button></div><div className="excerpt" ref={excerptRef}><mark>{source.content}</mark></div><div className="offset-note"><Check size={14} /> <span>chars {source.char_start}–{source.char_end} in extracted text. Surrounding document text is not available from the current API.</span></div></div><div className="source-footer"><ShieldCheck size={15} /><span>Review the source to verify the answer.</span></div></>}
    </aside>
    {benchmarksOpen && <BenchmarksModal apiKey={apiKey} close={() => setBenchmarksOpen(false)} />}
    {toast && <div className="toast" role="status">{toast.toLowerCase().includes('fail') || toast.toLowerCase().includes('unable') ? <CircleHelp size={15} /> : <Check size={15} />}{toast}<button onClick={() => setToast('')} aria-label="Dismiss notification"><X size={14} /></button></div>}
    {source && <button className="source-scrim" aria-label="Close source preview" onClick={() => setSource(null)} />}
  </main>;
}
