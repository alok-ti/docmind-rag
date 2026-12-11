'use client';

import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import { ArrowDown, ArrowRight, ArrowUp, BookOpen, Check, ChevronDown, CircleHelp, File, FileText, FolderOpen, KeyRound, Library, LoaderCircle, Menu, MessageSquareText, PanelLeftClose, Plus, Search, ShieldCheck, Sparkles, Square, UploadCloud, X, Zap } from 'lucide-react';
import { getDocuments, streamChat, uploadDocument, type DocumentItem, type Source, type Telemetry } from '../lib/api';

type Message = { id: string; role: 'user' | 'assistant'; text: string; sources: Source[]; meta?: Telemetry; error?: string; done?: boolean };
const starters = [
  { title: 'Incident response', question: 'What should we do in the first 15 minutes of a SEV1 incident?' },
  { title: 'API authentication', question: 'How should production API tokens be rotated?' },
  { title: 'Deployment policy', question: 'What is required before deploying to production?' },
  { title: 'Billing & SLA', question: 'How can a customer request a service credit?' },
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
    return source ? <button className="citation" key={index} onClick={() => open(source)} aria-label={`Open citation ${match![1]}: ${source.document_title}`}>{match![1]} <ArrowRight size={10} /></button> : <span key={index}>{part}</span>;
  })}</>;
}
function Answer({ text, sources, open }: { text: string; sources: Source[]; open: (source: Source) => void }) {
  const wrap = (children: ReactNode) => <CiteText sources={sources} open={open}>{children}</CiteText>;
  return <div className="answer-markdown"><ReactMarkdown components={{
    p: ({ children }) => <p>{Array.isArray(children) ? children.map((c, i) => <span key={i}>{wrap(c)}</span>) : wrap(children)}</p>,
    li: ({ children }) => <li>{Array.isArray(children) ? children.map((c, i) => <span key={i}>{wrap(c)}</span>) : wrap(children)}</li>,
    strong: ({ children }) => <strong>{Array.isArray(children) ? children.map((c, i) => <span key={i}>{wrap(c)}</span>) : wrap(children)}</strong>,
    em: ({ children }) => <em>{Array.isArray(children) ? children.map((c, i) => <span key={i}>{wrap(c)}</span>) : wrap(children)}</em>,
    a: ({ children }) => <span>{children}</span>,
  }}>{text}</ReactMarkdown></div>;
}

export default function Workspace() {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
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

  useEffect(() => { const saved = sessionStorage.getItem('docmind-api-key') || ''; setApiKey(saved); setKeyDraft(saved); setReady(true); return () => { aborter.current?.abort(); }; }, []);
  const refreshDocuments = useCallback(async () => {
    setDocumentsLoading(true); setLibraryError('');
    try { setDocuments(await getDocuments(apiKey)); }
    catch (error) { setLibraryError(error instanceof Error ? error.message : 'Could not load documents.'); }
    finally { setDocumentsLoading(false); }
  }, [apiKey]);
  useEffect(() => { if (ready) void refreshDocuments(); }, [ready, refreshDocuments]);
  useEffect(() => { if (follow.current && scrollRef.current) scrollRef.current.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'auto' }); }, [messages, busy]);

  const upload = async (file?: File) => {
    if (!file || uploading) return;
    if (!/\.(pdf|md|txt)$/i.test(file.name)) { setLibraryError('Please upload a PDF, Markdown, or text file.'); if (fileInput.current) fileInput.current.value = ''; return; }
    if (file.size > 20 * 1024 * 1024) { setLibraryError('This file exceeds the 20 MiB upload limit.'); if (fileInput.current) fileInput.current.value = ''; return; }
    setUploading(true); setLibraryError('');
    try { await uploadDocument(file, apiKey); await refreshDocuments(); }
    catch (error) { setLibraryError(error instanceof Error ? error.message : 'Upload failed. Please try again.'); }
    finally { setUploading(false); if (fileInput.current) fileInput.current.value = ''; }
  };
  const send = async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || busy) return;
    if (trimmed.length > 2000) { setChatError('Questions must be 2,000 characters or fewer.'); return; }
    setQuery(''); setChatError(''); setMobileLibrary(false); setSource(null); setBusy(true); follow.current = true; setShowScroll(false);
    const id = makeId();
    setMessages(prev => [...prev, { id: makeId(), role: 'user', text: trimmed, sources: [] }, { id, role: 'assistant', text: '', sources: [] }]);
    const controller = new AbortController(); aborter.current = controller;
    const update = (patch: Partial<Message> | ((message: Message) => Partial<Message>)) => setMessages(prev => prev.map(m => m.id === id ? { ...m, ...(typeof patch === 'function' ? patch(m) : patch) } : m));
    try {
      await streamChat(trimmed, apiKey, {
        sources: sources => update({ sources }),
        token: token => update(m => ({ text: m.text + token })),
        meta: meta => update({ meta }),
        error: message => update({ error: message }),
      }, controller.signal);
    } catch (error) {
      if (controller.signal.aborted) update({ error: 'Response stopped.' });
      else update({ error: error instanceof Error ? error.message : 'Something went wrong. Please try again.' });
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
  const saveKey = () => { const value = keyDraft.trim(); sessionStorage.setItem('docmind-api-key', value); setApiKey(value); setKeyOpen(false); };

  return <main className="workspace">
    {mobileLibrary && <button className="mobile-scrim" aria-label="Close library" onClick={() => setMobileLibrary(false)} />}
    <aside className={`sidebar ${mobileLibrary ? 'sidebar-open' : ''}`}>
      <div className="sidebar-brand"><div className="brand-lockup"><Logo /><div><div className="brand-name">DocMind<span>.</span></div><div className="brand-subtitle">DOCUMENT INTELLIGENCE</div></div></div><button className="mobile-close icon-button" onClick={() => setMobileLibrary(false)} aria-label="Close library"><PanelLeftClose size={18} /></button></div>
      <button className="new-chat" onClick={newChat}><Plus size={16} strokeWidth={2} /> <span>New conversation</span><span className="new-chat-hint">⌘ K</span></button>
      <div className="sidebar-scroll">
        <div className="side-label"><span>YOUR LIBRARY</span><span className="library-count">{documentsLoading ? '–' : documents.length}</span></div>
        <div className="library-intro"><div className="library-icon"><Library size={15} /></div><div><strong>Indexed documents</strong><p>Your knowledge base</p></div><ChevronDown size={14} className="library-chevron" /></div>
        {libraryError && <Banner message={libraryError} close={() => setLibraryError('')} />}
        <div className="document-list">
          {documentsLoading ? [1, 2, 3, 4].map(i => <div className="doc-skeleton" key={i}><span /><div><b /><i /></div></div>) : documents.length ? documents.map(doc => <div className="document-item" key={doc.id} title={doc.title}><FileText size={15} /><div><span>{niceTitle(doc.title)}</span><small>{doc.chunk_count} {doc.chunk_count === 1 ? 'chunk' : 'chunks'}</small></div></div>) : <div className="empty-library">No documents indexed yet.<br />Add one below to get started.</div>}
        </div>
        <div className={`upload-zone ${dragging ? 'upload-zone-active' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={e => { e.preventDefault(); setDragging(false); }} onDrop={e => { e.preventDefault(); setDragging(false); void upload(e.dataTransfer.files[0]); }}>
          <input ref={fileInput} type="file" accept=".pdf,.md,.txt" className="sr-only" onChange={e => void upload(e.target.files?.[0])} />
          <button onClick={() => fileInput.current?.click()} disabled={uploading} aria-label="Upload a document">
            {uploading ? <LoaderCircle size={17} className="animate-spin" /> : <UploadCloud size={17} />}
            <span>{uploading ? 'Indexing document…' : <><strong>Click to upload</strong> or drag & drop</>}</span><small>PDF, MD or TXT · up to 20 MB</small>
          </button>
        </div>
        <div className="side-label prompts-label"><span>TRY ASKING</span><Sparkles size={13} /></div>
        <div className="side-prompts">{starters.map(item => <button key={item.title} disabled={busy} onClick={() => void send(item.question)}><span>{item.question}</span><ArrowRight size={13} /></button>)}</div>
      </div>
      <div className="sidebar-footer"><button onClick={() => setKeyOpen(!keyOpen)}><span className="footer-avatar"><KeyRound size={14} /></span><span><strong>Workspace access</strong><small>{apiKey ? 'API key configured' : 'Public demo mode'}</small></span><ChevronDown size={14} /></button>{keyOpen && <div className="key-editor"><label htmlFor="api-key">API key <span>(optional)</span></label><input id="api-key" type="password" value={keyDraft} onChange={e => setKeyDraft(e.target.value)} placeholder="Enter your API key" /><p>Stored only for this browser session.</p><button onClick={saveKey}>Save key</button></div>}</div>
    </aside>

    <section className="main-panel">
      <header className="topbar"><div className="topbar-left"><button className="mobile-menu icon-button" onClick={() => setMobileLibrary(true)} aria-label="Open document library"><Menu size={19} /></button><div className="breadcrumb"><span>Workspace</span><span className="breadcrumb-slash">/</span><strong>Ask DocMind</strong></div></div><div className="topbar-right"><span className="topbar-status"><span /> KNOWLEDGE WORKSPACE</span><button className="top-new" onClick={newChat}><Plus size={14} /> New chat</button></div></header>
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
            {message.role === 'user' ? <p className="user-text">{message.text}</p> : <>{!message.text && !message.done && !message.error ? <div className="answer-skeleton"><div /><div /><div /><span><LoaderCircle size={12} className="animate-spin" /> Searching your knowledge base</span></div> : <Answer text={message.text} sources={message.sources} open={setSource} />}{message.error && <Banner message={message.error} close={() => setMessages(prev => prev.map(m => m.id === message.id ? { ...m, error: undefined } : m))} />}{message.meta && <div className="telemetry"><Zap size={12} /><span>{(message.meta.latency_ms / 1000).toFixed(2)}s</span><i /> <span>{(message.meta.ranking_method ?? message.sources[0]?.ranking_method ?? '').startsWith('rrf') ? 'Hybrid + RRF' : 'Hybrid + Rerank'}</span><i /><span>Cache {message.meta.cache_hit ? 'Hit' : 'Miss'}</span><i /><span>{message.sources.length} {message.sources.length === 1 ? 'source' : 'sources'}</span></div>}{message.sources.length > 0 && message.done && <div className="source-links"><span>RETRIEVED SOURCES</span>{message.sources.map(s => <button key={s.citation} onClick={() => setSource(s)}><FileText size={12} /> {niceTitle(s.document_title)} <span>{s.citation}</span></button>)}</div>}</>}
          </div></div>)}</div>}
      </div>
      {showScroll && <button className="scroll-bottom" onClick={() => { follow.current = true; scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' }); }} aria-label="Scroll to latest message"><ArrowDown size={16} /></button>}
      <div className="composer-area">{chatError && <Banner message={chatError} close={() => setChatError('')} />}<form className="composer" onSubmit={e => { e.preventDefault(); void send(query); }}><div className="composer-input"><textarea ref={inputRef} rows={1} maxLength={2000} value={query} onChange={e => setQuery(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void send(query); } }} placeholder="Ask anything about your documents..." aria-label="Ask a question" /><button type={busy ? 'button' : 'submit'} onClick={busy ? () => aborter.current?.abort() : undefined} disabled={!busy && !query.trim()} className="send-button" aria-label={busy ? 'Stop response' : 'Send question'}>{busy ? <Square size={15} fill="currentColor" /> : <ArrowUp size={19} />}</button></div><div className="composer-bottom"><span><Sparkles size={13} /> Grounded in your documents</span><span><kbd>↵</kbd> to send <span className="composer-shift">· &nbsp; <kbd>shift ↵</kbd> for new line</span></span></div></form><div className="disclaimer"><ShieldCheck size={12} /> Answers are AI-generated. Check cited sources for accuracy.</div></div>
    </section>

    <aside className={`source-panel ${source ? 'source-panel-open' : ''}`} aria-label="Source preview" aria-hidden={!source}>
      {source && <><div className="source-top"><div><div className="source-overline">THE DETAILS</div><h2>Source preview</h2></div><button className="icon-button" onClick={() => setSource(null)} aria-label="Close source preview"><X size={19} /></button></div><div className="source-body"><div className="source-badge"><BookOpen size={13} /> SOURCE {String(source.citation).padStart(2, '0')}</div><div className="source-file-icon"><FileText size={23} /></div><h3>{niceTitle(source.document_title)}</h3><div className="source-description">The document excerpt used to inform this answer.</div><div className="source-stats"><div><span>SECTION</span><strong>{source.section_heading || 'Untitled section'}</strong></div><div><span>{source.ranking_method?.startsWith('rrf') ? 'RRF SCORE' : 'RELEVANCE SCORE'}</span><strong>{source.ranking_method?.startsWith('rrf') ? (source.rrf_score?.toFixed(4) ?? '—') : (source.rerank_score != null && Number.isFinite(source.rerank_score) ? source.rerank_score.toFixed(3) : '—')}</strong></div>{source.page_number && <div><span>PAGE</span><strong>{source.page_number}</strong></div>}</div><div className="excerpt-label"><span>EXACT CITED EXCERPT</span><span>CHUNK {source.chunk_index + 1}</span></div><div className="excerpt"><mark>{source.content}</mark></div><div className="offset-note"><Check size={14} /> <span>Characters {source.char_start}–{source.char_end} in extracted text. Surrounding document text is not available from the current API.</span></div></div><div className="source-footer"><ShieldCheck size={15} /><span>Review the source to verify the answer.</span></div></>}
    </aside>
    {source && <button className="source-scrim" aria-label="Close source preview" onClick={() => setSource(null)} />}
  </main>;
}
