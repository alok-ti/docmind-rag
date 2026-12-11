const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

// Load our isolated TypeScript modules without adding a separate test framework.
function loadTs(relative) {
  const filename = path.resolve(__dirname, relative);
  const code = ts.transpileModule(fs.readFileSync(filename, 'utf8'), { compilerOptions: {
    module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, target: ts.ScriptTarget.ES2020,
    esModuleInterop: true,
  } }).outputText;
  const module = new Module(filename, require.main);
  module.filename = filename;
  module.paths = Module._nodeModulePaths(path.dirname(filename));
  module._compile(code, filename);
  return module.exports;
}
const { streamChat, ApiError } = loadTs('../lib/api.ts');
const { PipelineInspector, TelemetryStrip } = loadTs('../components/pipeline-inspector.tsx');

test('stream preserves scoped query/history and parses SSE across byte boundaries', async () => {
  const oldFetch = global.fetch;
  let sent;
  const events = [];
  const text = 'event: sources\r\ndata: {"sources":[{"citation":1}]}\r\n\r\nevent: token\r\ndata: {"text":"café [1]"}\r\n\r\nevent: meta\r\ndata: {"latency_ms":42,"cache_hit":true,"retrieval_ms":2,"rerank_ms":1}\r\n\r\n';
  const bytes = new TextEncoder().encode(text);
  try {
    global.fetch = async (url, options) => {
      sent = { url, options };
      const stream = new ReadableStream({ start(controller) {
        for (let i = 0; i < bytes.length; i += 3) controller.enqueue(bytes.slice(i, i + 3));
        controller.close();
      } });
      return new Response(stream, { status: 200 });
    };
    const payload = { query: 'What about it?', document_ids: [7], history: [{ role: 'user', content: 'Earlier question' }] };
    await streamChat(payload, 'secret', {
      sources: value => events.push(['sources', value]), token: value => events.push(['token', value]),
      meta: value => events.push(['meta', value]), error: value => events.push(['error', value]),
    }, new AbortController().signal);
    assert.equal(sent.url, '/api/v1/chat/stream');
    assert.deepEqual(JSON.parse(sent.options.body), payload);
    assert.equal(sent.options.headers['X-API-Key'], 'secret');
    assert.deepEqual(events.map(e => e[0]), ['sources', 'token', 'meta']);
    assert.equal(events[1][1], 'café [1]');
  } finally { global.fetch = oldFetch; }
});

test('429 reports Retry-After to the user', async () => {
  const oldFetch = global.fetch;
  try {
    global.fetch = async () => new Response('', { status: 429, headers: { 'Retry-After': '12' } });
    await assert.rejects(streamChat({ query: 'q' }, '', {}, new AbortController().signal), error => error instanceof ApiError && error.status === 429 && error.message.includes('12 seconds'));
  } finally { global.fetch = oldFetch; }
});

test('inspector and telemetry render missing scores and fallback honestly', () => {
  const sources = [{ chunk_id: 1, citation: 1, document_title: 'incident-response', section_heading: 'Mitigation',
    similarity: .8, rrf_score: .03, rerank_score: null, ranking_method: 'rrf_fallback' }];
  const meta = { latency_ms: 1200, ttft_ms: 120, cache_hit: true, retrieval_ms: 14, rerank_ms: 2,
    ranking_method: 'rrf_fallback', rewritten_query: 'Incident recovery?', refused: true };
  const inspector = renderToStaticMarkup(React.createElement(PipelineInspector, { sources, meta, open() {} }));
  const telemetry = renderToStaticMarkup(React.createElement(TelemetryStrip, { meta, sourceCount: 1 }));
  assert.match(inspector, /Inspect Retrieval Pipeline/);
  assert.match(inspector, /Rewritten query/);
  assert.match(inspector, /no cross-encoder score available/);
  assert.match(inspector, /0\.800/);
  assert.match(telemetry, /TTFT: 120ms/);
  assert.match(telemetry, /Redis Cache Hit/);
  assert.match(telemetry, /Low Evidence — Refused/);
});
