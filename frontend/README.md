# DocMind frontend

Next.js App Router, TypeScript and Tailwind workspace for the Milestone 1–2 FastAPI backend.

## Run

From the repository root, configure the backend `.env` (including a Gemini key; Cohere credentials are optional for API reranking), start Docker services, install Python requirements, and seed the documents as described in the root README. Then in separate terminals:

```sh
# Terminal 1 — repository root
source .venv/bin/activate
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

```sh
# Terminal 2 — repository root
cd frontend
cp .env.example .env.local
npm ci
npm run dev
```

Open http://localhost:3000. `NEXT_PUBLIC_API_URL` is the backend URL **from the Next.js server** (defaults to `http://127.0.0.1:8000`). Browser requests use same-origin `/api/...`, which Next.js rewrites to that URL, including streaming and uploads; this avoids a CORS dependency and works behind a preview proxy. Set the URL to a reachable backend hostname when Next.js and FastAPI run in separate containers. Restart the dev server after changing the setting; for production, set it at build time and rebuild.

Demo mode needs no key. If the backend has `PUBLIC_DEMO_MODE=false`, open **Workspace access** at the bottom of the library and save the configured API key. It stays in `sessionStorage` for that browser tab and is sent to the backend with API requests. Do not use a privileged key on an untrusted shared browser. JWT login is not implemented in this frontend.

The drawer highlights the entire exact retrieved chunk, with its extracted-text offsets. The existing backend does not return the full document or surrounding context, so the UI cannot show or reconstruct surrounding text. A retrieved chunk is evidence to inspect, not proof that a streamed claim is supported. Model answers and citations may be inaccurate.

Run `npm run build` to compile and type-check the production build. Backend API access is required for a working library, uploads and chat; API and model credentials must be configured separately.

## Document intelligence workspace

- Select one or more library checkboxes to scope subsequent questions; **All Documents** clears the filter. The UI sends up to 100 selected IDs and includes up to six recent successful conversation messages in follow-up requests. **New conversation** clears the conversation and its history.
- Expand **Inspect Retrieval Pipeline** on an assistant message for the sources returned by the API, their raw scores and any rewritten query. Bars are relative absolute magnitudes within that response, not calibrated confidence or probabilities. The API returns the final selected sources, not every pre-rerank candidate.
- Citation pills open the exact returned chunk; copy uses the browser clipboard API, which requires a secure context or localhost. Source offsets are into extracted text, not the original PDF bytes.
- A slow library request shows a waking indicator after three seconds; timed-out and server/network failures are retried automatically before a retryable error appears. Upload responses are synchronous, so the combined upload/indexing indicator remains visible until the backend completes both steps.
- The checked-in backend does not currently expose `DELETE /api/v1/documents/{id}`. No delete control is shown until that endpoint is available.

For Vercel, set the project root to `frontend` and set **`NEXT_PUBLIC_API_URL`** to the backend's public HTTPS origin, for example `https://docmind-api.example.com` (no `/api` suffix or credentials). Next.js uses it at build time for the same-origin API rewrite; redeploy after changing it. Run `npm test` for the frontend stream/parser and inspector tests.
