# ATLAS — Local Setup, Test & Push (PowerShell)

This zip is the complete repository including every fix so far:

- Phase 1 fix — planning: fast-model wiring, real JSON mode, transient retries
- Phase 2 fix — retrieval/citations: source normalization, fallback citations, graceful critic
- Phase 3 fix — security hardening: sanitizer, redactor, injection scanner, rate limiter,
  security headers, Tracer wired in + `GET /runs/{run_id}` endpoint
- UI/UX redesign — chat-product app shell: sidebar + message thread + composer,
  inline numbered citations, live thinking trace, follow-up pills, fully responsive
- **Deployment bulletproofing (new)** — fixes the "everything refused after deploy" incident:
  the knowledge base `data/atlas.db` now ships with the repo (it was gitignored before,
  which is exactly why the Render deployment answered every question with
  "Declined — 0 passages" while localhost worked), the app self-heals by re-ingesting
  `data/corpus` at startup if the DB is ever missing, `/health` reports
  `kb_loaded`/`degraded`, and an empty knowledge base is reported honestly
  (amber banner + explicit message) instead of fake "out of scope" refusals
- 298 unit/integration tests + 30 end-to-end checks + a 3-scenario deployment
  resilience matrix, all green

Included: full source, tests, eval benchmarks, Docker/deploy configs, and the
pre-built vector store `data/atlas.db` (2,067 chunks — lets you test retrieval
locally without re-ingesting or calling any embedding API).

**No secrets are included.** You create your own `.env` in step 3.

---

## 1. Extract

```powershell
# Replace $env:USERPROFILE\Downloads\atlas.zip with wherever you saved the zip
Expand-Archive -Path "$env:USERPROFILE\Downloads\atlas.zip" -DestinationPath "C:\dev\atlas" -Force
cd C:\dev\atlas\atlas        # the zip contains a top-level folder named 'atlas'
```

## 2. Create a virtual environment and install

Requires Python 3.11+ (`python --version` to check).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install pytest pytest-asyncio pytest-cov httpx   # test/dev tooling
```

> If `Activate.ps1` is blocked, run this once, then retry:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 3. Configure environment (offline mode for testing — no API keys needed)

```powershell
Copy-Item .env.example .env
```

Then edit `.env` to contain exactly these lines for local testing:

```
ATLAS_LLM_PROVIDER=mock
ATLAS_EMBEDDING_PROVIDER=mock
ATLAS_GROQ_API_KEY=dummy-key-for-local-test
ATLAS_JINA_API_KEY=dummy-key-for-local-test
```

Mock mode runs the full pipeline (planner → retriever → synthesizer → critic)
with deterministic canned responses and the real vector store — zero API cost,
no network needed. For REAL answers later, see "Real API mode" at the bottom.

## 4. Run the tests (must be 298 passed)

```powershell
python -m pytest tests/ -q
```

Expected last line: `298 passed`.
This now includes `tests/unit/test_repo_safety.py`, which FAILS the suite if
`data/atlas.db` is ever excluded from the repo again — the exact mistake that
broke the last deployment.

## 5. Run the verifications

```powershell
# End-to-end: real HTTP server + real vector store (mock LLM) — expect 30 passed, 0 failed
python scripts/e2e_verify.py

# Deployment resilience matrix — reproduces the incident and proves the fixes:
#   healthy  : DB present      -> kb_loaded=true, 2067 chunks, 8 documents
#   selfheal : DB missing      -> startup auto-ingests data/corpus, kb recovers
#   empty    : DB + corpus gone-> honest degraded mode, no fake refusals
# Expect: ALL SCENARIOS: PASS
python scripts/verify_deployment_resilience.py all
```

## 6. Start the local server and test in your browser

```powershell
python -m uvicorn atlas.api.main:app --reload --port 8000
```

Open http://localhost:8000/ui — you should see the redesigned chat UI
(welcome screen with 6 starter questions, sidebar, composer at the bottom).

Quick console sanity checks (in a SECOND PowerShell window):

```powershell
Invoke-RestMethod http://localhost:8000/health
# MUST show: kb_loaded = True, knowledge_base_chunks = 2067, degraded = False

Invoke-RestMethod http://localhost:8000/sources
# MUST list 8 documents (incl. atlas-3-spec.txt and the 5 PDFs)
```

Press Ctrl+C in the server window to stop it when done.

## 7. Push to GitHub — with the knowledge-base check

> **This is the step that broke the last deployment.** `data/atlas.db` was
> gitignored, `git add -A` silently skipped it, GitHub got a repo without the
> knowledge base, and Render deployed an app that refused every query.
> The commands below cannot fail silently anymore.

From inside the project folder (`C:\dev\atlas\atlas`):

```powershell
git init
git add -A
git add -f data/atlas.db     # safety net — forces the knowledge base in even if a stale .gitignore exists

# VERIFY the knowledge base is staged before committing (the step that was missing):
git ls-files data/atlas.db   # MUST print: data/atlas.db
# If it prints nothing, STOP and run:  git add -f data/atlas.db  again.

git commit -m "Bulletproof deployment: ship knowledge base, self-healing startup, honest degradation"
git remote add origin https://github.com/<your-user>/<your-repo>.git
git branch -M main
git push -u origin main --force
```

> `--force` replaces remote history (useful if the GitHub repo already has the
> old, broken state). For a brand-new empty repo, plain `git push -u origin main`
> is enough.

**After the push, verify GitHub actually received the knowledge base:**

```powershell
(Invoke-WebRequest "https://github.com/<your-user>/<your-repo>/raw/main/data/atlas.db" -Method Head).StatusCode
# MUST print: 200     (404 = the DB did not get pushed — repeat step 7)
```

### Deploy note (Render)

The app auto-deploys from GitHub via `render.yaml`. Set these env vars in the
Render dashboard (NOT in mock mode there): `ATLAS_LLM_PROVIDER=groq`,
`ATLAS_GROQ_API_KEY=<real key>`, `ATLAS_EMBEDDING_PROVIDER=jina`,
`ATLAS_JINA_API_KEY=<real key>`, plus the model names from `.env.example`.

**~3 minutes after Render finishes deploying, verify:**

```powershell
(Invoke-RestMethod https://<your-app>.onrender.com/health).kb_loaded
# MUST print: True     (False = knowledge base missing — see DEPLOYMENT.md → Troubleshooting)
```

---

## Real API mode (optional, after local test passes)

Edit `.env`:

```
ATLAS_LLM_PROVIDER=groq
ATLAS_GROQ_API_KEY=gsk_your_real_key
ATLAS_EMBEDDING_PROVIDER=jina
ATLAS_JINA_API_KEY=jln_your_real_key
ATLAS_GROQ_PLANNER_MODEL=openai/gpt-oss-20b
ATLAS_GROQ_SYNTHESIZER_MODEL=openai/gpt-oss-120b
ATLAS_GROQ_CRITIC_MODEL=openai/gpt-oss-20b
```

Restart the server — real LLM answers with live streaming, ~5–15s per query.
Note: the rate limiter (5 req/min per client) is on by default; set
`ATLAS_RATE_LIMIT_PER_MINUTE=0` to disable it locally.

## What was verified before zipping (on this exact content)

- Fresh venv → `pip install -e .` → `python -m pytest tests/ -q` → **298 passed**
- `python scripts/e2e_verify.py` → **30 passed, 0 failed**
- `python scripts/verify_deployment_resilience.py all` → **ALL SCENARIOS: PASS**
  (healthy 8/8, selfheal 6/6, empty 10/10)
- Server boot in mock mode → `/health` OK with `kb_loaded=true`, `/ui` 200,
  `/chat` answers, `/chat/stream` SSE events, `/sources` lists 8 documents,
  security headers present
- `data/atlas.db` is tracked by git and excluded from `.gitignore`
  (guarded by `tests/unit/test_repo_safety.py`)
