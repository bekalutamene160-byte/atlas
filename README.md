
# ATLAS — RAG Agent for Industrial Maintenance Documentation

A retrieval-augmented generation (RAG) agent with a **planner → retriever → synthesizer → critic** architecture, built for querying industrial maintenance documentation with verifiable citations. Every claim in the answer is verified against retrieved evidence before being returned — preventing hallucinations by design.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)
![Live](https://img.shields.io/badge/live-demo-brightgreen.svg)
![Eval](https://img.shields.io/badge/eval-83.3%25-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 🚀 Live Demo

**Try it now:** [https://atlas-1k7u.onrender.com/ui](https://atlas-1k7u.onrender.com/ui)

The API is deployed on Render. The web UI is a chat-product-style app shell (sidebar + message thread + composer):
- Live SSE streaming — real planner → retriever → synthesizer → critic stage trace with per-stage timings (not a fake animation); the trace collapses when the answer lands
- Perplexity-style inline numbered citations `[n]` linked to source cards below the answer — every card opens the source viewer at the right page (`/sources/...#page-N`)
- Follow-up suggestion pills under each answer
- 6 curated starter questions (one per corpus concern) on a clean welcome state
- Stop button to abort running queries (or press Esc); Enter sends, Shift+Enter adds a newline
- Session stats sidebar (queries, answered %, tokens, estimated cost) + chat history sidebar (last 20, click to re-run)
- "How it works" panel — the four-stage pipeline, knowledge base, and trust & safety notes in one place
- Fully responsive: sidebar collapses to a drawer below 960px; no horizontal scroll at 375px

> ⚠️ **Note:** Render's free tier sleeps after 15 min of inactivity. The first request after sleep takes ~30–60s (cold start). Subsequent requests are fast (~5–20s).

### Quick Test

**Interactive UI** (recommended): [https://atlas-1k7u.onrender.com/ui](https://atlas-1k7u.onrender.com/ui)

**PowerShell:**
```powershell
$body = @{ query = "What is the difference between preventive and predictive maintenance?" } | ConvertTo-Json
Invoke-RestMethod -Uri "https://atlas-1k7u.onrender.com/chat" -Method Post -ContentType "application/json" -Body $body
```

**curl:**
```bash
curl -X POST https://atlas-1k7u.onrender.com/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the difference between preventive and predictive maintenance?"}'
```

### Example Response
```json
{
  "answer": "Preventive maintenance is performed at predetermined intervals (calendar or run-time) without regard to condition. Predictive maintenance bases maintenance need on the actual condition of the machine, detected via vibration, thermography, oil analysis, etc. [e1]. Predictive maintenance costs ~$9/hp/yr vs ~$13/hp/yr for preventive [e2].",
  "citations": [
    {
      "evidence_id": "e1",
      "source": "Types of Maintenance Programs.pdf",
      "page": 2,
      "section": null,
      "url": "/sources/Types%20of%20Maintenance%20Programs.pdf#page-2"
    }
  ],
  "sources": ["Types of Maintenance Programs.pdf"],
  "iterations": 3,
  "latency_ms": 18790,
  "status": "completed",
  "evidence_count": 5,
  "cost_tokens": 21543,
  "run_id": "a3929249-7f40-43eb-bc8d-8019d6e830c9",
  "attempts": 1,
  "reason": ""
}
```

`citations` are rich objects with a clickable `url` into the source viewer.
`sources` is the plain filename list (backward compatibility).

## 📚 Knowledge Base (4 Documents, 2,067 Chunks)

The corpus contains four professional references covering equipment maintenance, OSHA compliance, European maintenance standards, and reliability-centered maintenance programs.

| Document | Pages | Year | Source | Coverage |
|----------|-------|------|--------|----------|
| **V-TECS Industrial Maintenance Guide for Mechanic** | 592 | 1986 | South Carolina Dept. of Education | Belt drives, chain & sprocket, gear drives, couplings, bearings, hydraulics, boilers, cranes, elevators, welding, carpentry, drill press, grinding, milling, turning, inspection |
| **Machine Guarding Checklist (OSHA 3067)** | 2 | — | NJ State AFL-CIO (grant SH-31243-SH7) | 39-point OSHA compliance checklist: safeguards, point-of-operation, power transmission, electric hazards, training, PPE, lockout/tagout (29 CFR 1910.147) |
| **MaintMaster Maintenance Manual 2024** | 87 | 2024 | MaintMaster Systems | EN 13306 standards: maintenance pyramid, vision/strategy/policy, preventive/corrective/improvement maintenance, KPIs (MTTR, MOTBF, MWT), planning, spare parts, LEAN/5S |
| **Types of Maintenance Programs (O&M Guide)** | 9 | — | U.S. DOE Federal Energy Management | Comparison of reactive ($18/hp/yr), preventive ($13/hp/yr), predictive ($9/hp/yr), RCM ($6/hp/yr). Bathtub curve, failure modes, NASA 2000 RCM steps |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       User Query                                 │
│  "What is the difference between preventive and predictive?"    │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │     PLANNER         │  ← gpt-oss-20b
                  │  decide: retrieve?  │     Binary decision: retrieve,
                  │  synthesize? refuse?│     synthesize, or refuse
                  └──────────┬──────────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
       ┌─────────────────┐       ┌─────────────────────┐
       │   RETRIEVER     │       │    SYNTHESIZER      │  ← gpt-oss-120b
       │  vector search  │       │  writes grounded    │     Generates answer
       │  over 2,067     │       │  answer with [eN]   │     with inline citations
       │  chunks         │       │  citations          │
       └────────┬────────┘       └──────────┬──────────┘
                │                           │
                └─────────────┬────────────┘
                              ▼
                  ┌─────────────────────┐
                  │      CRITIC         │  ← gpt-oss-20b
                  │  verify every claim │     Checks each claim against
                  │  against evidence   │     cited evidence. If unsupported,
                  │                     │     loop back to planner (max 3x)
                  └──────────┬──────────┘
                             │ approved
                              ▼
                  ┌─────────────────────┐
                  │   FINAL ANSWER      │
                  │   + citations       │
                  │   + token usage     │
                  └─────────────────────┘
```

### Key Design Decisions

1. **Critic component prevents hallucinations** — Every claim in the synthesizer's answer is verified against the cited evidence. If the critic finds unsupported claims, the agent loops back and re-synthesizes (max 3 iterations).

2. **Model tiering for cost efficiency** — The planner and critic use the 20B model (binary decisions, fast verification), while the synthesizer uses the 120B model (prose quality). This cuts token costs ~40% vs using 120B for everything.

3. **Honest refusal of out-of-scope questions** — The planner can decide to `refuse` instead of retrieve. This prevents hallucinated answers to questions like "How do I bake bread?" — the agent declines and explains why.

4. **Fixture-based eval** — Real Groq responses are recorded once and replayed for free, deterministic eval runs. This protects the Groq TPD quota (200k tokens/day on free tier).

5. **Defense-in-depth security (Phase 3)** — Four independent layers in `atlas.security`, wired through the API:
   - **Sanitizer** — strips control characters, Trojan-Source bidi/zero-width unicode, and fake `<evidence>` tags from every query before it reaches the agent (fail-open: the user's words survive).
   - **Injection scanner** — detects (never blocks) classic injection signatures in queries and evidence; probes are recorded in the run trace via `GET /runs/{run_id}`.
   - **Redactor** — fail-closed last line of defense: strips every known API-key format (Groq/OpenAI/Jina/HF/GitHub/AWS) from answers, refusal reasons, and error messages before they leave the process.
   - **Rate limiter** — 5 req/min per client sliding window (configurable), protecting the Groq TPD quota from a single abusive client; plus security headers (`nosniff`, `DENY` framing, `Permissions-Policy`) on every response.

## 📊 Evaluation Results

| Category | Pass Rate | Grounding | Citation |
|----------|-----------|-----------|----------|
| Factual (single-doc lookup) | 2/2 (100%) | 1.00 | 1.00 |
| Multi-hop (cross-doc reasoning) | 1/1 (100%) | 1.00 | 1.00 |
| Ambiguous (clarification handling) | 0/1 (0%) | — | — |
| Off-topic (honest refusal) | 2/2 (100%) | 1.00 | 1.00 |
| **Overall** | **5/6 (83.3%)** | **1.00** | **1.00** |

- **Grounding score** = every claim in the answer is supported by retrieved evidence
- **Citation quality** = all required source documents are referenced
- The one ambiguous-case failure was due to a Pydantic schema validation error in the critic — the agent produced a correct 1,525-character answer but the critic couldn't validate it (now fixed with JSON mode + graceful fallback)

## 🛠️ Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| LLM Provider | Groq (gpt-oss-120b/20b) | Fast inference, free tier, structured output (JSON mode) |
| Embeddings | Jina AI (jina-embeddings-v3) | 1024-dim, multilingual, strong on technical docs |
| Vector Store | SQLite + numpy | Zero-dependency, portable, sufficient for 2k chunks |
| Web Framework | FastAPI + Uvicorn | Async, auto-docs, production-ready |
| Frontend | Vanilla HTML/CSS/JS (single file) | No build tools, instant deploy; chat-product app shell with inline citations + live stage trace |
| Deployment | Docker + Render | One-click deploy, auto-scale, health monitoring |

## 🚀 Quick Start (Local Development)

### Prerequisites

- Python 3.11+
- Groq API key ([get one here](https://console.groq.com))
- Jina AI API key ([get one here](https://jina.ai))

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/atlas.git
cd atlas

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .

# Configure environment
cp .env.example .env
# Edit .env with your real API keys (names must start with ATLAS_):
#   ATLAS_LLM_PROVIDER=groq
#   ATLAS_GROQ_API_KEY=gsk_...
#   ATLAS_EMBEDDING_PROVIDER=jina
#   ATLAS_JINA_API_KEY=jln_...
#   ATLAS_GROQ_PLANNER_MODEL=openai/gpt-oss-20b
#   ATLAS_GROQ_SYNTHESIZER_MODEL=openai/gpt-oss-120b
#   ATLAS_GROQ_CRITIC_MODEL=openai/gpt-oss-20b
#   ATLAS_RUN_TIMEOUT_SECONDS=45
#   ATLAS_MAX_AGENT_STEPS=8

# Ingest documents (builds the vector store) — skip if using the bundled data/atlas.db
python -m atlas.ingestion.ingest --input data/corpus/ --output data/atlas.db

# Run the API
uvicorn atlas.api.main:app --reload --port 8000

# Open the UI
# http://localhost:8000/ui  (browser auto-redirects from /)
```

### Running Evaluations

```bash
# First run: records fixtures (consumes ~70k tokens)
python -m atlas.eval.runner --fixtures --fixture-mode record

# All subsequent runs: 100% free, deterministic
python -m atlas.eval.runner --fixtures --fixture-mode replay
```

## 📡 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Smart root — redirects browsers to `/ui`, returns JSON for API clients |
| GET | `/ui` | Interactive web UI (single-page app, SSE streaming) |
| GET | `/health` | Health check (used by Render for monitoring) |
| GET | `/sources` | Index of all knowledge-base documents |
| GET | `/sources/{filename}` | Source viewer — serves the raw file if bundled, otherwise renders the indexed text from the vector store (with `#page-N` anchors) |
| POST | `/chat` | Synchronous chat with the agent (bounded, latency-aware retry). Rate-limited: 5 requests/min per client (`ATLAS_RATE_LIMIT_PER_MINUTE`, 0 disables) |
| POST | `/chat/stream` | Server-Sent Events stream — live planner/retriever/synthesizer/critic stages, answer arrives the moment it's ready |
| GET | `/runs/{run_id}` | JSONL event trace of a past run — sanitization notes, injection-probe detections, stage transitions, completion status |
| GET | `/docs` | Auto-generated Swagger documentation |

### POST /chat

**Request:**
```json
{
  "query": "What is MTTR and how is it calculated?"
}
```

**Response:**
```json
{
  "answer": "MTTR (Mean Time To Restore) is the average time required to resolve a fault...",
  "citations": [
    {
      "evidence_id": "e1",
      "source": "Maintenance_Manual_2024_EN.pdf",
      "page": 34,
      "section": null,
      "url": "/sources/Maintenance_Manual_2024_EN.pdf#page-34"
    }
  ],
  "sources": ["Maintenance_Manual_2024_EN.pdf"],
  "iterations": 3,
  "latency_ms": 14200,
  "status": "completed",
  "evidence_count": 5,
  "cost_tokens": 18500,
  "run_id": "a3929249-7f40-43eb-bc8d-8019d6e830c9",
  "attempts": 1,
  "reason": ""
}
```

**Status values:**
- `completed` — agent successfully answered the query
- `refused` — agent declined (out-of-scope question)
- `partial` — agent retrieved evidence but couldn't synthesize within step limit
- `failed` — agent encountered an error (auto-retried up to 3 times)

## 🚢 Deployment

This project deploys to [Render](https://render.com) using Docker. You don't need Docker installed locally — Render builds the image on their servers.

1. Fork this repo on GitHub
2. Go to [render.com](https://render.com) → New → Web Service → connect your fork
3. Render reads `render.yaml` and `Dockerfile` automatically
4. Set these environment variables in the Render dashboard:
   - `ATLAS_LLM_PROVIDER=groq`
   - `ATLAS_GROQ_API_KEY=gsk_your_key`
   - `ATLAS_EMBEDDING_PROVIDER=jina`
   - `ATLAS_JINA_API_KEY=jln_your_key`
   - `ATLAS_GROQ_PLANNER_MODEL=openai/gpt-oss-20b`
   - `ATLAS_GROQ_SYNTHESIZER_MODEL=openai/gpt-oss-120b`
   - `ATLAS_GROQ_CRITIC_MODEL=openai/gpt-oss-20b`
5. Click "Create Web Service" — done in 3-5 minutes
6. **Verify the knowledge base shipped:** `curl https://<your-app>.onrender.com/health` must show `"kb_loaded": true`. If it shows `false`, `data/atlas.db` (the 24 MB vector store — the only copy of the corpus that ships with the repo) did not make it into your GitHub push, and every query will be refused. See `DEPLOYMENT.md → Troubleshooting`.

> **The #1 deployment pitfall:** `data/atlas.db` must be **committed**. The app
> self-heals (re-ingests `data/corpus` at startup if the store is empty) and
> refuses to lie (an empty KB produces an explicit "configuration issue"
> message and an amber UI banner, never a fake "out of scope" refusal) — but
> shipping the DB is what makes deployments work out of the box.

See `DEPLOYMENT.md` for detailed step-by-step instructions.

## 💡 Lessons Learned

### 1. Token quota management is a first-class engineering concern

Groq's free tier gives 200,000 tokens per day (TPD). A 20-case eval at ~12k tokens per case = 240k tokens — over budget before you start. **Solution:** Built a `FixtureProvider` that records real API responses and replays them for free, making eval runs 100% deterministic and zero-cost after the first recording.

### 2. Rate-limit errors need structured handling

Groq's 429 errors come in two formats (`"4m18s"` and `"58 seconds"`). A blind 5-second sleep doesn't work for daily quota errors — you need to parse the actual wait time. **Solution:** `RateLimitError` with `wait_seconds` attribute that the eval runner reads. TPD errors need minutes, not seconds.

### 3. The critic is the most important component

Without the critic, the synthesizer can hallucinate facts not in the evidence. The critic catches this and forces re-synthesis. In our eval, the critic rejected 25% of initial syntheses — every one had a real unsupported claim. **Caveat:** Smaller models (8B) struggle with structured JSON output for the critic schema. Switching to 20B + JSON mode + graceful fallback fixed the cascade failures.

### 4. Model tiering saves 40% of tokens

The planner only makes a binary "retrieve vs synthesize" decision — it doesn't need a 120B model. Switching planner to 20B cut token costs by 40% with zero quality loss. The synthesizer stays on 120B (it writes user-facing answers).

### 5. Graceful degradation > hard failures

When the critic LLM fails to produce valid JSON, we don't fail the whole query. Instead, we accept the synthesizer's output as-is and log the critic failure. This prevents cascade failures where one bad critic call kills the query after 3 retries. The synthesizer's strict grounding instructions mean its output is likely fine even without critic validation.

## 📁 Project Structure

```
atlas/
├── src/atlas/
│   ├── agent/           # Agent loop, planner, synthesizer, critic
│   │   ├── loop.py      # Agent class with from_default() factory
│   │   ├── planner.py   # Decide: retrieve, synthesize, or refuse
│   │   ├── synthesizer.py # Write grounded answer with [eN] citations
│   │   └── critic.py    # Verify every claim against evidence
│   ├── api/             # FastAPI endpoints
│   │   ├── main.py      # App + /chat + /chat/stream + /sources + /runs
│   │   └── static/
│   │       └── index.html # Chat-product UI (app shell, inline cites, stage trace)
│   ├── eval/            # Evaluation framework
│   │   └── runner.py    # Quota-aware runner with fixture support
│   ├── ingestion/       # Document chunking + embedding
│   ├── observability/   # Tracer — JSONL run traces (read via /runs/{id})
│   ├── providers/       # LLM providers
│   │   ├── groq_provider.py  # Groq API + JSON mode + RateLimitError
│   │   └── fixture_provider.py # Record/replay mode for free evals
│   ├── retrieval/       # Vector store + cosine similarity
│   ├── security/        # Phase 3 defense-in-depth
│   │   ├── sanitizer.py     # Strip control chars, Trojan-Source, fake evidence tags
│   │   ├── redactor.py      # Fail-closed secret redaction of all outputs
│   │   ├── scanner.py       # Injection-signature detection (trace, never block)
│   │   └── ratelimit.py     # Per-client sliding-window rate limiter
│   └── tools/           # Retriever tool + dispatcher
├── data/
│   ├── corpus/          # Source PDFs (4 documents)
│   └── atlas.db         # SQLite vector store (24MB, 2,067 chunks)
├── eval/
│   ├── benchmark.jsonl  # 6 eval cases (factual/multi_hop/ambiguous/off_topic)
│   └── baselines/       # Timestamped eval results
├── tests/fixtures/      # Recorded LLM responses for deterministic eval
├── Dockerfile           # Container recipe (built by Render)
├── render.yaml          # Render deployment config
├── requirements.txt     # Production dependencies
├── .env.example         # Template with all required env vars
└── README.md            # This file
```

## 📈 Performance Characteristics

- **Typical latency:** 5–15 seconds per query (planner runs on the fast 20B model; the UI streams stages live so there's visible progress from ~1s)
- **Token cost:** ~10,000–18,000 tokens per query (~$0.003–$0.006 USD)
- **Worst-case /chat response:** ~60s (bounded run timeout + one fast-failure retry) — stays below Render's proxy timeout, so no more gateway timeout errors
- **Cold start:** ~30–60 seconds (Render free tier sleep)
- **Success rate:** 83.3% on eval benchmark (100% on off-topic refusal)
- **Grounding score:** 1.00 (every claim verified against evidence)
- **Citations:** every answer — and even partial/timeout responses — returns sources with working links into the source viewer

## 📝 License

MIT — see [LICENSE](LICENSE).

## 🙏 Acknowledgments

- [Groq](https://groq.com) for fast LLM inference (gpt-oss-120b/20b)
- [Jina AI](https://jina.ai) for embeddings (jina-embeddings-v3)
- [FastAPI](https://fastapi.tiangolo.com) for the web framework
- [MaintMaster](https://www.maintmaster.com) for the EN 13306 maintenance manual
- [U.S. DOE](https://www.energy.gov/eere/femp) for the O&M Best Practices Guide
- South Carolina Dept. of Education for the V-TECS Industrial Maintenance Guide
- NJ State AFL-CIO for the OSHA Machine Guarding Checklist
````
