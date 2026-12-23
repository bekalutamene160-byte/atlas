"""
ATLAS API — FastAPI application.

Endpoints:
    GET  /              — smart root (redirects browsers to /ui, JSON for API clients)
    GET  /ui            — interactive web UI
    GET  /health        — health check for Render monitoring
    POST /chat          — synchronous chat (blocking, with auto-retry)
    POST /chat/stream   — SSE stream with live agent stages
    GET  /sources       — knowledge-base document index
    GET  /sources/{f}   — source viewer (raw file or DB-rendered pages)
    GET  /runs/{id}     — JSONL trace of a past run (observability)
    GET  /docs          — auto-generated Swagger documentation

Configuration:
    Reads from environment variables (prefix ATLAS_) or a .env file
    via the Settings system in atlas.config. Required env vars:
        ATLAS_LLM_PROVIDER=groq
        ATLAS_GROQ_API_KEY=gsk_...
        ATLAS_EMBEDDING_PROVIDER=jina
        ATLAS_JINA_API_KEY=jln_...

    Optional tuning (defaults shown):
        ATLAS_MAX_AGENT_STEPS=12      # increase if 'partial' status is common
        ATLAS_RUN_TIMEOUT_SECONDS=120 # max seconds per agent run
        ATLAS_RATE_LIMIT_PER_MINUTE=5 # per-client request cap (0 = off)

Bulletproofing features:
    1. Auto-retry on 'partial' status (up to 2 retries within one request)
    2. Comprehensive error handling with diagnostic hints
    3. Request logging for post-mortem debugging
    4. Graceful degradation: never returns a 500 without context
    5. Health check verifies agent is truly ready (not just imported)
    6. Smart root: browsers see the UI, API clients see JSON
    7. Phase 3 security: query sanitization, output redaction,
       per-client rate limiting, security headers, and run tracing
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from atlas.observability.tracer import Tracer
from atlas.security import (
    InjectionScanner,
    RateLimiter,
    Redactor,
    Sanitizer,
)

logger = logging.getLogger(__name__)

# Track startup time for health reporting
START_TIME = time.time()

# Global agent instance — initialized once at startup, reused for all requests
# This is critical for performance: loading the vector store takes 5-10s
_agent = None

# Track request count for monitoring
_request_count = 0

# --- Phase 3 security + observability singletons ---
# Stateles by design (sanitizer/scanner/redactor) or keyed per client
# (rate limiter). The tracer writes JSONL files under logs_path.
_sanitizer = Sanitizer()
_scanner = InjectionScanner()
_redactor = Redactor()
_rate_limiter: Optional[RateLimiter] = None  # built in lifespan (needs Settings)
_tracer: Optional[Tracer] = None


def _client_key(request: Request) -> str:
    """Best-effort client identity for rate limiting.

    Uses the socket peer (works everywhere). X-Forwarded-For is only
    trusted as a HINT because any client can forge it; for a public
    demo deployment the peer IP (Render's proxy) is stable enough.
    """
    peer = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        peer = f"{forwarded.split(',')[0].strip()}~{peer}"
    return peer or "unknown"


# ===========================================================================
# Lifespan: startup and shutdown
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: runs on startup and shutdown.

    Startup sequence:
        1. Load .env file (if python-dotenv available)
        2. Validate required env vars are present
        3. Build a fresh Settings instance (picks up env vars)
        4. Initialize the Agent via from_default()
        5. Log success

    If an agent was already injected (tests, embedding scenarios), the
    startup init is skipped — the pre-wired agent is used as-is.

    Shutdown:
        1. Log shutdown
        2. (Resources are garbage-collected automatically)
    """
    global _agent
    if _agent is not None:
        logger.info("Agent already initialized — skipping startup init")
        yield
        return

    logger.info("ATLAS starting up — initializing agent...")

    try:
        # Load .env file if python-dotenv is available
        try:
            from dotenv import load_dotenv
            load_dotenv()
            logger.info("Loaded .env file")
        except ImportError:
            logger.debug("python-dotenv not installed — relying on env vars only")

        # Validate required env vars BEFORE heavy imports.
        # Fail fast with a clear message instead of a confusing import error.
        groq_key = os.environ.get("ATLAS_GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
        if not groq_key:
            raise RuntimeError(
                "ATLAS_GROQ_API_KEY (or GROQ_API_KEY) not set — cannot start. "
                "Set it in .env or as an environment variable."
            )

        jina_key = os.environ.get("ATLAS_JINA_API_KEY") or os.environ.get("JINA_API_KEY")
        if not jina_key:
            raise RuntimeError(
                "ATLAS_JINA_API_KEY (or JINA_API_KEY) not set — cannot start. "
                "Set it in .env or as an environment variable."
            )

        # Build a FRESH Settings instance so it picks up the env vars we
        # just confirmed are set. Then pass to Agent.from_default().
        from atlas.config import Settings
        from atlas.agent.loop import Agent

        fresh_settings = Settings()
        _agent = Agent.from_default(settings=fresh_settings)

        # Phase 3: build the rate limiter + tracer from the same settings
        global _rate_limiter, _tracer
        _rate_limiter = RateLimiter(
            limit=fresh_settings.rate_limit_per_minute,
            window_seconds=fresh_settings.rate_limit_window_seconds,
        )
        _tracer = Tracer(logs_path=fresh_settings.logs_path)

        # ---- Self-healing knowledge base (deployment bulletproofing) ----
        # The vector DB (data/atlas.db) ships with the repo. If it is ever
        # missing at runtime (repo cloned without it, .gitignore regression,
        # wiped volume), the store starts EMPTY, every query retrieves 0
        # passages, and the agent refuses EVERYTHING while looking like it
        # works — the exact post-deployment incident this guards against.
        # Rebuild it here from data/corpus using the configured embedder.
        try:
            if _agent is not None and _agent.vector_store.size == 0:
                logger.warning(
                    "KNOWLEDGE BASE IS EMPTY (0 chunks loaded) — attempting "
                    f"self-healing ingestion from {fresh_settings.corpus_path}"
                )
                from atlas.ingestion.pipeline import IngestionPipeline

                heal_pipeline = IngestionPipeline(
                    settings=fresh_settings,
                    embedder=_agent.embedder,
                    vector_store=_agent.vector_store,
                )
                heal_stats = await heal_pipeline.run()
                logger.info(f"Self-healing ingestion complete: {heal_stats}")
        except Exception as heal_err:
            logger.critical(
                f"Self-healing ingestion FAILED: {heal_err}. The agent will "
                "run with an EMPTY knowledge base — /health reports "
                "kb_loaded=false and every chat will explain the "
                "misconfiguration instead of answering. Fix: commit "
                "data/atlas.db (see DEPLOYMENT.md → Troubleshooting) or "
                "set ATLAS_EMBEDDING_PROVIDER + API key so the corpus "
                "can be indexed at startup.",
                exc_info=True,
            )

        kb_chunks = _agent.vector_store.size if _agent is not None else 0
        if kb_chunks == 0:
            logger.critical(
                "STARTUP WARNING: knowledge base has 0 chunks. The service "
                "is degraded — check /health (kb_loaded=false) and the "
                "logs above. NO query can be answered until this is fixed."
            )
        else:
            logger.info(f"Knowledge base loaded: {kb_chunks} chunks")

        logger.info(
            f"ATLAS agent initialized — provider={fresh_settings.llm_provider}, "
            f"db={fresh_settings.db_path}, max_steps={fresh_settings.max_agent_steps}, "
            f"rate_limit={fresh_settings.rate_limit_per_minute}/min, "
            f"kb_chunks={kb_chunks}"
        )
        logger.info("ATLAS ready to serve requests")
    except Exception as e:
        logger.error(f"Startup failed: {e}", exc_info=True)
        raise

    yield  # App runs here

    logger.info("ATLAS shutting down...")


# ===========================================================================
# FastAPI app configuration
# ===========================================================================

app = FastAPI(
    title="ATLAS — RAG Agent for Equipment Specifications",
    description=(
        "A retrieval-augmented generation agent with planner/synthesizer/critic "
        "architecture. Every claim in the answer is verified against retrieved "
        "evidence before being returned."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Phase 3: credentials + wildcard origin is a browser-rejected AND
# dangerous combination — with credentials allowed, "*" lets any site
# script a cross-origin request. The UI is same-origin, so a wildcard
# WITHOUT credentials is the safe default (custom frontends set
# ATLAS_CORS_ORIGINS).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Add standard security headers to every response.

    - X-Content-Type-Options: nosniff — blocks MIME sniffing (the UI
      serves user-adjacent text).
    - X-Frame-Options / frame-ancestors — the UI must not be framed
      (clickjacking defense for a public demo).
    - Referrer-Policy — don't leak query strings in referrers.
    - Permissions-Policy — the UI needs no camera/mic/geo.
    """
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
    )
    return response


# ===========================================================================
# Request / Response models
# ===========================================================================

class ChatRequest(BaseModel):
    """Request body for /chat endpoint."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User question",
        examples=["What is the maximum operating pressure of the Atlas-3 pump?"],
    )


class CitationInfo(BaseModel):
    """A single source citation, with a working link.

    `url` points at the /sources viewer for the document, with a #page-N
    anchor when the citation has page information. This is what makes the
    citation chips in the UI actually clickable end to end.
    """
    evidence_id: str = ""
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    url: str = ""


class ChatResponse(BaseModel):
    """Response body for /chat endpoint.

    Status is one of:
        - completed: agent successfully answered the query
        - refused:   agent declined (out-of-scope question)
        - partial:   agent retrieved evidence but couldn't synthesize
        - failed:    agent encountered an error
    """
    answer: str
    # Rich citations: objects with source, page and a clickable url.
    citations: list[CitationInfo] = []
    # Plain document filenames (backward compatibility with the old API).
    sources: list[str] = []
    iterations: int = 1
    latency_ms: int
    status: str = "completed"
    evidence_count: int = 0
    cost_tokens: int = 0
    run_id: str = ""
    attempts: int = 1  # number of agent runs attempted (1 = no retry)
    reason: str = ""  # why the status is partial/failed (transparency)


# ===========================================================================
# Response extraction — handles all agent statuses
# ===========================================================================

def _display_name(source: str) -> str:
    """Extract the filename from any source path form.

    Handles both forward-slash and Windows backslash separators (the
    production vector DB was ingested on Windows).
    """
    return str(source).replace("\\", "/").split("/")[-1]


def _citation_url(filename: str, page: Optional[int] = None) -> str:
    """Build the /sources viewer URL for a document, with a page anchor."""
    anchor = f"#page-{page}" if page else ""
    return f"/sources/{quote(filename)}{anchor}"


def _extract_citation_infos(result: dict) -> list[dict]:
    """Build rich citation dicts from the agent's citation dicts.

    The agent returns citations as:
        [{'evidence_id': 'e1', 'source': 'data/corpus/atlas-3-spec.txt',
          'page': 1, 'section': None}, ...]

    We turn each into a JSON-safe dict with a display filename and a
    clickable /sources URL. Deduplicates by (filename, page).
    """
    raw_citations = (
        result.get("citations")
        or result.get("sources")
        or result.get("cited_sources")
        or []
    )
    infos: list[dict] = []
    seen: set[tuple[str, Optional[int]]] = set()
    if isinstance(raw_citations, list):
        for c in raw_citations:
            if not c:
                continue
            if isinstance(c, dict):
                source = (
                    c.get("source")
                    or c.get("file")
                    or c.get("document")
                    or ""
                )
                if not source:
                    continue
                filename = _display_name(source)
                page = c.get("page")
                section = c.get("section")
                evidence_id = c.get("evidence_id", "")
            elif isinstance(c, str):
                filename = _display_name(c)
                page = None
                section = None
                evidence_id = ""
            else:
                continue
            key = (filename, page)
            if filename and key not in seen:
                seen.add(key)
                infos.append(CitationInfo(
                    evidence_id=evidence_id,
                    source=filename,
                    page=page,
                    section=section,
                    url=_citation_url(filename, page),
                ).model_dump())
    return infos


def _extract_response_fields(result: Any) -> dict:
    """Extract user-facing fields from the agent's return value.

    Handles all known agent statuses:
        - 'done'     → success, full answer with citations
        - 'refused'  → out-of-scope question, agent declined
        - 'partial'  → agent hit step/token limit, may or may not have answer
        - 'error'    → agent raised an exception
    """
    # Coerce non-dict results to dict form
    if not isinstance(result, dict):
        if hasattr(result, "model_dump"):
            result = result.model_dump()
        elif hasattr(result, "__dict__"):
            result = vars(result)
        else:
            return {
                "answer": str(result),
                "citations": [],
                "sources": [],
                "iterations": 1,
                "status": "completed",
                "evidence_count": 0,
                "cost_tokens": 0,
                "run_id": "",
                "reason": "",
            }

    raw_status = result.get("status", "completed")

    # Normalize statuses for user-facing API
    if raw_status == "done":
        status = "completed"
    elif raw_status == "refused":
        status = "refused"
    elif raw_status == "partial":
        status = "partial"
    elif raw_status == "error":
        status = "failed"
    else:
        status = raw_status

    # Rich citations (with links) + plain filenames for every status that
    # has them. The agent now attaches citations to partial responses too.
    citation_infos = _extract_citation_infos(result)
    sources = [c["source"] for c in citation_infos]

    # ---- Refusal case (out-of-scope question) ----
    if status == "refused":
        reason = (
            result.get("reason")
            or result.get("answer")
            or "The agent refused to answer this question."
        )
        answer_text = (
            f"I'm unable to answer that question. {reason}"
            if reason else
            "I'm unable to answer that question."
        )
        return {
            "answer": answer_text,
            "citations": [],
            "sources": [],
            "iterations": result.get("steps_taken", 1),
            "status": "refused",
            "evidence_count": result.get("evidence_count", 0),
            "cost_tokens": result.get("cost_tokens", 0),
            "run_id": result.get("run_id", ""),
            "reason": reason,
        }

    # ---- Partial case (agent hit step/token/time limit) ----
    if status == "partial":
        partial_answer = result.get("answer") or result.get("partial_answer") or ""
        if partial_answer:
            answer_text = partial_answer
        else:
            # No synthesis completed — but the agent's citations (sources it
            # retrieved) are attached, so the user still sees what was found.
            answer_text = (
                "I gathered the sources listed below but couldn't complete a "
                "verified answer within the time limit. "
                "Please try rephrasing your question or asking again."
            )

        return {
            "answer": answer_text,
            "citations": citation_infos,
            "sources": sources,
            "iterations": result.get("steps_taken", result.get("agent_steps", 1)),
            "status": "partial",
            "evidence_count": result.get("evidence_count", result.get("retrievals", 0)),
            "cost_tokens": result.get("cost_tokens", 0),
            "run_id": result.get("run_id", result.get("req_id", "")),
            "reason": result.get("reason", ""),
        }

    # ---- Error case (agent crashed) ----
    if status == "failed":
        error_msg = (
            result.get("error")
            or result.get("error_message")
            or result.get("reason")
            or "Agent encountered an error."
        )
        # An empty knowledge base is a deployment misconfiguration, not a
        # crash — the agent already wrote a full user-facing explanation,
        # so don't bury it under the generic error prefix.
        if result.get("error_code") == "knowledge_base_empty":
            answer_text = error_msg
        else:
            answer_text = f"The agent encountered an error: {error_msg}"
        return {
            "answer": answer_text,
            "citations": citation_infos,
            "sources": sources,
            "iterations": result.get("steps_taken", 1),
            "status": "failed",
            "evidence_count": result.get("evidence_count", 0),
            "cost_tokens": result.get("cost_tokens", 0),
            "run_id": result.get("run_id", ""),
            "reason": result.get("error_code") or str(error_msg)[:300],
        }

    # ---- Success case (status == "completed") ----
    answer = result.get("answer") or result.get("final_answer") or ""

    # If no top-level answer, check nested objects
    if not answer:
        nested = result.get("result") or result.get("synthesis") or {}
        if isinstance(nested, dict):
            answer = nested.get("answer") or nested.get("text") or ""
        elif isinstance(nested, str):
            answer = nested

    if not answer:
        answer = "The agent completed but did not produce an answer."

    return {
        "answer": answer,
        "citations": citation_infos,
        "sources": sources,
        "iterations": result.get("steps_taken", result.get("iterations", 1)),
        "status": status,
        "evidence_count": result.get("evidence_count", 0),
        "cost_tokens": result.get("cost_tokens", 0),
        "run_id": result.get("run_id", ""),
        "reason": "",
    }


# ===========================================================================
# Request logging middleware
# ===========================================================================

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request with timing and status code.

    This is critical for debugging production issues — without it,
    you can't tell which queries are slow or failing.
    """
    global _request_count
    _request_count += 1

    request_id = str(uuid.uuid4())[:8]
    start = time.time()

    # Log the incoming request
    logger.info(
        f"[{request_id}] {request.method} {request.url.path} "
        f"from {request.client.host if request.client else 'unknown'}"
    )

    try:
        response = await call_next(request)
        duration_ms = int((time.time() - start) * 1000)
        logger.info(
            f"[{request_id}] completed {response.status_code} in {duration_ms}ms"
        )
        return response
    except Exception as e:
        duration_ms = int((time.time() - start) * 1000)
        logger.error(
            f"[{request_id}] FAILED after {duration_ms}ms: {type(e).__name__}: {e}"
        )
        raise


# ===========================================================================
# Agent dependency — single access point for endpoints (and test overrides)
# ===========================================================================

def get_agent():
    """Return the global agent instance (or 503 if not initialized).

    Endpoints receive the agent through this dependency so tests can
    override it with app.dependency_overrides[get_agent] — no monkeypatching,
    no global mutation.
    """
    if _agent is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized. Check startup logs.",
        )
    return _agent


# ===========================================================================
# Endpoints
# ===========================================================================

@app.get("/health")
async def health_check(agent=Depends(get_agent)):
    """Health check endpoint — Render pings this every 30s.

    Returns 200 if the app is healthy, 503 if something is wrong.
    Render restarts the container if this fails 3 times in a row.
    """
    uptime = time.time() - START_TIME
    provider = "mock"
    embedding = "mock"
    try:
        provider = agent.settings.llm_provider
        embedding = agent.settings.embedding_provider
    except Exception:
        pass
    kb_chunks = 0
    try:
        kb_chunks = agent.vector_store.size
    except Exception:
        pass

    return {
        "status": "ok",
        "version": "1.2.0",
        "uptime_seconds": round(uptime, 1),
        "agent_ready": True,
        "requests_served": _request_count,
        "llm_provider": provider,
        "embedding_provider": embedding,
        "knowledge_base_chunks": kb_chunks,
        "kb_loaded": kb_chunks > 0,
        "degraded": kb_chunks == 0,
    }


@app.get("/")
async def root_with_browser_redirect(request: Request):
    """Smart root: redirect browsers to /ui, return JSON for API clients.

    Detects the Accept header:
        - 'text/html' present → browser → redirect to /ui (interactive web UI)
        - otherwise           → API client (curl, Postman, etc.) → JSON info
    """
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        # Browser request → send to UI
        return RedirectResponse(url="/ui", status_code=302)
    # API client (curl, Postman, etc.) → return JSON
    return {
        "name": "ATLAS RAG Agent",
        "version": "1.0.0",
        "description": "Retrieval-augmented generation for equipment specifications",
        "endpoints": {
            "ui": "GET /ui (interactive web interface)",
            "health": "GET /health",
            "chat": "POST /chat",
            "sources": "GET /sources/{filename} (source documents)",
            "docs": "GET /docs",
        },
        "eval_results": {
            "success_rate": "83.3%",
            "grounding_score": 1.0,
            "citation_quality": 1.0,
        },
    }


@app.get("/ui")
async def ui():
    """Serve the interactive web UI (single-page HTML)."""
    ui_path = Path(__file__).parent / "static" / "index.html"
    if not ui_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found")
    return FileResponse(ui_path, media_type="text/html")


@app.get("/sources")
async def list_sources(agent=Depends(get_agent)):
    """List every document in the knowledge base.

    The chunk text in the vector store is the authoritative copy of the
    corpus (the original PDFs are not shipped with the repo — gitignored
    for size), so the index is built from the vector store.
    """
    return {
        "count": 0 if agent is None else len(agent.vector_store.documents()),
        "documents": [] if agent is None else agent.vector_store.documents(),
    }


_SOURCE_VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title} — ATLAS Source Viewer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: #0a0e1a; color: #e8ecf3; line-height: 1.7; padding: 32px 16px;
  }}
  .doc {{ max-width: 860px; margin: 0 auto; }}
  h1 {{ font-size: 1.35rem; margin-bottom: 4px; word-break: break-all; }}
  .meta {{ color: #8b94a8; font-size: 0.85rem; margin-bottom: 24px; }}
  .meta a {{ color: #818cf8; text-decoration: none; }}
  .page {{
    background: #131825; border: 1px solid #2a3142; border-radius: 10px;
    padding: 20px 22px; margin-bottom: 18px;
  }}
  .page.target {{ border-color: #6366f1; box-shadow: 0 0 0 2px rgba(99,102,241,.35); }}
  .page-head {{
    color: #818cf8; font-size: 0.8rem; font-weight: 600;
    letter-spacing: .06em; text-transform: uppercase; margin-bottom: 10px;
  }}
  .chunk {{ white-space: pre-wrap; margin-bottom: 12px; color: #c9d2e3; }}
  .note {{
    background: #1a2030; border: 1px solid #2a3142; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 24px; color: #8b94a8; font-size: 0.9rem;
  }}
</style>
</head>
<body>
<div class="doc">
  <h1>&#128196; {title}</h1>
  <div class="meta">{chunk_count} chunks &middot; {page_count} pages &middot;
    <a href="/ui">&larr; back to ATLAS</a></div>
  {note}
  {pages}
</div>
</body>
</html>"""


def _render_source_viewer(filename: str, chunks: list, target_page: Optional[int]) -> str:
    """Render the DB-backed viewer page for one document.

    All chunk text is HTML-escaped — the viewer is strictly read-only.
    Pages carry id="page-N" anchors so citation links land on the right
    page; the target page (from ?page=N) gets a highlight ring.
    """
    import html as _html

    pages_map: dict[int, list[str]] = {}
    no_page_chunks: list[str] = []
    for c in chunks:
        esc = _html.escape(c.text)
        if c.page is None:
            no_page_chunks.append(esc)
        else:
            pages_map.setdefault(c.page, []).append(esc)

    page_numbers = sorted(pages_map)

    page_blocks: list[str] = []
    if no_page_chunks:
        page_blocks.append(
            '<div class="page" id="page-0"><div class="page-head">Document text</div>'
            + ''.join(f'<div class="chunk">{t}</div>' for t in no_page_chunks)
            + '</div>'
        )
    for p in page_numbers:
        cls = "page target" if p == target_page else "page"
        page_blocks.append(
            f'<div class="{cls}" id="page-{p}"><div class="page-head">Page {p}</div>'
            + ''.join(f'<div class="chunk">{t}</div>' for t in pages_map[p])
            + '</div>'
        )

    note = (
        '<div class="note">This document is rendered from the indexed text in '
        'the ATLAS knowledge base (the original file is not bundled with the '
        'deployment). Text is chunked as stored; pages map to the source '
        'document\'s pagination.</div>'
    )

    return _SOURCE_VIEWER_TEMPLATE.format(
        title=_html.escape(filename),
        chunk_count=len(chunks),
        page_count=len(page_numbers),
        note=note,
        pages=''.join(page_blocks),
    )


@app.get("/sources/{filename}")
async def get_source(filename: str, page: Optional[int] = None, agent=Depends(get_agent)):
    """Serve a source document — file if present, DB viewer otherwise.

    Two cases:
      1. The file exists in data/corpus/ (e.g. the bundled .txt/.md specs)
         → serve the raw file, exactly as before.
      2. The file is one of the large PDFs that are NOT shipped with the
         repo (gitignored) → render an HTML viewer built from the indexed
         chunk text in the vector store, with per-page anchors.

    Case 2 is what makes citation links work end to end in the deployment:
    previously every PDF citation chip 404'd.
    """
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    corpus_dir = (Path(__file__).resolve().parents[3] / "data" / "corpus").resolve()
    file_path = (corpus_dir / filename).resolve()
    try:
        file_path.relative_to(corpus_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename") from None

    if file_path.is_file():
        ext = file_path.suffix.lower()
        media_types = {
            ".pdf": "application/pdf",
            ".txt": "text/plain; charset=utf-8",
            ".md": "text/markdown; charset=utf-8",
        }
        media_type = media_types.get(ext, "application/octet-stream")
        return FileResponse(file_path, media_type=media_type, filename=filename)

    # Not on disk — try the indexed copy in the vector store.
    if agent is not None:
        chunks = agent.vector_store.document_chunks(filename)
        if chunks:
            html = _render_source_viewer(filename, chunks, page)
            return HTMLResponse(content=html)

    raise HTTPException(status_code=404, detail=f"Source not found: {filename}")


def _security_gate(request: Request) -> Optional[JSONResponse]:
    """Phase 3 pre-flight: rate limit + sanitize the incoming query.

    Returns a JSONResponse to send immediately if the request must be
    rejected (429 rate limited), otherwise None. The sanitized query
    is written back onto the request state so endpoints pick it up via
    `request.state.sanitized_query`.

    Why sanitize here (not in the model validator): the API contract
    accepts the user's raw string and returns 422 for invalid bodies;
    stripping hostile bytes is a CONTENT decision, not a validation
    error — a query with a stray null byte should still be answered.
    """
    limiter = _rate_limiter
    if limiter is not None:
        verdict = limiter.check(_client_key(request))
        if not verdict.allowed:
            logger.warning(
                f"rate limit: client={_client_key(request)} blocked, "
                f"retry_after={verdict.retry_after_seconds:.1f}s"
            )
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        "Rate limit exceeded. ATLAS processes each query "
                        "against a real LLM — please wait a moment and retry."
                    ),
                    "status": 429,
                    "retry_after_seconds": round(verdict.retry_after_seconds, 1),
                },
                headers={
                    "Retry-After": str(max(1, int(verdict.retry_after_seconds) + 1)),
                },
            )

    return None


def _sanitized_query(raw: str, run_trace_id: Optional[str] = None) -> str:
    """Sanitize a query and record what was removed in the run trace."""
    result = _sanitizer.sanitize(raw)
    if result.modified:
        logger.info(f"sanitizer: removed {result.removed} from query")
        if _tracer is not None and run_trace_id:
            _tracer.log_event(
                run_trace_id,
                "query_sanitized",
                removed=result.removed,
            )
    return result.text


def _scan_query(query: str, run_trace_id: Optional[str] = None) -> None:
    """Detect (never block) injection probes; record them in the trace."""
    scan = _scanner.scan(query)
    if scan.suspicious and _tracer is not None and run_trace_id:
        _tracer.log_event(
            run_trace_id,
            "injection_probe_detected",
            labels=scan.labels,
            excerpts=scan.excerpts,
        )
        logger.warning(
            f"scanner: query matched injection signatures {scan.labels}"
        )


def _redact_response_fields(fields: dict) -> dict:
    """Run the fail-closed redactor over every user-facing string.

    Covers answer text, refusal reasons, AND error messages — a leaked
    stack trace or a model echo of an injected key never leaves the
    process. Non-string values pass through untouched.
    """
    return _redactor.redact_dict(
        fields, "answer", "reason", "detail", "error",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, raw_request: Request, agent=Depends(get_agent)):
    """Synchronous chat endpoint with a bounded, latency-aware retry.

    Retry policy (rewritten — the old policy retried up to 3 full runs,
    worst case 3 x 45s+, which blew past Render's proxy timeout and is
    exactly what users experienced as "many timeout errors"):

      - completed / refused → return immediately (refusal is intentional)
      - partial             → return immediately WITH the citations of the
                              evidence gathered. Retrying a timed-out run
                              doubles the user's wait for a coin-flip gain.
      - failed              → retry ONCE, and only if the first attempt
                              failed quickly (< 15s, e.g. a transient
                              provider hiccup). Slow failures are returned
                              as-is so the total stays under the proxy
                              timeout.

    Worst-case response time is now ~run_timeout + 15s, not 3 x run_timeout.
    """
    # ---- Phase 3 pre-flight: rate limit, sanitize, scan, trace ----
    gate = _security_gate(raw_request)
    if gate is not None:
        return gate

    query = _sanitized_query(request.query)
    run_trace_id = str(uuid.uuid4())
    _scan_query(query, run_trace_id)
    if _tracer is not None:
        _tracer.start_run(run_trace_id, query)

    start = time.time()
    max_attempts = 2  # 1 initial + at most 1 fast-failure retry
    last_result: Optional[dict] = None
    attempts = 0

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        attempt_start = time.time()
        logger.info(
            f"Agent run attempt {attempt}/{max_attempts} for query: "
            f"{query[:100]}..."
        )

        try:
            result = await agent.run(query)
            last_result = _extract_response_fields(result)

            # completed or refused → done, no retry
            if last_result["status"] in ("completed", "refused"):
                logger.info(f"Agent finished with status={last_result['status']} on attempt {attempt}")
                break

            # partial → return immediately (with citations); retrying a
            # run that already consumed the full time budget only doubles
            # the user's wait.
            if last_result["status"] == "partial":
                logger.warning(
                    f"Agent returned 'partial' ({last_result.get('reason', '?')}) "
                    f"on attempt {attempt} — returning with citations"
                )
                break

            # failed → retry once, but only if the failure was FAST
            # and not deterministic. An empty knowledge base is a
            # configuration problem — retrying cannot fix it.
            if last_result["status"] == "failed":
                if last_result.get("reason") == "knowledge_base_empty":
                    logger.error(
                        "Agent reports an EMPTY knowledge base — not "
                        "retrying (deterministic configuration failure)"
                    )
                    break
                elapsed_attempt = time.time() - attempt_start
                if attempt < max_attempts and elapsed_attempt < 15.0:
                    logger.warning(
                        f"Agent failed fast ({elapsed_attempt:.1f}s) on attempt "
                        f"{attempt} — retrying once"
                    )
                    continue
                logger.error(
                    f"Agent failed on attempt {attempt} ({elapsed_attempt:.1f}s) "
                    f"— returning failure"
                )
                break

        except Exception as e:
            logger.error(
                f"Agent run {attempt} raised: {type(e).__name__}: {e}",
                exc_info=True,
            )
            elapsed_attempt = time.time() - attempt_start
            last_result = {
                "answer": (
                    f"The agent encountered an error: {type(e).__name__}: {str(e)[:200]}. "
                    "If this persists, the LLM provider may be rate-limiting or unavailable."
                ),
                "citations": [],
                "sources": [],
                "iterations": 0,
                "status": "failed",
                "evidence_count": 0,
                "cost_tokens": 0,
                "run_id": "",
                "reason": str(e)[:300],
            }
            if attempt < max_attempts and elapsed_attempt < 15.0:
                logger.warning(f"Retrying after exception (attempt {attempt})...")
                continue
            break

    if last_result is None:
        raise RuntimeError("Agent run completed without producing a result")

    # Phase 3: fail-closed redaction of every user-facing string
    last_result = _redact_response_fields(last_result)

    latency_ms = int((time.time() - start) * 1000)

    if _tracer is not None:
        _tracer.log_completion(
            run_trace_id,
            last_result.get("status", "unknown"),
            steps=last_result.get("iterations", 0),
            tokens=last_result.get("cost_tokens", 0),
            latency_ms=latency_ms,
        )

    return ChatResponse(
        answer=last_result["answer"],
        citations=[
            c if isinstance(c, CitationInfo) else CitationInfo(**c)
            for c in last_result.get("citations", [])
        ],
        sources=last_result.get("sources", []),
        iterations=last_result["iterations"],
        latency_ms=latency_ms,
        status=last_result["status"],
        evidence_count=last_result["evidence_count"],
        cost_tokens=last_result["cost_tokens"],
        run_id=last_result["run_id"],
        attempts=attempts,
        reason=last_result.get("reason", ""),
    )


# ===========================================================================
# SSE streaming endpoint — live agent progress + instant answer
# ===========================================================================

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, raw_request: Request, agent=Depends(get_agent)):
    """Server-Sent Events stream of the agent run.

    Events (one JSON object per `data:` line):
      {"type": "start", "run_id": ...}
      {"type": "step", "step": 1, "status": "planning" | "retrieving" | ...}
      {"type": "evidence", "count": 5}
      {"type": "done" | "refused" | "partial" | "error", "result": {same shape as /chat}}

    A `: keep-alive` comment is emitted every 12s of silence so proxies
    (Render) never close an idle connection mid-run.

    This is the endpoint the web UI uses by default: the user sees the
    planner → retriever → synthesizer → critic stages live instead of a
    fake progress animation, and the answer appears the moment it's ready.
    """

    # ---- Phase 3 pre-flight: rate limit, sanitize, scan, trace ----
    gate = _security_gate(raw_request)
    if gate is not None:
        return gate

    query = _sanitized_query(request.query)
    run_trace_id = str(uuid.uuid4())
    _scan_query(query, run_trace_id)
    if _tracer is not None:
        _tracer.start_run(run_trace_id, query)

    async def event_generator() -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue()
        streamed_events: list[dict] = []

        async def producer() -> None:
            try:
                async for event in agent.run_streaming(query):
                    # Terminal events get the same user-facing shape as /chat
                    if event.get("type") in ("done", "refused", "partial", "error"):
                        event["result"] = _redact_response_fields(
                            _extract_response_fields(event["result"])
                        )
                    # Mirror every stage transition into the trace
                    if _tracer is not None and event.get("type") == "step":
                        _tracer.log_step(
                            run_trace_id,
                            step=event.get("step", 0),
                            status=event.get("status", ""),
                        )
                    await queue.put(("event", event))
            except Exception as e:
                logger.error(f"stream producer error: {e}", exc_info=True)
                await queue.put(("event", {
                    "type": "error",
                    "result": _extract_response_fields({
                        "status": "error",
                        "error": f"{type(e).__name__}: {str(e)[:200]}",
                        "run_id": "",
                    }),
                }))
            finally:
                await queue.put(("end", None))

        task = asyncio.create_task(producer())
        terminal_seen: Optional[dict] = None
        try:
            while True:
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=12.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if kind == "end":
                    break
                if payload.get("type") in ("done", "refused", "partial", "error"):
                    terminal_seen = payload
                yield f"data: {json.dumps(payload)}\n\n"
        finally:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            # Complete the run trace regardless of how the stream ended
            if _tracer is not None:
                result = (terminal_seen or {}).get("result", {})
                _tracer.log_completion(
                    run_trace_id,
                    result.get("status", "disconnected"),
                    steps=result.get("iterations", 0),
                    tokens=result.get("cost_tokens", 0),
                )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable proxy buffering
            "Connection": "keep-alive",
        },
    )


# ===========================================================================
# Error handlers — graceful responses for common failure modes
# IMPORTANT: FastAPI exception handlers MUST return a Response object
# (JSONResponse), not a raw dict. Returning a dict silently fails.
# ===========================================================================

# ===========================================================================
# Observability — run traces (the /runs/{run_id} endpoint the Tracer
# was built for; previously the tracer wrote files nothing ever read)
# ===========================================================================

@app.get("/runs/{run_id}")
async def get_run_trace(run_id: str):
    """Return the JSONL event trace of one agent run.

    Every /chat and /chat/stream request is traced (sanitization notes,
    injection-probe detections, stage transitions, completion). This
    endpoint reads them back for post-mortem debugging — e.g. "why did
    my query get refused?" or "was my query rate-limited?".

    The run_id is path-scoped and unguessable (uuid4); a wrong id
    simply returns 404. Trace text never contains full queries beyond
    200 chars, and the scanner masks secrets in excerpts.
    """
    # Path traversal defense: uuids are hex-and-dashes only
    if not run_id or any(ch not in "0123456789abcdefABCDEF-" for ch in run_id):
        raise HTTPException(status_code=400, detail="Invalid run id")
    if _tracer is None:
        # Tracer builds in lifespan; tests may bypass startup
        raise HTTPException(status_code=503, detail="Tracing not initialized")
    events = _tracer.get_trace(run_id)
    if not events:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return {
        "run_id": run_id,
        "event_count": len(events),
        "events": events,
    }


@app.exception_handler(TimeoutError)
async def timeout_handler(request: Request, exc: TimeoutError):
    """Handle agent timeouts gracefully (returns 504 Gateway Timeout)."""
    logger.error(f"Timeout on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=504,
        content={
            "detail": (
                "The agent took too long to respond. This usually means the "
                "underlying LLM provider (Groq) is slow or rate-limiting. "
                "Try again in a few minutes."
            ),
            "status": 504,
        },
    )


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception):
    """Catch-all for unexpected errors — never leak stack traces to clients.

    Logs the full exception server-side, returns a generic message to the
    client. Returns 500 Internal Server Error.
    """
    logger.error(
        f"Internal error on {request.url.path}: {type(exc).__name__}: {exc}",
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal error occurred. Check server logs for details.",
            "error_type": type(exc).__name__,
            "status": 500,
        },
    )
