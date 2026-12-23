"""End-to-end verification for the ATLAS fixes.

Boots the REAL FastAPI app (uvicorn, real HTTP) with:
  - the REAL production vector store (data/atlas.db, 2,067 chunks,
    768-dim Jina vectors, Windows-path sources)
  - a deterministic ScriptedProvider that mimics the Groq
    planner / synthesizer / critic (no API keys needed)
  - a 768-dim mock embedder so the retrieval path runs against the real DB

Then verifies, over real HTTP:
  1. GET  /health                      -> 200 + provider info
  2. POST /chat                        -> completed + rich citations with links
  3. GET  every citation URL           -> 200 (viewer or file) -- the link fix
  4. POST /chat/stream                 -> ordered SSE events + linked citations
  5. GET  /sources                     -> 8 documents, normalized names
  6. GET  /ui                          -> the updated UI HTML
  7. Latency sanity                    -> /chat well under the old worst case

Run:  python scripts/e2e_verify.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import os
os.chdir(REPO)  # so relative db_path ./data/atlas.db resolves

import httpx
import uvicorn

from atlas.agent.critic import Critic
from atlas.agent.loop import Agent
from atlas.agent.planner import Planner
from atlas.agent.synthesizer import Synthesizer
from atlas.config import Settings
from atlas.ingestion.embedder import MockEmbedder
from atlas.providers.mock import MockProvider
from atlas.retrieval.vector_store import VectorStore
from atlas.tools.dispatcher import ToolDispatcher
from atlas.tools.retriever_tool import RetrieverTool

PORT = 8137
BASE = f"http://127.0.0.1:{PORT}"

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def build_real_agent() -> Agent:
    """Agent with the REAL production vector DB and a scripted LLM.

    The planner retrieves once then synthesizes; the critic approves.
    min_similarity=0 so hash-based mock query embeddings still match
    real chunks (we are verifying plumbing, not semantic ranking).
    """
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        db_path="./data/atlas.db",
        run_timeout_seconds=20.0,
        min_similarity=0.0,
        retrieval_top_k=5,
    )
    provider = MockProvider(
        structured_responses=[
            {"action": "retrieve", "query": "MTTR maintenance KPI",
             "reasoning": "Look up MTTR in the maintenance manual"},
            {"action": "synthesize", "reasoning": "Enough evidence gathered."},
            {"verdicts": [
                {"claim_text": "MTTR is the mean time to restore.",
                 "supported": True, "supporting_evidence_id": "e1"}
            ], "all_supported": True, "issues": []},
        ],
        text_responses=[
            "MTTR (Mean Time To Restore) is the average time required to "
            "resolve a fault and restore normal operation [e1]. It is one of "
            "the maintenance KPIs defined in EN 15341 [e1]."
        ],
    )
    store = VectorStore(db_path=settings.db_path, embedding_dims=768)
    embedder = MockEmbedder(dims=768)
    retriever = RetrieverTool(embedder=embedder, vector_store=store,
                              min_similarity=settings.min_similarity)
    return Agent(
        settings=settings,
        model=provider,
        embedder=embedder,
        vector_store=store,
        planner=Planner(model=provider, model_name=settings.groq_planner_model),
        synthesizer=Synthesizer(model=provider, model_name=settings.groq_synthesizer_model),
        critic=Critic(model=provider, model_name=settings.groq_critic_model),
        dispatcher=ToolDispatcher(tools=[retriever]),
    )


def main() -> int:
    print("=" * 68)
    print("ATLAS END-TO-END VERIFICATION (real DB + real HTTP server)")
    print("=" * 68)

    agent = build_real_agent()
    print(f"Vector store loaded: {agent.vector_store.size} chunks, "
          f"{len(agent.vector_store.documents())} documents")

    # Wire the agent into the app exactly like production startup does
    from atlas.api import main as api_main
    api_main._agent = agent

    config = uvicorn.Config(api_main.app, host="127.0.0.1", port=PORT,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(300):  # up to 30s — DB load takes several seconds
        if server.started:
            break
        time.sleep(0.1)
    if not server.started:
        print("ERROR: uvicorn failed to start")
        return 1
    print(f"uvicorn listening on {BASE}\n")

    with httpx.Client(timeout=60) as client:
        # ---- 1. health ----
        print("[1] GET /health")
        r = client.get(f"{BASE}/health")
        check("health returns 200", r.status_code == 200, str(r.status_code))
        h = r.json()
        check("health reports providers",
              "llm_provider" in h and "embedding_provider" in h, str(h))
        check("health reports knowledge base loaded",
              h.get("kb_loaded") is True
              and h.get("knowledge_base_chunks") == 2067
              and h.get("degraded") is False, str(h))

        # ---- 2. /chat with the real DB ----
        print("\n[2] POST /chat (planner->retriever->synthesizer->critic)")
        t0 = time.time()
        r = client.post(f"{BASE}/chat",
                        json={"query": "What is MTTR and how is it defined?"})
        elapsed = time.time() - t0
        check("chat returns 200", r.status_code == 200, str(r.status_code))
        data = r.json()
        check(f"status == completed (latency {elapsed*1000:.0f}ms)",
              data["status"] == "completed", str(data["status"]))
        check("answer contains [e1] citation", "[e1]" in data["answer"])
        cits = data["citations"]
        check("citations non-empty", len(cits) > 0)
        check("citations are rich objects with page",
              all("source" in c and "url" in c for c in cits), str(cits))
        check("citation URLs point at /sources",
              all(c["url"].startswith("/sources/") for c in cits), str(cits))
        check("backward-compat sources list present",
              isinstance(data.get("sources"), list) and data["sources"])
        print(f"    citations: {[(c['source'], c['page']) for c in cits]}")

        # ---- 3. every citation link actually resolves ----
        print("\n[3] GET each citation URL (the broken-links fix)")
        for c in cits:
            path = urlparse(c["url"]).path  # strip #anchor
            r2 = client.get(f"{BASE}{path}?page={c['page']}")
            ok = r2.status_code == 200
            body_ok = True
            if "text/html" in r2.headers.get("content-type", ""):
                body_ok = f'id="page-{c["page"]}"' in r2.text or 'id="page-0"' in r2.text
            check(f"link resolves: {c['source']} -> {r2.status_code}",
                  ok and body_ok, f"html_anchor_ok={body_ok}")

        # ---- 4. SSE streaming ----
        print("\n[4] POST /chat/stream (SSE)")
        # Fresh scripted agent: the first /chat run consumed the queues
        agent.close()
        agent = build_real_agent()
        api_main._agent = agent
        events = []
        statuses = []
        terminal = None
        with client.stream("POST", f"{BASE}/chat/stream",
                           json={"query": "What is MTTR and how is it defined?"}) as r:
            check("stream returns 200", r.status_code == 200)
            check("content-type is event-stream",
                  "text/event-stream" in r.headers.get("content-type", ""))
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                events.append(ev.get("type"))
                if ev.get("status"):
                    statuses.append(ev["status"])
                if ev.get("type") in ("done", "refused", "partial", "error"):
                    terminal = ev
        print(f"    event sequence: {events}")
        print(f"    stage statuses: {statuses}")
        check("events start with 'start'", events and events[0] == "start")
        check("stream shows planner stage", "planning" in statuses, str(statuses))
        check("stream shows retrieving", "retrieving" in statuses, str(statuses))
        check("stream shows synthesis + critic",
              "synthesizing" in statuses and "criticizing" in statuses, str(statuses))
        check("stream terminates with done", events and events[-1] == "done")
        check("terminal event has linked citations",
              terminal is not None and len(terminal["result"]["citations"]) > 0
              and all("#page-" in c["url"] or c["page"] is None
                      for c in terminal["result"]["citations"]),
              str(terminal["result"]["citations"])[:200] if terminal else "no terminal")

        # ---- 5. sources index ----
        print("\n[5] GET /sources")
        r = client.get(f"{BASE}/sources")
        check("sources index 200", r.status_code == 200)
        docs = r.json()["documents"]
        names = [d["filename"] for d in docs]
        check("8 documents in index", len(docs) == 8, str(names))
        check("Windows-path docs normalized",
              "Machine Guarding Checklist.pdf" in names, str(names))
        check("chunk counts sane",
              sum(d["chunk_count"] for d in docs) == 2067, str(docs))

        # ---- 6. UI ----
        print("\n[6] GET /ui")
        r = client.get(f"{BASE}/ui")
        check("UI 200", r.status_code == 200)
        check("UI uses the SSE endpoint", "/chat/stream" in r.text)
        check("UI renders page numbers on source chips",
              "src.page ? '<span class=\"pg\">p. '" in r.text)
        check("UI has inline citation markers",
              ".cite {" in r.text and "el('a', 'cite')" in r.text)
        check("UI has thinking trace", "trace-head" in r.text)
        check("UI ships the KB health banner",
              'id="kbBanner"' in r.text and "kb_loaded" in r.text)
        check("UI label for the empty-KB case",
              "Knowledge base empty" in r.text)

        # ---- 7. latency sanity ----
        print("\n[7] Latency")
        check(f"/chat completed in {elapsed*1000:.0f}ms (< 5000ms)",
              elapsed < 5.0)

    server.should_exit = True
    thread.join(timeout=10)
    agent.close()

    print("\n" + "=" * 68)
    print(f"RESULT: {PASS} passed, {FAIL} failed")
    print("=" * 68)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
