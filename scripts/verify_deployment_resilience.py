"""Deployment resilience verification — reproduces the December 2026 incident.

That incident: ``.gitignore`` excluded ``data/atlas.db``, the GitHub push
shipped without the knowledge base, and the Render deployment refused
EVERY query with a misleading "out of scope / 0 passages" while localhost
kept working. This script verifies, over real HTTP with the REAL
production startup path (FastAPI lifespan -> Agent.from_default), that
every layer of the fix actually holds:

  healthy   — DB present:            /health kb_loaded=true, 8 documents,
                                     chat pipeline returns a structured answer
  selfheal  — DB missing, corpus     startup AUTO-INGESTS data/corpus, the
            present:                 knowledge base rebuilds itself and
                                     kb_loaded=true without any operator
  empty     — DB missing, NO corpus: honest degradation — kb_loaded=false,
                                     degraded=true, /chat explains the
                                     configuration problem (never claims
                                     "out of scope"), UI ships the banner

Run all three from the repo root (mock providers — no API keys needed):

    python scripts/verify_deployment_resilience.py all
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PORT = 8141
BASE = f"http://127.0.0.1:{PORT}"

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}", flush=True)
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}", flush=True)


def _configure_env() -> None:
    """Mock providers + dummy keys so lifespan validation passes offline."""
    os.environ.update({
        "ATLAS_LLM_PROVIDER": "mock",
        "ATLAS_EMBEDDING_PROVIDER": "mock",
        "ATLAS_GROQ_API_KEY": "dummy-key-for-verification",
        "ATLAS_JINA_API_KEY": "dummy-key-for-verification",
        "ATLAS_RATE_LIMIT_PER_MINUTE": "0",
        "PYTHONUNBUFFERED": "1",
    })


def _wait_ready(client, timeout_s: float = 90.0) -> dict:
    """Poll /health until the app answers (DB load can take seconds)."""
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            r = client.get(f"{BASE}/health", timeout=10)
            if r.status_code == 200:
                return r.json()
            last = f"status={r.status_code}"
        except Exception as e:  # server still starting
            last = str(e)[:80]
        time.sleep(0.3)
    raise RuntimeError(f"server never became healthy: {last}")


def _start_server():
    """Start uvicorn on the REAL app (full lifespan: agent init + self-heal)."""
    import httpx
    import uvicorn

    from atlas.api import main as api_main

    config = uvicorn.Config(api_main.app, host="127.0.0.1", port=PORT,
                            log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(600):  # up to 60s for startup (24 MB DB load)
        if server.started:
            break
        time.sleep(0.1)
    if not server.started:
        raise RuntimeError("uvicorn failed to start")
    client = httpx.Client(timeout=90)
    return server, thread, client


def _chat(client, query: str) -> dict:
    r = client.post(f"{BASE}/chat", json={"query": query}, timeout=90)
    assert r.status_code == 200, f"/chat returned {r.status_code}: {r.text[:200]}"
    return r.json()


def scenario_healthy() -> int:
    """Real DB present -> full production behavior (run from the repo root)."""
    print("=" * 68)
    print("SCENARIO: healthy deployment (data/atlas.db present)")
    print("=" * 68)
    _configure_env()

    server, thread, client = _start_server()
    try:
        print("\n[1] GET /health")
        h = _wait_ready(client)
        check("kb_loaded is true", h.get("kb_loaded") is True, json.dumps(h))
        check("2067 chunks loaded",
              h.get("knowledge_base_chunks") == 2067,
              f"got {h.get('knowledge_base_chunks')}")
        check("degraded is false", h.get("degraded") is False)

        print("\n[2] GET /sources")
        r = client.get(f"{BASE}/sources")
        docs = r.json()["documents"]
        names = [d["filename"] for d in docs]
        check("8 documents indexed", len(docs) == 8, str(names))
        check("atlas-3 spec indexed", "atlas-3-spec.txt" in names, str(names))

        print("\n[3] POST /chat (mock planner -> structured result)")
        data = _chat(client, "What is the maximum operating pressure of the Atlas-3 pump?")
        check("chat returns a known status",
              data["status"] in ("completed", "refused", "partial", "failed"),
              data["status"])
        check("status is NOT the empty-KB failure",
              data.get("reason") != "knowledge_base_empty", str(data.get("reason")))

        print("\n[4] GET /ui")
        r = client.get(f"{BASE}/ui")
        check("UI 200 + KB health banner shipped",
              r.status_code == 200 and 'id="kbBanner"' in r.text)
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        client.close()

    print(f"\nRESULT: {PASS} passed, {FAIL} failed\n")
    return 0 if FAIL == 0 else 1


def scenario_selfheal() -> int:
    """DB missing but corpus text files present -> startup must self-heal."""
    print("=" * 68)
    print("SCENARIO: DB missing, corpus present -> self-healing startup")
    print("=" * 68)
    _configure_env()

    server, thread, client = _start_server()
    try:
        print("\n[1] GET /health (after self-healing)")
        h = _wait_ready(client)
        check("kb_loaded is true AFTER self-heal",
              h.get("kb_loaded") is True, json.dumps(h))
        check("knowledge base rebuilt with chunks > 0",
              (h.get("knowledge_base_chunks") or 0) > 0,
              f"got {h.get('knowledge_base_chunks')}")
        check("degraded is false", h.get("degraded") is False)

        print("\n[2] GET /sources — the rebuilt corpus is searchable")
        r = client.get(f"{BASE}/sources")
        docs = r.json()["documents"]
        names = [d["filename"] for d in docs]
        check("corpus documents re-indexed", len(docs) >= 3, str(names))
        check("atlas-3 spec re-indexed", "atlas-3-spec.txt" in names, str(names))

        print("\n[3] POST /chat — answers, never the empty-KB failure")
        data = _chat(client, "What is the maximum operating pressure of the Atlas-3 pump?")
        check("status is NOT knowledge_base_empty",
              data.get("reason") != "knowledge_base_empty",
              f"status={data['status']} reason={data.get('reason')}")
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        client.close()

    print(f"\nRESULT: {PASS} passed, {FAIL} failed\n")
    return 0 if FAIL == 0 else 1


def scenario_empty() -> int:
    """DB missing AND no corpus -> honest degradation, never a fake refusal."""
    print("=" * 68)
    print("SCENARIO: DB missing AND corpus empty -> honest degradation")
    print("=" * 68)
    _configure_env()

    server, thread, client = _start_server()
    try:
        print("\n[1] GET /health — degraded but alive")
        h = _wait_ready(client)
        check("kb_loaded is false", h.get("kb_loaded") is False, json.dumps(h))
        check("degraded is true", h.get("degraded") is True)
        check("knowledge_base_chunks is 0",
              h.get("knowledge_base_chunks") == 0)

        print("\n[2] POST /chat — explains the misconfiguration, does NOT")
        print("    claim the question is out of scope")
        data = _chat(client, "What is the maximum operating pressure of the Atlas-3 pump?")
        check("status is failed (not refused)",
              data["status"] == "failed", data["status"])
        check("reason is knowledge_base_empty",
              data.get("reason") == "knowledge_base_empty", str(data.get("reason")))
        check("answer mentions the empty knowledge base",
              "knowledge base" in data["answer"].lower(), data["answer"][:120])
        check("answer does NOT claim 'not documented'",
              "not documented" not in data["answer"].lower(), data["answer"][:120])

        print("\n[3] GET /ui — the amber banner contract is in place")
        r = client.get(f"{BASE}/ui")
        body = r.text
        check("banner element present", 'id="kbBanner"' in body)
        check("banner fetches /health kb_loaded", "kb_loaded" in body)
        check("banner wording is operator-actionable",
              "data/atlas.db" in body)
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        client.close()

    print(f"\nRESULT: {PASS} passed, {FAIL} failed\n")
    return 0 if FAIL == 0 else 1


def _prepare_and_run(scenario: str) -> int:
    """Prepare an isolated copy of the repo for selfheal/empty and run there."""
    tmp = Path(tempfile.mkdtemp(prefix=f"atlas_{scenario}_"))
    data = tmp / "data"
    (data / "corpus").mkdir(parents=True)
    if scenario == "selfheal":
        # Copy ONLY the committed text corpus — exactly what a deployment
        # without data/atlas.db has on disk.
        for f in (REPO / "data" / "corpus").iterdir():
            if f.suffix.lower() in (".txt", ".md", ".markdown"):
                shutil.copy2(f, data / "corpus" / f.name)
    # 'empty': leave data/corpus empty — nothing to ingest.

    script = REPO / "scripts" / "verify_deployment_resilience.py"
    result = subprocess.run(
        [sys.executable, str(script), scenario],
        cwd=tmp, env={**os.environ},
    )
    shutil.rmtree(tmp, ignore_errors=True)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["healthy", "selfheal", "empty", "all"])
    args = parser.parse_args()

    if args.scenario == "healthy":
        os.chdir(REPO)
        return scenario_healthy()
    if args.scenario in ("selfheal", "empty"):
        # ALWAYS run these in a prepared isolated directory — running them
        # from the repo root would find the real data/atlas.db and the
        # scenario would silently test the wrong thing.
        return _prepare_and_run(args.scenario)

    # 'all': healthy in-repo, then the two incident reproductions.
    failures = 0
    script = REPO / "scripts" / "verify_deployment_resilience.py"
    if subprocess.run([sys.executable, str(script), "healthy"],
                      cwd=REPO).returncode != 0:
        failures += 1
    for scen in ("selfheal", "empty"):
        if _prepare_and_run(scen) != 0:
            failures += 1
    print("=" * 68)
    print("ALL SCENARIOS: " + ("PASS" if failures == 0 else f"{failures} FAILED"))
    print("=" * 68)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
