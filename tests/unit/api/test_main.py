"""Tests for the FastAPI application.

Covers the real API surface:
    GET  /health          — readiness + provider info
    GET  /                — smart root (JSON for API clients)
    GET  /ui              — the single-page UI
    GET  /sources         — knowledge base index (from the vector store)
    GET  /sources/{name}  — raw file if bundled, DB-backed viewer otherwise
    POST /chat            — blocking chat (rich citations with links)
    POST /chat/stream     — SSE stream of agent events
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atlas.api.main import app, get_agent
from atlas.config import Settings
from atlas.ingestion.embedder import MockEmbedder
from atlas.models import Chunk
from atlas.retrieval.vector_store import VectorStore


class FakeVectorStore(VectorStore):
    """VectorStore with a couple of pre-seeded documents for viewer tests."""

    def __init__(self, db_path: str):
        super().__init__(db_path=db_path, embedding_dims=4)
        chunks = [
            Chunk(chunk_id="c1", source="data/corpus/Maintenance_Manual_2024_EN.pdf",
                  page=5, text="MTTR is the mean time to restore.", chunk_index=0),
            Chunk(chunk_id="c2", source="data/corpus/Maintenance_Manual_2024_EN.pdf",
                  page=5, text="MOTBF is the mean operating time between failures.",
                  chunk_index=1),
            Chunk(chunk_id="c3", source="data\\corpus\\Machine Guarding Checklist.pdf",
                  page=1, text=" Guards must be installed at the point of operation.",
                  chunk_index=0),
        ]
        vectors = [[1.0, 0.0, 0.0, 0.0]] * 3
        self.add(chunks, vectors, "test-embedder")


class MockAgent:
    """A mock agent for API testing — returns canned responses."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.settings = Settings(llm_provider="mock", embedding_provider="mock")

    async def run(self, query: str) -> dict:
        return {
            "run_id": "mock-run-123",
            "query": query,
            "status": "done",
            "answer": f"The answer to '{query}' is 5 MPa [e1].",
            "citations": [
                {"evidence_id": "e1", "source": "data\\corpus\\Maintenance_Manual_2024_EN.pdf",
                 "page": 5, "section": None}
            ],
            "steps_taken": 2,
            "evidence_count": 3,
            "cost_tokens": 150,
        }

    async def run_streaming(self, query: str):
        """Yield canned events for the SSE test."""
        yield {"type": "start", "run_id": "mock-stream-123", "query": query}
        yield {"type": "step", "step": 1, "status": "planning"}
        yield {"type": "step", "step": 1, "status": "retrieving"}
        yield {"type": "evidence", "count": 3}
        yield {"type": "step", "step": 2, "status": "synthesizing"}
        yield {"type": "step", "step": 2, "status": "criticizing"}
        yield {
            "type": "done",
            "result": {
                "run_id": "mock-stream-123",
                "query": query,
                "status": "done",
                "answer": "The answer is 5 MPa [e1].",
                "citations": [
                    {"evidence_id": "e1", "source": "Maintenance_Manual_2024_EN.pdf",
                     "page": 5, "section": None}
                ],
                "steps_taken": 2,
                "evidence_count": 3,
                "cost_tokens": 150,
            },
        }

    def close(self):
        self.vector_store.close()


@pytest.fixture
def agent(tmp_path: Path) -> MockAgent:
    return MockAgent(FakeVectorStore(str(tmp_path / "api_test.db")))


@pytest.fixture
def client(agent: MockAgent):
    """A test client with the mock agent override."""
    app.dependency_overrides[get_agent] = lambda: agent
    yield TestClient(app)
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_status(self, client: TestClient):
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "llm_provider" in data
        assert "embedding_provider" in data


class TestChatEndpoint:
    """Tests for POST /chat."""

    def test_chat_returns_200(self, client: TestClient):
        response = client.post("/chat", json={"query": "What is the pressure?"})
        assert response.status_code == 200

    def test_chat_returns_answer(self, client: TestClient):
        response = client.post("/chat", json={"query": "What is the pressure?"})
        data = response.json()
        # The agent's 'done' status maps to the user-facing 'completed'
        assert data["status"] == "completed"
        assert "5 MPa" in data["answer"]
        assert len(data["citations"]) > 0

    def test_chat_citations_are_rich_and_linked(self, client: TestClient):
        """Citations carry source, page and a clickable /sources URL."""
        response = client.post("/chat", json={"query": "What is the pressure?"})
        data = response.json()
        c = data["citations"][0]
        assert c["source"] == "Maintenance_Manual_2024_EN.pdf"  # display name
        assert c["page"] == 5
        assert c["url"].startswith("/sources/")
        assert "#page-5" in c["url"]
        # Backward-compat: plain filenames list
        assert data["sources"] == ["Maintenance_Manual_2024_EN.pdf"]

    def test_chat_returns_metadata(self, client: TestClient):
        response = client.post("/chat", json={"query": "test"})
        data = response.json()
        assert "run_id" in data
        assert "iterations" in data
        assert "evidence_count" in data
        assert "cost_tokens" in data
        assert "latency_ms" in data
        assert data["attempts"] == 1

    def test_chat_empty_query_returns_422(self, client: TestClient):
        """Empty query is rejected by Pydantic validation."""
        response = client.post("/chat", json={"query": ""})
        assert response.status_code == 422

    def test_chat_missing_query_returns_422(self, client: TestClient):
        """Missing query field returns 422."""
        response = client.post("/chat", json={})
        assert response.status_code == 422

    def test_chat_partial_response_keeps_citations(self, client: TestClient):
        """A partial agent result must surface its citations — the old API
        silently dropped them, leaving users with sources-less answers."""
        async def partial_run(query: str) -> dict:
            return {
                "run_id": "p1", "query": query, "status": "partial",
                "steps_taken": 3, "evidence_count": 4, "cost_tokens": 900,
                "reason": "timeout",
                "citations": [
                    {"evidence_id": "e1", "source": "data/corpus/atlas-3-spec.txt",
                     "page": 1, "section": None}
                ],
            }

        original = client.app.dependency_overrides[get_agent]
        agent = original()
        agent.run = partial_run
        response = client.post("/chat", json={"query": "any"})
        data = response.json()
        assert data["status"] == "partial"
        assert len(data["citations"]) == 1
        assert data["citations"][0]["source"] == "atlas-3-spec.txt"
        assert data["reason"] == "timeout"
        # partial responses are returned immediately — no retry
        assert data["attempts"] == 1

    def test_chat_fast_failure_retries_once(self, client: TestClient):
        """A failed run that fails quickly (<15s) gets exactly one retry."""
        calls = {"n": 0}

        async def failing_run(query: str) -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "run_id": "f1", "query": query, "status": "error",
                    "error_code": "provider_unavailable",
                    "error_message": "Groq connection error",
                    "steps_taken": 1, "evidence_count": 0, "cost_tokens": 0,
                }
            return {
                "run_id": "f2", "query": query, "status": "done",
                "answer": "recovered answer [e1]",
                "citations": [{"evidence_id": "e1", "source": "spec.txt",
                               "page": 1, "section": None}],
                "steps_taken": 2, "evidence_count": 1, "cost_tokens": 10,
            }

        original = client.app.dependency_overrides[get_agent]
        agent = original()
        agent.run = failing_run
        response = client.post("/chat", json={"query": "any"})
        data = response.json()
        assert data["status"] == "completed"
        assert data["attempts"] == 2
        assert calls["n"] == 2


class TestChatStreamEndpoint:
    """Tests for POST /chat/stream (SSE)."""

    def test_stream_returns_event_stream(self, client: TestClient):
        response = client.post("/chat/stream", json={"query": "test"})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

    def test_stream_emits_events(self, client: TestClient):
        """The SSE stream contains expected event types, in order."""
        response = client.post("/chat/stream", json={"query": "test"})
        body = response.text

        assert "data: " in body
        assert '"type": "start"' in body or '"type":"start"' in body
        assert '"type": "done"' in body or '"type":"done"' in body

    def test_stream_done_event_has_linked_citations(self, client: TestClient):
        """The terminal event carries the same user-facing result as /chat."""
        response = client.post("/chat/stream", json={"query": "test"})
        body = response.text
        assert "#page-5" in body
        assert "Maintenance_Manual_2024_EN.pdf" in body


class TestSourcesEndpoints:
    """Tests for GET /sources and GET /sources/{filename}."""

    def test_sources_index_lists_documents(self, client: TestClient):
        response = client.get("/sources")
        assert response.status_code == 200
        data = response.json()
        names = [d["filename"] for d in data["documents"]]
        assert "Maintenance_Manual_2024_EN.pdf" in names
        # Windows-style stored sources are normalized to display names
        assert "Machine Guarding Checklist.pdf" in names

    def test_source_viewer_serves_db_document(self, client: TestClient):
        """A PDF that is NOT on disk must render from the vector store —
        this is the fix for the 404 citation links."""
        response = client.get("/sources/Maintenance_Manual_2024_EN.pdf?page=5")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "MTTR is the mean time to restore." in response.text
        assert 'id="page-5"' in response.text  # page anchor for citations

    def test_source_viewer_matches_windows_stored_sources(self, client: TestClient):
        """A document stored with backslash paths is still reachable by
        its plain filename."""
        response = client.get("/sources/Machine%20Guarding%20Checklist.pdf")
        assert response.status_code == 200
        assert "point of operation" in response.text

    def test_bundled_file_served_raw(self, client: TestClient):
        """Files that exist in data/corpus are served as files."""
        response = client.get("/sources/atlas-3-spec.txt")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

    def test_unknown_source_returns_404(self, client: TestClient):
        response = client.get("/sources/nonexistent-document.pdf")
        assert response.status_code == 404

    def test_traversal_rejected(self, client: TestClient):
        response = client.get("/sources/..%2F..%2Fetc%2Fpasswd")
        assert response.status_code in (400, 404)


class TestRootAndUI:
    """Tests for GET / and GET /ui."""

    def test_root_returns_json_for_api_clients(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "ATLAS RAG Agent"
        assert "chat" in data["endpoints"]

    def test_ui_returns_html(self, client: TestClient):
        response = client.get("/ui")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


class TestHealthKnowledgeBaseReporting:
    """/health must make an empty knowledge base visible from outside.

    Added after the December 2026 incident: the deployed app refused every
    query because data/atlas.db never reached GitHub, and nothing in the
    health output hinted at the real problem.
    """

    def test_health_reports_loaded_kb(self, client: TestClient):
        data = client.get("/health").json()
        assert data["knowledge_base_chunks"] == 3  # FakeVectorStore seeds 3
        assert data["kb_loaded"] is True
        assert data["degraded"] is False

    def test_health_reports_empty_kb_as_degraded(self, tmp_path: Path):
        empty_agent = MockAgent(
            VectorStore(db_path=str(tmp_path / "empty.db"), embedding_dims=4)
        )
        app.dependency_overrides[get_agent] = lambda: empty_agent
        try:
            tc = TestClient(app)
            data = tc.get("/health").json()
            assert data["knowledge_base_chunks"] == 0
            assert data["kb_loaded"] is False
            assert data["degraded"] is True
        finally:
            app.dependency_overrides.clear()
            empty_agent.close()


class TestKnowledgeBaseEmptyChatMapping:
    """The agent's kb-empty error must surface as a friendly failure."""

    def test_kb_empty_error_maps_to_unprefixed_answer(self):
        from atlas.api.main import _extract_response_fields

        result = {
            "run_id": "r1",
            "query": "What is the maximum operating pressure of the Atlas-3 pump?",
            "status": "error",
            "error_code": "knowledge_base_empty",
            "error_message": (
                "I can't answer that right now because this deployment's "
                "knowledge base is empty (0 documents loaded)."
            ),
            "steps_taken": 0,
            "evidence_count": 0,
            "cost_tokens": 0,
        }
        fields = _extract_response_fields(result)
        assert fields["status"] == "failed"
        assert fields["reason"] == "knowledge_base_empty"
        # No "The agent encountered an error:" prefix — the message is
        # already a complete, user-facing explanation.
        assert fields["answer"] == result["error_message"]

    def test_generic_error_keeps_standard_prefix(self):
        from atlas.api.main import _extract_response_fields

        fields = _extract_response_fields({
            "status": "error",
            "error_code": "internal_error",
            "error_message": "boom",
        })
        assert fields["status"] == "failed"
        assert fields["answer"].startswith("The agent encountered an error:")
