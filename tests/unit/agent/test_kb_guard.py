"""Empty-knowledge-base guard tests (post-incident regression suite).

Incident: with 0 chunks in the vector store, every retrieval came back
empty, the planner walked to "refuse", and RELEVANT questions got the
misleading "Declined — out of scope" answer. The agent must instead
return an explicit configuration error (error_code="knowledge_base_empty")
that never claims the question was out of scope.
"""

from __future__ import annotations

from pathlib import Path

from atlas.agent.critic import Critic
from atlas.agent.loop import Agent
from atlas.agent.planner import Planner
from atlas.agent.synthesizer import Synthesizer
from atlas.config import Settings
from atlas.ingestion.embedder import MockEmbedder
from atlas.models import Chunk
from atlas.providers.mock import MockProvider
from atlas.retrieval.vector_store import VectorStore
from atlas.tools.dispatcher import ToolDispatcher
from atlas.tools.retriever_tool import RetrieverTool


def _build_agent(tmp_path: Path, with_chunks: bool) -> Agent:
    """Build a mock-mode agent whose store is empty (or has one chunk)."""
    settings = Settings(
        llm_provider="mock",
        embedding_provider="mock",
        max_agent_steps=3,
        run_timeout_seconds=5.0,
        max_tokens_per_run=1000,
    )
    model = MockProvider()
    embedder = MockEmbedder(dims=4)
    store = VectorStore(db_path=str(tmp_path / "kb_guard.db"), embedding_dims=4)
    if with_chunks:
        store.add(
            [Chunk(chunk_id="c1", source="atlas-3-spec.txt", page=1,
                   text="Maximum operating pressure: 5 MPa", chunk_index=0)],
            [[1.0, 0.0, 0.0, 0.0]],
            "test-model",
        )
    retriever = RetrieverTool(
        embedder=embedder, vector_store=store, min_similarity=0.0
    )
    return Agent(
        settings=settings,
        model=model,
        embedder=embedder,
        vector_store=store,
        planner=Planner(model=model),
        synthesizer=Synthesizer(model=model),
        critic=Critic(model=model),
        dispatcher=ToolDispatcher(tools=[retriever]),
    )


class TestEmptyKnowledgeBaseGuard:
    """The agent must fail honestly on an empty store — not pretend."""

    async def test_run_returns_configuration_error_not_refusal(self, tmp_path):
        agent = _build_agent(tmp_path, with_chunks=False)
        result = await agent.run(
            "What is the maximum operating pressure of the Atlas-3 pump?"
        )
        # A configuration problem, surfaced as a structured error — NOT a
        # "refused" status (the UI renders that as "Declined — out of scope").
        assert result["status"] == "error"
        assert result["error_code"] == "knowledge_base_empty"
        # The guard short-circuits before any LLM call is spent.
        assert result["steps_taken"] == 0
        assert result["cost_tokens"] == 0
        # The message must explain the real problem.
        assert "knowledge base" in result["error_message"].lower()
        agent.vector_store.close()

    async def test_run_streaming_yields_error_event(self, tmp_path):
        agent = _build_agent(tmp_path, with_chunks=False)
        events = [e async for e in agent.run_streaming("Any relevant question")]
        assert events[0]["type"] == "start"
        assert events[-1]["type"] == "error"
        assert events[-1]["result"]["error_code"] == "knowledge_base_empty"
        agent.vector_store.close()

    async def test_guard_does_not_fire_when_store_has_chunks(self, tmp_path):
        """With a loaded store, genuine out-of-scope refusals still work."""
        agent = _build_agent(tmp_path, with_chunks=True)
        agent.model = MockProvider(structured_responses=[
            {"action": "refuse",
             "reasoning": "corpus does not contain information about baking bread"}
        ])
        agent.planner = Planner(model=agent.model)
        result = await agent.run("How do I bake bread?")
        assert result["status"] == "refused"
        assert result["steps_taken"] == 1
        agent.vector_store.close()
