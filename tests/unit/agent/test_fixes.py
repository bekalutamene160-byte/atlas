"""Regression tests for the Phase 1 + Phase 2 deep fixes.

Covers:
1. Model wiring — planner actually gets the fast 20B model (it silently
   ran on the 120B synthesizer model before, which was the single biggest
   cause of slow answers and timeouts).
2. Graceful critic fallback — a critic failure no longer kills the run.
3. Fallback citations — an answer without [eN] markers still gets sources.
4. Zero-chunk retrieval — records a failure instead of silently tripping
   stuck-detection.
5. Partial responses — carry the citations of gathered evidence.
6. Source normalization — Windows backslash paths become portable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.agent.critic import Critic
from atlas.agent.loop import Agent
from atlas.agent.planner import Planner
from atlas.agent.synthesizer import Synthesizer
from atlas.config import Settings
from atlas.exceptions import ProviderError
from atlas.ingestion.embedder import MockEmbedder
from atlas.models import Chunk, PlanStep
from atlas.providers.mock import MockProvider
from atlas.retrieval.vector_store import VectorStore
from atlas.tools.dispatcher import ToolDispatcher
from atlas.tools.retriever_tool import RetrieverTool


@pytest.fixture
def wired_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        embedding_provider="mock",
        db_path=str(tmp_path / "wired.db"),
        groq_planner_model="openai/gpt-oss-20b",
        groq_synthesizer_model="openai/gpt-oss-120b",
        groq_critic_model="openai/gpt-oss-20b",
    )


class TestModelWiring:
    """Phase 1 fix: the planner must run on the fast model."""

    def test_from_default_wires_planner_model(self, wired_settings: Settings):
        """Agent.from_default must pass the planner model name to Planner.

        Before the fix, Planner(model=model) left model_name=None, so
        GroqProvider._resolve_model fell back to the 120B synthesizer
        model for every planning call.
        """
        agent = Agent.from_default(settings=wired_settings)
        try:
            assert agent.planner.model_name == "openai/gpt-oss-20b"
            assert agent.synthesizer.model_name == "openai/gpt-oss-120b"
            assert agent.critic.model_name == "openai/gpt-oss-20b"
        finally:
            agent.close()

    def test_default_critic_model_is_not_8b(self):
        """8B models fail the critic JSON schema (see README lessons)."""
        s = Settings()
        assert "8b" not in s.groq_critic_model.lower()


def make_agent(
    settings: Settings,
    store: VectorStore,
    provider: MockProvider,
    min_similarity: float = 0.0,
) -> Agent:
    embedder = MockEmbedder(dims=4)
    retriever = RetrieverTool(embedder=embedder, vector_store=store,
                              min_similarity=min_similarity)
    return Agent(
        settings=settings,
        model=provider,
        embedder=embedder,
        vector_store=store,
        planner=Planner(model=provider),
        synthesizer=Synthesizer(model=provider),
        critic=Critic(model=provider),
        dispatcher=ToolDispatcher(tools=[retriever]),
    )


@pytest.fixture
def store_with_data(tmp_path: Path) -> VectorStore:
    store = VectorStore(db_path=str(tmp_path / "fixes.db"), embedding_dims=4)
    chunks = [
        Chunk(chunk_id="c1", source="data\\corpus\\Maintenance_Manual_2024_EN.pdf",
              page=5, text="max pressure is 5 MPa", chunk_index=0),
    ]
    store.add(chunks, [[1.0, 0.0, 0.0, 0.0]], "test")
    return store


@pytest.fixture
def base_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        embedding_provider="mock",
        db_path=str(tmp_path / "base.db"),
        max_agent_steps=6,
        run_timeout_seconds=10.0,
        max_tokens_per_run=100000,
    )


class TestCriticGracefulFallback:
    """A critic that fails (bad JSON / API error) must not kill the run."""

    async def test_critic_provider_error_returns_success(
        self, base_settings, store_with_data
    ):
        # Planner: retrieve then synthesize. Synthesizer: valid answer.
        # Critic: NO scripted response -> MockProvider raises ProviderError.
        provider = MockProvider(
            structured_responses=[
                {"action": "retrieve", "query": "pump pressure",
                 "reasoning": "look up pressure"},
                {"action": "synthesize", "reasoning": "enough evidence"},
                # critic response deliberately missing
            ],
            text_responses=[
                "The maximum pressure is 5 MPa [e1].",
            ],
        )
        agent = make_agent(base_settings, store_with_data, provider)
        result = await agent.run("What is the max pressure?")

        # Before the fix this was status=error (provider_unavailable) and
        # triggered a full-run retry at the API layer.
        assert result["status"] == "done", result
        assert "5 MPa" in result["answer"]
        assert result["citations"], "fallback must still cite sources"

    async def test_critic_timeout_returns_success(
        self, base_settings, store_with_data
    ):
        """Critic that exceeds the remaining budget -> accept synthesis."""
        provider = MockProvider(
            structured_responses=[
                {"action": "retrieve", "query": "pump pressure",
                 "reasoning": "look up pressure"},
                {"action": "synthesize", "reasoning": "enough evidence"},
            ],
            text_responses=["The maximum pressure is 5 MPa [e1]."],
        )

        class SlowCritic(Critic):
            async def verify(self, answer, state):
                import asyncio
                await asyncio.sleep(30)  # longer than run_timeout
                raise AssertionError("should have been cancelled")

        agent = make_agent(base_settings, store_with_data, provider)
        agent.critic = SlowCritic(model=provider)
        result = await agent.run("What is the max pressure?")
        assert result["status"] == "done", result


class TestFallbackCitations:
    """Answers without [eN] markers must still cite their sources."""

    async def test_answer_without_markers_gets_citations(
        self, base_settings, store_with_data
    ):
        provider = MockProvider(
            structured_responses=[
                {"action": "retrieve", "query": "pump pressure",
                 "reasoning": "look up pressure"},
                {"action": "synthesize", "reasoning": "enough evidence"},
                {"verdicts": [
                    {"claim_text": "The maximum pressure is 5 MPa.",
                     "supported": True, "supporting_evidence_id": "e1"}
                ], "all_supported": True, "issues": []},
            ],
            text_responses=["The maximum pressure is 5 MPa."],  # NO [e1]
        )
        agent = make_agent(base_settings, store_with_data, provider)
        result = await agent.run("What is the max pressure?")

        assert result["status"] == "done"
        assert result["citations"], "citations must fall back to evidence"
        assert result["citations"][0]["source"].endswith(
            "Maintenance_Manual_2024_EN.pdf"
        )


class TestZeroChunkRetrieval:
    """Retrieval returning 0 chunks must inform the planner, not stall."""

    async def test_zero_chunks_recorded_as_failure(
        self, base_settings, store_with_data
    ):
        provider = MockProvider(structured_responses=[])
        agent = make_agent(base_settings, store_with_data, provider,
                           min_similarity=1.0)  # nothing can match exactly

        from atlas.models import AgentState
        import time as _time
        state = AgentState(query="test")
        decision = PlanStep(action="retrieve", query="nonexistent topic",
                            reasoning="search")
        await agent._execute_retrieve(state, decision, start_time=_time.monotonic())

        assert state.retrieved_evidence == []
        assert any("0 chunks" in f for f in state.failures), state.failures


class TestPartialResponseCitations:
    """Partial runs must surface the citations of gathered evidence."""

    async def test_partial_includes_citations(self, base_settings, store_with_data):
        # Planner always retrieves; max_steps=1 forces a partial result.
        settings = base_settings.model_copy(update={"max_agent_steps": 1})
        provider = MockProvider(
            structured_responses=[
                {"action": "retrieve", "query": "pump pressure",
                 "reasoning": "look up pressure"},
            ] * 10,
        )
        agent = make_agent(settings, store_with_data, provider)
        result = await agent.run("What is the max pressure?")

        assert result["status"] == "partial"
        assert result["citations"], "partial must carry citations"
        assert result["citations"][0]["source"].endswith(
            "Maintenance_Manual_2024_EN.pdf"
        )


class TestSourceNormalization:
    """Windows-style source paths must be normalized on load."""

    def test_load_normalizes_backslashes(self, tmp_path: Path):
        db = str(tmp_path / "norm.db")
        store = VectorStore(db_path=db, embedding_dims=4)
        store.add(
            [Chunk(chunk_id="w1", source="data\\corpus\\Some Doc.pdf",
                   page=2, text="hello", chunk_index=0)],
            [[0.5, 0.5, 0.5, 0.5]],
            "test",
        )
        store.close()

        reloaded = VectorStore(db_path=db, embedding_dims=4)
        assert reloaded.chunks[0].source == "data/corpus/Some Doc.pdf"

        docs = reloaded.documents()
        assert docs[0]["filename"] == "Some Doc.pdf"
        chunks = reloaded.document_chunks("Some Doc.pdf")
        assert len(chunks) == 1
        reloaded.close()

    def test_partial_response_serializes_with_citations(self, store_with_data):
        from atlas.models import PartialResponse, Citation

        resp = PartialResponse(
            run_id="r", query="q", status="partial", steps_taken=2,
            evidence_count=1, cost_tokens=5, reason="timeout",
            citations=[Citation(evidence_id="e1",
                                source="data/corpus/Maintenance_Manual_2024_EN.pdf",
                                page=5, section=None)],
        )
        data = resp.model_dump()
        assert data["citations"][0]["source"].endswith(
            "Maintenance_Manual_2024_EN.pdf"
        )
