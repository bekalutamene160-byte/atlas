"""Ingestion pipeline robustness tests (post-incident hardening).

The startup self-healing path calls IngestionPipeline.run() against
whatever data/corpus contains. These tests pin down the guards added so
that an empty or unusual corpus can never crash startup or silently
corrupt the store.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas.config import Settings
from atlas.ingestion.pipeline import IngestionPipeline


def _settings(tmp_path: Path, corpus: str, db_name: str = "test.db") -> Settings:
    return Settings(
        llm_provider="mock",
        embedding_provider="mock",
        db_path=str(tmp_path / db_name),
        corpus_path=corpus,
        embedding_dimensions=16,
    )


class TestIngestionPipelineGuards:
    async def test_empty_corpus_directory_returns_zero_stats(self, tmp_path):
        """A corpus dir with no parsable files must not crash (embed([]))."""
        (tmp_path / "empty_corpus").mkdir()
        pipeline = IngestionPipeline(
            settings=_settings(tmp_path, str(tmp_path / "empty_corpus"))
        )
        try:
            stats = await pipeline.run()
        finally:
            pipeline.close()
        assert stats["documents_parsed"] == 0
        assert stats["chunks_created"] == 0
        assert stats["embeddings_computed"] == 0
        assert pipeline.vector_store.size == 0

    async def test_text_corpus_ingests_end_to_end_with_mock_embedder(self, tmp_path):
        """The exact path the startup self-healing takes on a DB-less deploy."""
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "spec.txt").write_text(
            "ATLAS-3 PUMP SPEC\n"
            "Maximum operating pressure: 5 MPa\n"
            "Maximum operating temperature: 80 C\n",
            encoding="utf-8",
        )
        pipeline = IngestionPipeline(settings=_settings(tmp_path, str(corpus)))
        try:
            stats = await pipeline.run()
            assert stats["documents_parsed"] == 1
            assert stats["chunks_created"] >= 1
            assert stats["embeddings_computed"] == stats["chunks_created"]
            assert pipeline.vector_store.size == stats["chunks_created"]
        finally:
            pipeline.close()

    async def test_missing_corpus_directory_raises_file_not_found(self, tmp_path):
        """A missing corpus dir is a hard error (the caller logs + degrades)."""
        pipeline = IngestionPipeline(
            settings=_settings(tmp_path, str(tmp_path / "does_not_exist"))
        )
        try:
            with pytest.raises(FileNotFoundError):
                await pipeline.run()
        finally:
            pipeline.close()

    async def test_ingestion_is_idempotent_on_rerun(self, tmp_path):
        """Re-running ingestion must not duplicate chunks (deterministic IDs).

        Docker runs uvicorn with 2 workers; each worker could attempt
        self-healing ingestion concurrently. Deterministic chunk IDs +
        INSERT OR IGNORE must keep the store deduplicated.
        """
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "spec.txt").write_text(
            "Maximum operating pressure: 5 MPa", encoding="utf-8"
        )
        settings = _settings(tmp_path, str(corpus))
        pipeline = IngestionPipeline(settings=settings)
        try:
            first = await pipeline.run()
            second = await pipeline.run()
            assert second["chunks_created"] == first["chunks_created"]
            assert pipeline.vector_store.size == first["chunks_created"]
        finally:
            pipeline.close()
