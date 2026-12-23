"""Deployment safety regression tests.

These exist because of a real production incident (December 2026):
``.gitignore`` listed ``data/atlas.db`` — the vector store that IS the
agent's knowledge base — so a fresh ``git init && git add . && git push``
shipped a repo without it. The Render deployment came up with an EMPTY
knowledge base and refused every query with a misleading "out of scope"
while localhost kept working (the file still existed on disk).

If these tests fail, the repo is no longer deployable. Fix the repo, not
the tests.
"""

from __future__ import annotations

import fnmatch
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_PATH = REPO_ROOT / "data" / "atlas.db"


def _gitignore_rules() -> list[str]:
    """Active ignore rules from .gitignore (no comments, no negations)."""
    gitignore = REPO_ROOT / ".gitignore"
    assert gitignore.exists(), ".gitignore is missing from the repo"
    rules: list[str] = []
    for raw in gitignore.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        rules.append(line)
    return rules


def _rule_ignores_path(rule: str, path: str) -> bool:
    """Best-effort check: would this gitignore rule ignore ``path``?"""
    if rule.endswith("/"):
        return path.startswith(rule) or path.split("/")[0] == rule.rstrip("/")
    if rule == path or rule == path.split("/")[0]:
        return True
    return fnmatch.fnmatch(path, rule) or fnmatch.fnmatch(path.split("/")[-1], rule)


class TestKnowledgeBaseShipsWithRepo:
    """The vector DB must never be excluded from the repo again."""

    def test_gitignore_does_not_exclude_the_vector_db(self):
        offenders = [
            r for r in _gitignore_rules() if _rule_ignores_path(r, "data/atlas.db")
        ]
        assert not offenders, (
            f".gitignore rule(s) {offenders} would exclude data/atlas.db — "
            "the agent's entire knowledge base. A repo without it deploys "
            "with 0 chunks and refuses every query (see DEPLOYMENT.md → "
            "Troubleshooting)."
        )

    def test_gitattributes_marks_the_db_binary(self):
        attrs = REPO_ROOT / ".gitattributes"
        assert attrs.exists(), (
            ".gitattributes is missing — add 'data/atlas.db binary' so git "
            "never line-ending-converts or text-merges the SQLite store."
        )
        text = attrs.read_text(encoding="utf-8")
        assert "data/atlas.db" in text and "binary" in text

    def test_vector_db_exists_and_has_chunks(self):
        assert KB_PATH.exists(), (
            "data/atlas.db is missing — the knowledge base must be committed "
            "with the repo (see DEPLOYMENT.md Step 1). Without it every "
            "deployment refuses every query."
        )
        size = KB_PATH.stat().st_size
        assert size > 1_000_000, (
            f"data/atlas.db is only {size} bytes — expected the ~24 MB "
            "production vector store (2,067 chunks)."
        )
        conn = sqlite3.connect(str(KB_PATH))
        try:
            (count,) = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        finally:
            conn.close()
        assert count > 1000, (
            f"data/atlas.db has only {count} chunks — expected ~2,067. "
            "Re-ingest the corpus before pushing."
        )

    def test_fallback_corpus_text_files_exist(self):
        """Startup self-healing re-ingests these if the DB is ever lost."""
        corpus = REPO_ROOT / "data" / "corpus"
        assert corpus.is_dir(), "data/corpus/ is missing from the repo"
        text_files = [
            p for p in corpus.iterdir()
            if p.is_file() and p.suffix.lower() in (".txt", ".md", ".markdown")
        ]
        assert text_files, (
            "data/corpus has no .txt/.md fallback documents — the startup "
            "self-healing path would have nothing to ingest."
        )
