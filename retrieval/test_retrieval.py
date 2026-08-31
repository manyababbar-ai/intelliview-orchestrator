"""
Unit tests for the RAG retrieval pipeline.

Covers:
    - retrieval/documents.py  : clean_text, build_candidate_query,
                                question_to_document, extract_keywords, bank_hash
    - retrieval/embeddings.py : embed_texts (empty-input guard, vector length,
                                count, determinism, different-texts-differ),
                                embed_single_cached (tuple, length, lru_cache)
    - retrieval/index.py      : _cosine_sim, _keyword_scores, _dedup,
                                index_questions_if_changed (empty guard, indexes,
                                skips re-index on hash match),
                                retrieve_question_ids (empty/whitespace guard,
                                all-below-cutoff → [], above-cutoff → ids,
                                k limit, dedup, category filter, no category,
                                empty collection)

Design decisions
----------------
* All sentence-transformers and ChromaDB calls are **mocked** so the suite
  runs fully offline, without GPU, in under a second.
* ``retrieval.embeddings._model`` is replaced with a thin _StubModel that
  produces deterministic 4-dimensional unit vectors, making cosine-similarity
  assertions exact and repeatable.
* ChromaDB is replaced with an in-memory EphemeralClient for
  index_questions_if_changed tests, and with a MagicMock for
  retrieve_question_ids tests where fine-grained control is needed.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import chromadb
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_question(
    qid: str,
    text: str = "Describe your experience with Python.",
    category: str = "technical",
    difficulty: str = "medium",
    tags: list[str] | None = None,
) -> dict:
    return {
        "question_id": qid,
        "text": text,
        "category": category,
        "difficulty": difficulty,
        "tags": tags or [],
    }


# ---------------------------------------------------------------------------
# Stub embedding model
# ---------------------------------------------------------------------------

class _StubModel:
    """Fake SentenceTransformer: returns a deterministic 4-dim unit vector."""

    DIM = 4

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        vecs = []
        for t in texts:
            seed = hash(t) % (2 ** 31)
            rng = np.random.default_rng(seed)
            v = rng.random(self.DIM).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.array(vecs)


@pytest.fixture(scope="session", autouse=True)
def ephemeral_chroma_client():
    """Replace the module-level PersistentClient in index.py with an
    EphemeralClient for the entire test session.

    index.py creates ``_client = chromadb.PersistentClient(...)`` at import
    time, which acquires an exclusive on-disk lock. Swapping it here prevents
    that lock from being held during tests and avoids inter-test interference.
    """
    import retrieval.index as idx_mod

    mem_client = chromadb.EphemeralClient()
    original = idx_mod._client
    idx_mod._client = mem_client
    yield mem_client
    idx_mod._client = original


@pytest.fixture(autouse=False)
def stub_embedding_model():
    """Replace the real SentenceTransformer with _StubModel."""
    import retrieval.embeddings as emb_mod

    original = emb_mod._model
    emb_mod._model = _StubModel()
    emb_mod.embed_single_cached.cache_clear()
    yield
    emb_mod._model = original
    emb_mod.embed_single_cached.cache_clear()


# ---------------------------------------------------------------------------
# retrieval/documents.py
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_normalises_whitespace(self):
        from retrieval.documents import clean_text
        assert clean_text("  hello   world  ") == "hello world"

    def test_collapses_internal_newlines(self):
        from retrieval.documents import clean_text
        assert clean_text("line1\n\nline2") == "line1 line2"

    def test_empty_string_raises(self):
        from retrieval.documents import clean_text
        with pytest.raises(ValueError, match="empty"):
            clean_text("")

    def test_whitespace_only_raises(self):
        from retrieval.documents import clean_text
        with pytest.raises(ValueError, match="empty"):
            clean_text("   \t\n  ")

    def test_none_raises(self):
        from retrieval.documents import clean_text
        with pytest.raises((ValueError, AttributeError)):
            clean_text(None)  # type: ignore[arg-type]


class TestBuildCandidateQuery:
    def test_combines_resume_and_jd(self):
        from retrieval.documents import build_candidate_query
        result = build_candidate_query(
            resume_text="Python developer with 5 years experience",
            jd_text="Backend engineer with Python and FastAPI",
        )
        assert "Job requirements:" in result
        assert "Candidate background:" in result
        assert "FastAPI" in result
        assert "Python developer" in result

    def test_empty_resume_raises(self):
        from retrieval.documents import build_candidate_query
        with pytest.raises(ValueError):
            build_candidate_query(resume_text="", jd_text="Some JD")

    def test_empty_jd_raises(self):
        from retrieval.documents import build_candidate_query
        with pytest.raises(ValueError):
            build_candidate_query(resume_text="Some resume", jd_text="")


class TestQuestionToDocument:
    def test_includes_text_category_and_tags(self):
        from retrieval.documents import question_to_document
        q = _make_question("q1", text="What is a REST API?", category="technical", tags=["api", "http"])
        doc = question_to_document(q)
        assert "What is a REST API?" in doc
        assert "technical" in doc
        assert "api" in doc
        assert "http" in doc

    def test_no_tags_produces_empty_tag_section(self):
        from retrieval.documents import question_to_document
        q = _make_question("q1", text="Tell me about yourself.", category="behavioral", tags=[])
        doc = question_to_document(q)
        assert "behavioral" in doc
        assert "tags:" in doc

    def test_none_tags_handled(self):
        from retrieval.documents import question_to_document
        q = {"question_id": "q1", "text": "Hello?", "category": "behavioral", "tags": None}
        doc = question_to_document(q)
        assert "Hello?" in doc


class TestExtractKeywords:
    def test_returns_set(self):
        from retrieval.documents import extract_keywords
        assert isinstance(extract_keywords("Python FastAPI REST"), set)

    def test_strips_punctuation(self):
        from retrieval.documents import extract_keywords
        result = extract_keywords("Hello, world! This is a test.")
        assert "hello," not in result
        assert "hello" in result or "world" in result

    def test_filters_short_tokens(self):
        from retrieval.documents import extract_keywords
        result = extract_keywords("I am a Python developer")
        assert "i" not in result
        assert "am" not in result
        assert "a" not in result
        assert "python" in result

    def test_lowercases_tokens(self):
        from retrieval.documents import extract_keywords
        result = extract_keywords("FastAPI Django Flask")
        assert "fastapi" in result
        assert "FastAPI" not in result

    def test_empty_text_raises(self):
        from retrieval.documents import extract_keywords
        with pytest.raises(ValueError):
            extract_keywords("")


class TestBankHash:
    def test_deterministic(self):
        from retrieval.documents import bank_hash
        questions = [_make_question("q1"), _make_question("q2")]
        assert bank_hash(questions) == bank_hash(questions)

    def test_order_independent(self):
        from retrieval.documents import bank_hash
        q1, q2 = _make_question("q1"), _make_question("q2")
        assert bank_hash([q1, q2]) == bank_hash([q2, q1])

    def test_different_content_gives_different_hash(self):
        from retrieval.documents import bank_hash
        q_a = _make_question("q1", text="Tell me about yourself.")
        q_b = _make_question("q1", text="Describe a challenge you overcame.")
        assert bank_hash([q_a]) != bank_hash([q_b])


# ---------------------------------------------------------------------------
# retrieval/embeddings.py
# ---------------------------------------------------------------------------

class TestEmbedTexts:
    def test_empty_list_raises(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        with pytest.raises(ValueError, match="No texts provided"):
            embed_texts([])

    def test_returns_list_of_lists(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        result = embed_texts(["Hello world"])
        assert isinstance(result, list)
        assert isinstance(result[0], list)

    def test_vector_length_matches_model_dim(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        result = embed_texts(["some text"])
        assert len(result[0]) == _StubModel.DIM

    def test_multiple_texts_correct_count(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        result = embed_texts(["first", "second", "third"])
        assert len(result) == 3

    def test_all_vectors_same_length(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        result = embed_texts(["short", "a much longer sentence about machine learning"])
        assert len(result[0]) == len(result[1])

    def test_deterministic_for_same_input(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        assert embed_texts(["hello"]) == embed_texts(["hello"])

    def test_different_texts_give_different_vectors(self, stub_embedding_model):
        from retrieval.embeddings import embed_texts
        v1 = embed_texts(["python programming"])
        v2 = embed_texts(["behavioural interview"])
        assert v1 != v2


class TestEmbedSingleCached:
    def test_returns_tuple(self, stub_embedding_model):
        from retrieval.embeddings import embed_single_cached
        assert isinstance(embed_single_cached("hello"), tuple)

    def test_length_matches_dim(self, stub_embedding_model):
        from retrieval.embeddings import embed_single_cached
        assert len(embed_single_cached("hello")) == _StubModel.DIM

    def test_cache_returns_same_object(self, stub_embedding_model):
        from retrieval.embeddings import embed_single_cached
        r1 = embed_single_cached("cached text")
        r2 = embed_single_cached("cached text")
        assert r1 is r2  # lru_cache identity


# ---------------------------------------------------------------------------
# retrieval/index.py — pure helpers (no I/O)
# ---------------------------------------------------------------------------

class TestCosineSim:
    def test_identical_vectors_returns_one(self):
        from retrieval.index import _cosine_sim
        v = [1.0, 0.0, 0.0, 0.0]
        assert abs(_cosine_sim(v, v) - 1.0) < 1e-6

    def test_orthogonal_vectors_returns_zero(self):
        from retrieval.index import _cosine_sim
        assert abs(_cosine_sim([1.0, 0.0], [0.0, 1.0])) < 1e-6

    def test_zero_vector_returns_zero(self):
        from retrieval.index import _cosine_sim
        assert _cosine_sim([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_antiparallel_vectors_return_minus_one(self):
        from retrieval.index import _cosine_sim
        assert abs(_cosine_sim([1.0, 0.0], [-1.0, 0.0]) - (-1.0)) < 1e-6


class TestKeywordScores:
    def test_exact_keyword_overlap(self):
        from retrieval.index import _keyword_scores
        candidates = {"q1": {"keywords": "python fastapi rest api"}}
        scores = _keyword_scores("python api developer", candidates)
        assert "q1" in scores
        assert scores["q1"] > 0.0

    def test_no_overlap_returns_zero_or_absent(self):
        from retrieval.index import _keyword_scores
        candidates = {"q1": {"keywords": "javascript nodejs"}}
        scores = _keyword_scores("python machine learning", candidates)
        assert scores.get("q1", 0.0) == 0.0

    def test_empty_query_keywords_returns_empty(self):
        from retrieval.index import _keyword_scores
        # All tokens ≤ 2 chars → extract_keywords produces nothing
        candidates = {"q1": {"keywords": "python"}}
        scores = _keyword_scores("a b c", candidates)
        assert scores == {}

    def test_empty_doc_keywords_skipped(self):
        from retrieval.index import _keyword_scores
        candidates = {"q1": {"keywords": ""}}
        scores = _keyword_scores("python developer", candidates)
        assert "q1" not in scores


class TestDedup:
    def _unit(self, dim: int, idx: int) -> list[float]:
        v = [0.0] * dim
        v[idx % dim] = 1.0
        return v

    def test_keeps_all_dissimilar(self):
        from retrieval.index import _dedup
        emb = {
            "q1": self._unit(4, 0),
            "q2": self._unit(4, 1),
            "q3": self._unit(4, 2),
        }
        assert _dedup(["q1", "q2", "q3"], emb, k=3) == ["q1", "q2", "q3"]

    def test_removes_near_duplicate(self):
        from retrieval.index import _dedup
        identical = [1.0, 0.0, 0.0, 0.0]
        emb = {"q1": identical, "q2": identical, "q3": self._unit(4, 1)}
        result = _dedup(["q1", "q2", "q3"], emb, k=3)
        assert "q1" in result
        assert "q2" not in result  # exact duplicate of q1
        assert "q3" in result

    def test_respects_k_limit(self):
        from retrieval.index import _dedup
        emb = {f"q{i}": self._unit(4, i) for i in range(3)}
        assert len(_dedup(["q0", "q1", "q2"], emb, k=2)) == 2

    def test_preserves_rank_order(self):
        from retrieval.index import _dedup
        emb = {"q1": self._unit(4, 0), "q2": self._unit(4, 1)}
        result = _dedup(["q1", "q2"], emb, k=10)
        assert result.index("q1") < result.index("q2")

    def test_empty_input_returns_empty(self):
        from retrieval.index import _dedup
        assert _dedup([], {}, k=5) == []


# ---------------------------------------------------------------------------
# retrieval/index.py — index_questions_if_changed
# ---------------------------------------------------------------------------

class TestIndexQuestionsIfChanged:
    def test_empty_questions_raises(self):
        from retrieval.index import index_questions_if_changed
        with pytest.raises(ValueError, match="No questions provided"):
            index_questions_if_changed([])

    def test_indexes_new_questions(self, stub_embedding_model, ephemeral_chroma_client):
        """Uses the session-scoped EphemeralClient already wired into index.py."""
        from retrieval import index as idx_mod

        # Reset so previous tests don't leave stale data for this assertion.
        try:
            ephemeral_chroma_client.delete_collection("questions")
        except Exception:
            pass  # collection may not exist yet on a fresh EphemeralClient

        questions = [
            _make_question("idx_q1", "What is polymorphism?", "technical"),
            _make_question("idx_q2", "Describe a conflict you handled.", "behavioral"),
        ]
        idx_mod.index_questions_if_changed(questions)
        col = ephemeral_chroma_client.get_or_create_collection("questions")
        assert col.count() == 2

    def test_skips_reindex_when_hash_unchanged(self, stub_embedding_model, ephemeral_chroma_client):
        from retrieval import index as idx_mod

        try:
            ephemeral_chroma_client.delete_collection("questions")
        except Exception:
            pass  # collection may not exist yet

        questions = [_make_question("idx_q3", "Tell me about a time you failed.")]
        idx_mod.index_questions_if_changed(questions)
        col = ephemeral_chroma_client.get_or_create_collection("questions")
        count_after_first = col.count()

        idx_mod.index_questions_if_changed(questions)  # same bank → hash match → no re-upsert
        assert col.count() == count_after_first


# ---------------------------------------------------------------------------
# retrieval/index.py — retrieve_question_ids
# ---------------------------------------------------------------------------

def _build_mock_collection(
    ids: list[str],
    distances: list[float],
    metadatas: list[dict],
    embeddings: list[list[float]],
) -> MagicMock:
    col = MagicMock()
    col.count.return_value = len(ids)
    col.query.return_value = {
        "ids": [ids],
        "distances": [distances],
        "metadatas": [metadatas],
        "embeddings": [embeddings],
    }
    return col


class TestRetrieveQuestionIds:
    _DIM = 4

    def _orthogonal_emb(self, n: int) -> list[list[float]]:
        base = np.eye(self._DIM)
        return [base[i % self._DIM].tolist() for i in range(n)]

    def test_empty_query_raises(self, stub_embedding_model):
        from retrieval.index import retrieve_question_ids
        with pytest.raises(ValueError, match="empty"):
            retrieve_question_ids("")

    def test_whitespace_query_raises(self, stub_embedding_model):
        from retrieval.index import retrieve_question_ids
        with pytest.raises(ValueError, match="empty"):
            retrieve_question_ids("   ")

    def test_returns_empty_when_all_below_cutoff(self, stub_embedding_model):
        """distance=0.99 → vector_score≈0.01 → fused score << 0.35 cutoff."""
        from retrieval import index as idx_mod

        ids = ["q1", "q2"]
        distances = [0.99, 0.98]
        metadatas = [{"category": "technical", "keywords": "xyz abc"} for _ in ids]
        embs = self._orthogonal_emb(len(ids))

        mock_col = _build_mock_collection(ids, distances, metadatas, embs)
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[self._orthogonal_emb(1)[0]]):
            result = idx_mod.retrieve_question_ids("completely unrelated query text")

        assert result == []

    def test_returns_ids_above_cutoff(self, stub_embedding_model):
        """distance=0.05 → vector_score=0.95 >> 0.35 cutoff."""
        from retrieval import index as idx_mod

        ids = ["q1", "q2"]
        distances = [0.05, 0.06]
        metadatas = [{"category": "technical", "keywords": "python api"} for _ in ids]
        embs = self._orthogonal_emb(len(ids))

        mock_col = _build_mock_collection(ids, distances, metadatas, embs)
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[self._orthogonal_emb(1)[0]]):
            result = idx_mod.retrieve_question_ids("python api developer", k=5)

        assert set(result) == {"q1", "q2"}

    def test_respects_k_limit(self, stub_embedding_model):
        from retrieval import index as idx_mod

        n = 5
        ids = [f"q{i}" for i in range(n)]
        distances = [0.05] * n
        metadatas = [{"category": "technical", "keywords": "python"} for _ in ids]
        embs = self._orthogonal_emb(n)

        mock_col = _build_mock_collection(ids, distances, metadatas, embs)
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[self._orthogonal_emb(1)[0]]):
            result = idx_mod.retrieve_question_ids("python developer", k=2)

        assert len(result) <= 2

    def test_dedup_removes_near_duplicates_in_results(self, stub_embedding_model):
        """q1 and q2 share an identical embedding → q2 is removed by dedup."""
        from retrieval import index as idx_mod

        identical_emb = [1.0, 0.0, 0.0, 0.0]
        ids = ["q1", "q2", "q3"]
        distances = [0.02, 0.03, 0.04]
        metadatas = [{"category": "technical", "keywords": "python api"} for _ in ids]
        embs = [identical_emb, identical_emb, [0.0, 1.0, 0.0, 0.0]]

        mock_col = _build_mock_collection(ids, distances, metadatas, embs)
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[self._orthogonal_emb(1)[0]]):
            result = idx_mod.retrieve_question_ids("python developer", k=10)

        assert "q1" in result
        assert "q2" not in result
        assert "q3" in result

    def test_category_filter_passed_to_collection(self, stub_embedding_model):
        from retrieval import index as idx_mod

        mock_col = MagicMock()
        mock_col.count.return_value = 0
        mock_col.query.return_value = {
            "ids": [[]], "distances": [[]], "metadatas": [[]], "embeddings": [[]]
        }
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[[0.1, 0.2, 0.3, 0.4]]):
            idx_mod.retrieve_question_ids("system design question", k=5, category="technical")

        call_kwargs = mock_col.query.call_args.kwargs
        assert call_kwargs.get("where") == {"category": "technical"}

    def test_no_category_filter_passes_none(self, stub_embedding_model):
        from retrieval import index as idx_mod

        mock_col = MagicMock()
        mock_col.count.return_value = 0
        mock_col.query.return_value = {
            "ids": [[]], "distances": [[]], "metadatas": [[]], "embeddings": [[]]
        }
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[[0.1, 0.2, 0.3, 0.4]]):
            idx_mod.retrieve_question_ids("some question", k=5, category=None)

        call_kwargs = mock_col.query.call_args.kwargs
        assert call_kwargs.get("where") is None

    def test_empty_collection_returns_empty(self, stub_embedding_model):
        from retrieval import index as idx_mod

        mock_col = MagicMock()
        mock_col.count.return_value = 0
        mock_col.query.return_value = {
            "ids": [[]], "distances": [[]], "metadatas": [[]], "embeddings": [[]]
        }
        with patch.object(idx_mod, "get_collection", return_value=mock_col), \
             patch.object(idx_mod, "embed_texts", return_value=[[0.1, 0.2, 0.3, 0.4]]):
            result = idx_mod.retrieve_question_ids("any query here", k=5)

        assert result == []
