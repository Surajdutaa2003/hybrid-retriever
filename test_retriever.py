"""
Tests for HybridRetriever

Run:
    pytest test_retriever.py -v
"""

import pytest
from retriever import HybridRetriever


# ─── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def documents():
    return [
        "Python is a high-level programming language known for its simplicity",
        "Machine learning is a subset of artificial intelligence",
        "FAISS is a library for efficient vector similarity search",
        "BM25 is a ranking function used in information retrieval and search engines",
        "RAG systems combine retrieval and generation for question answering",
        "Reciprocal Rank Fusion combines results from multiple ranking systems",
        "Cross-encoders are used for reranking retrieved documents",
        "Dense retrieval uses neural embeddings to find semantically similar documents",
        "Sparse retrieval methods like TF-IDF rely on exact keyword matching",
        "Hybrid search combines sparse and dense retrieval for better results",
    ]


@pytest.fixture
def retriever(documents):
    return HybridRetriever(documents)


@pytest.fixture
def retriever_with_reranker(documents):
    return HybridRetriever(documents, use_reranker=True)


# ─── Initialization Tests ────────────────────────────────────────────────────

class TestInitialization:

    def test_basic_init(self, documents):
        retriever = HybridRetriever(documents)
        assert retriever.documents == documents
        assert retriever.bm25 is not None
        assert retriever.index is not None
        assert retriever.rrf_k == 60

    def test_custom_rrf_k(self, documents):
        retriever = HybridRetriever(documents, rrf_k=30)
        assert retriever.rrf_k == 30

    def test_reranker_not_loaded_by_default(self, retriever):
        assert retriever.reranker is None
        assert retriever.use_reranker is False

    def test_reranker_loaded_when_enabled(self, retriever_with_reranker):
        assert retriever_with_reranker.reranker is not None
        assert retriever_with_reranker.use_reranker is True

    def test_single_document(self):
        retriever = HybridRetriever(["Only one document here"])
        assert len(retriever.documents) == 1


# ─── BM25 Search Tests ───────────────────────────────────────────────────────

class TestBM25Search:

    def test_returns_correct_count(self, retriever):
        results = retriever.bm25_search("search ranking", top_k=3)
        assert len(results) == 3

    def test_returns_tuples(self, retriever):
        results = retriever.bm25_search("search ranking", top_k=3)
        for doc_id, score in results:
            assert isinstance(doc_id, int)
            assert isinstance(score, float)

    def test_sorted_by_score_descending(self, retriever):
        results = retriever.bm25_search("search ranking", top_k=5)
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_valid_doc_indices(self, retriever, documents):
        results = retriever.bm25_search("retrieval", top_k=5)
        for doc_id, _ in results:
            assert 0 <= doc_id < len(documents)

    def test_case_insensitive(self, retriever):
        results_lower = retriever.bm25_search("bm25", top_k=3)
        results_upper = retriever.bm25_search("BM25", top_k=3)
        assert [doc_id for doc_id, _ in results_lower] == [doc_id for doc_id, _ in results_upper]


# ─── Vector Search Tests ─────────────────────────────────────────────────────

class TestVectorSearch:

    def test_returns_correct_count(self, retriever):
        results = retriever.vector_search("vector similarity", top_k=3)
        assert len(results) == 3

    def test_returns_tuples(self, retriever):
        results = retriever.vector_search("vector similarity", top_k=3)
        for doc_id, score in results:
            assert isinstance(doc_id, int)
            assert isinstance(score, float)

    def test_cosine_scores_in_range(self, retriever):
        results = retriever.vector_search("machine learning", top_k=5)
        for _, score in results:
            assert -1.0 <= score <= 1.0

    def test_valid_doc_indices(self, retriever, documents):
        results = retriever.vector_search("neural embeddings", top_k=5)
        for doc_id, _ in results:
            assert 0 <= doc_id < len(documents)


# ─── RRF Fusion Tests ────────────────────────────────────────────────────────

class TestRRFFusion:

    def test_combines_both_result_lists(self, retriever):
        bm25_results = [(0, 1.5), (1, 1.2), (2, 0.8)]
        vector_results = [(2, 0.95), (3, 0.88), (0, 0.75)]
        fused = retriever.rrf_fusion(bm25_results, vector_results)
        fused_ids = [doc_id for doc_id, _ in fused]
        assert 0 in fused_ids
        assert 2 in fused_ids

    def test_sorted_by_score_descending(self, retriever):
        bm25_results = [(0, 1.5), (1, 1.2), (2, 0.8)]
        vector_results = [(2, 0.95), (3, 0.88), (0, 0.75)]
        fused = retriever.rrf_fusion(bm25_results, vector_results)
        scores = [score for _, score in fused]
        assert scores == sorted(scores, reverse=True)

    def test_doc_appearing_in_both_lists_gets_higher_score(self, retriever):
        # doc_id=0 appears in both lists at rank 0
        bm25_results = [(0, 1.5), (1, 1.2)]
        vector_results = [(0, 0.95), (2, 0.88)]
        fused = retriever.rrf_fusion(bm25_results, vector_results)
        fused_dict = dict(fused)
        # doc 0 (in both) should score higher than doc 1 or 2 (in one only)
        assert fused_dict[0] > fused_dict.get(1, 0)
        assert fused_dict[0] > fused_dict.get(2, 0)

    def test_rrf_score_formula(self, retriever):
        k = retriever.rrf_k  # 60
        bm25_results = [(0, 1.0)]
        vector_results = [(0, 1.0)]
        fused = retriever.rrf_fusion(bm25_results, vector_results)
        expected_score = 1.0 / (k + 1) + 1.0 / (k + 1)
        assert abs(fused[0][1] - expected_score) < 1e-9

    def test_empty_bm25_results(self, retriever):
        vector_results = [(0, 0.9), (1, 0.8)]
        fused = retriever.rrf_fusion([], vector_results)
        assert len(fused) == 2

    def test_empty_vector_results(self, retriever):
        bm25_results = [(0, 1.5), (1, 1.2)]
        fused = retriever.rrf_fusion(bm25_results, [])
        assert len(fused) == 2


# ─── Retrieve Tests ──────────────────────────────────────────────────────────

class TestRetrieve:

    def test_returns_correct_count(self, retriever):
        results = retriever.retrieve("search ranking", top_k=3)
        assert len(results) == 3

    def test_returns_strings_and_scores(self, retriever):
        results = retriever.retrieve("vector search", top_k=3)
        for doc, score in results:
            assert isinstance(doc, str)
            assert isinstance(score, float)

    def test_returned_docs_are_from_corpus(self, retriever, documents):
        results = retriever.retrieve("machine learning", top_k=3)
        for doc, _ in results:
            assert doc in documents

    def test_top_k_1(self, retriever):
        results = retriever.retrieve("BM25 ranking", top_k=1)
        assert len(results) == 1

    def test_relevant_doc_in_top_results(self, retriever):
        results = retriever.retrieve("BM25 ranking function search engines", top_k=3)
        top_docs = [doc for doc, _ in results]
        assert any("BM25" in doc for doc in top_docs)

    def test_retrieve_with_reranker(self, retriever_with_reranker):
        results = retriever_with_reranker.retrieve("search ranking", top_k=3)
        assert len(results) == 3
        for doc, score in results:
            assert isinstance(doc, str)
            assert isinstance(score, float)

    def test_reranker_not_initialized_raises_error(self, retriever):
        with pytest.raises(ValueError, match="Reranker not initialized"):
            retriever.rerank("query", [(0, 0.5), (1, 0.4)], top_k=2)

    def test_scores_are_rounded(self, retriever):
        results = retriever.retrieve("hybrid retrieval", top_k=3)
        for _, score in results:
            assert score == round(score, 6)