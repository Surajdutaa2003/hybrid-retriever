
"""
Hybrid Retriever with BM25 + FAISS Vector Search + RRF Fusion

A generic, vendor-independent hybrid retrieval system that combines:
- BM25 (sparse retrieval) via rank-bm25
- Dense vector search via FAISS
- Reciprocal Rank Fusion (RRF) for result combination
- Optional cross-encoder reranking

Requirements:
    pip install rank-bm25 sentence-transformers faiss-cpu numpy
"""

from typing import List, Tuple, Optional
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np


class HybridRetriever:
    """
    A hybrid retriever combining BM25 sparse retrieval and FAISS dense vector
    search, fused using Reciprocal Rank Fusion (RRF).

    Optionally supports cross-encoder reranking for improved precision.

    Args:
        documents (List[str]): List of documents to index.
        embedding_model (str): Sentence-transformers model name for dense retrieval.
            Defaults to 'all-MiniLM-L6-v2'.
        use_reranker (bool): Whether to apply cross-encoder reranking on final results.
            Defaults to False.
        reranker_model (str): Cross-encoder model for reranking.
            Defaults to 'cross-encoder/ms-marco-MiniLM-L-6-v2'.
        rrf_k (int): RRF constant. Higher value reduces impact of rank differences.
            Defaults to 60.

    Example:
        >>> documents = [
        ...     "Python is a programming language",
        ...     "FAISS is used for vector similarity search",
        ...     "BM25 is a ranking function used in search engines",
        ... ]
        >>> retriever = HybridRetriever(documents)
        >>> results = retriever.retrieve("vector search", top_k=2)
        >>> for doc, score in results:
        ...     print(f"{doc} | score: {score:.4f}")
    """

    def __init__(
        self,
        documents: List[str],
        embedding_model: str = "all-MiniLM-L6-v2",
        use_reranker: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
    ):
        self.documents = documents
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker

        # --- BM25 setup ---
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

        # --- Dense embedding model ---
        self.embedding_model = SentenceTransformer(embedding_model)

        # --- FAISS index ---
        embeddings = self.embedding_model.encode(documents, show_progress_bar=False)
        self.embeddings = np.array(embeddings).astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(self.embeddings)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product = cosine after normalization
        self.index.add(self.embeddings)

        # --- Optional reranker ---
        self.reranker: Optional[CrossEncoder] = None
        if use_reranker:
            self.reranker = CrossEncoder(reranker_model)

    def bm25_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        BM25 sparse retrieval.

        Args:
            query (str): Search query.
            top_k (int): Number of top results to return.

        Returns:
            List of (doc_index, bm25_score) tuples sorted by score descending.
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def vector_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Dense vector search using FAISS.

        Args:
            query (str): Search query.
            top_k (int): Number of top results to return.

        Returns:
            List of (doc_index, cosine_similarity) tuples sorted by score descending.
        """
        query_embedding = self.embedding_model.encode(
            [query], show_progress_bar=False
        )
        query_embedding = np.array(query_embedding).astype("float32")
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0])]
        return results

    def rrf_fusion(
        self,
        bm25_results: List[Tuple[int, float]],
        vector_results: List[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        """
        Reciprocal Rank Fusion (RRF) to combine BM25 and vector search results.

        RRF score formula: sum(1 / (k + rank)) across all result lists.

        Args:
            bm25_results: Ranked list of (doc_index, score) from BM25.
            vector_results: Ranked list of (doc_index, score) from vector search.

        Returns:
            List of (doc_index, rrf_score) tuples sorted by fused score descending.
        """
        rrf_scores: dict = {}

        for rank, (doc_id, _) in enumerate(bm25_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, (doc_id, _) in enumerate(vector_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked

    def rerank(self, query: str, candidates: List[Tuple[int, float]], top_k: int) -> List[Tuple[int, float]]:
        """
        Cross-encoder reranking on fused candidates.

        Args:
            query (str): Original search query.
            candidates: List of (doc_index, score) from RRF fusion.
            top_k (int): Number of final results.

        Returns:
            Reranked list of (doc_index, rerank_score) tuples.
        """
        if self.reranker is None:
            raise ValueError("Reranker not initialized. Set use_reranker=True.")

        pairs = [[query, self.documents[doc_id]] for doc_id, _ in candidates]
        rerank_scores = self.reranker.predict(pairs)

        reranked = sorted(
            zip([doc_id for doc_id, _ in candidates], [float(s) for s in rerank_scores]),
            key=lambda x: x[1],
            reverse=True,
        )
        return reranked[:top_k]

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve top-k documents using hybrid search (BM25 + vector + RRF),
        with optional cross-encoder reranking.

        Args:
            query (str): Search query.
            top_k (int): Number of results to return.

        Returns:
            List of (document_text, score) tuples sorted by relevance.
        """
        bm25_results = self.bm25_search(query, top_k=top_k * 2)
        vector_results = self.vector_search(query, top_k=top_k * 2)

        fused = self.rrf_fusion(bm25_results, vector_results)

        if self.use_reranker and self.reranker is not None:
            final_ranked = self.rerank(query, fused, top_k=top_k)
        else:
            final_ranked = fused[:top_k]

        return [(self.documents[doc_id], round(score, 6)) for doc_id, score in final_ranked]