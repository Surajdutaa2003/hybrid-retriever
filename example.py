"""
Example usage of HybridRetriever

Run:
    python example.py
"""

from retriever import HybridRetriever

documents = [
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

query = "What is used for search ranking?"

print("=" * 60)
print("Example 1: Basic Hybrid Retrieval (BM25 + Vector + RRF)")
print("=" * 60)

retriever = HybridRetriever(documents)
results = retriever.retrieve(query, top_k=3)

print(f"\nQuery: {query}\n")
for i, (doc, score) in enumerate(results, 1):
    print(f"{i}. {doc}")
    print(f"   RRF Score: {score}\n")


print("=" * 60)
print("Example 2: With Cross-Encoder Reranking")
print("=" * 60)

retriever_with_reranker = HybridRetriever(documents, use_reranker=True)
results_reranked = retriever_with_reranker.retrieve(query, top_k=3)

print(f"\nQuery: {query}\n")
for i, (doc, score) in enumerate(results_reranked, 1):
    print(f"{i}. {doc}")
    print(f"   Rerank Score: {score}\n")