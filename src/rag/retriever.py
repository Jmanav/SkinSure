"""Hybrid retriever: semantic (vector) + keyword (BM25) with reciprocal rank fusion.

Medical terms like "ketoconazole" need exact keyword matching. General descriptions
like "fungal infection on darker skin" need semantic matching. The hybrid retriever
runs both and fuses the results.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from src.rag.embeddings import embed_query
from src.rag.store import RagStore, RetrievedChunk


class BM25:
    """Minimal BM25 for in-memory keyword search over a small corpus."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, list[str]] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def index(self, doc_id: str, text: str) -> None:
        tokens = self._tokenize(text)
        self._docs[doc_id] = tokens
        self._df.update(set(tokens))
        total = sum(len(d) for d in self._docs.values())
        self._avgdl = total / len(self._docs) if self._docs else 0.0

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        query_tokens = self._tokenize(query)
        scores: dict[str, float] = {}
        n = len(self._docs)
        for doc_id, doc_tokens in self._docs.items():
            tf_map = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0
            for qt in query_tokens:
                tf = tf_map.get(qt, 0)
                df = self._df.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1))
                score += idf * numerator / denominator
            if score > 0:
                scores[doc_id] = score
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    *ranked_lists: list[tuple[str, float]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists using RRF. Higher score = more relevant."""
    scores: defaultdict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Combines vector search (ChromaDB) with BM25 keyword search."""

    def __init__(self, store: RagStore, min_score: float = 0.0) -> None:
        self.store = store
        self.bm25 = BM25()
        self.min_score = min_score
        self._texts: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    def add_document(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        """Add a document to both the BM25 index and the metadata cache."""
        self.bm25.index(doc_id, text)
        self._texts[doc_id] = text
        self._metadata[doc_id] = metadata or {}

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        condition_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve using hybrid search (semantic + keyword + RRF).

        Args:
            query: the search query.
            top_k: number of results to return.
            condition_filter: optional disease class to filter by in the vector store.
        """
        query_emb = embed_query(query)
        where = {"condition": condition_filter} if condition_filter else None
        semantic_results = self.store.query(query_emb, n_results=top_k * 2, where=where)
        semantic_ranked = [(r.chunk_id, r.score) for r in semantic_results]

        keyword_ranked = self.bm25.search(query, top_k=top_k * 2)

        fused = reciprocal_rank_fusion(semantic_ranked, keyword_ranked)

        results = []
        for doc_id, score in fused[:top_k]:
            if score < self.min_score:
                continue
            text = self._texts.get(doc_id, "")
            meta = self._metadata.get(doc_id, {})
            if not text:
                for r in semantic_results:
                    if r.chunk_id == doc_id:
                        text = r.text
                        meta = r.metadata
                        break
            results.append(RetrievedChunk(
                chunk_id=doc_id,
                text=text,
                metadata=meta,
                score=score,
            ))
        return results
