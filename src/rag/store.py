"""Vector store for RAG, backed by ChromaDB (local, embedded, zero cost).

ChromaDB stores embeddings + metadata + documents in a local SQLite + parquet
directory. No server process, no cloud dependency. The ``RagStore`` class wraps
it with the operations SkinSure needs: add chunks, query by embedding + optional
metadata filter, and clear/reset.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_DIR = Path(__file__).parent.parent.parent / "data" / "rag" / "chroma_db"


class Chunk:
    """One piece of retrievable knowledge."""
    __slots__ = ("id", "text", "metadata", "embedding")

    def __init__(
        self,
        id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        self.id = id
        self.text = text
        self.metadata = metadata or {}
        self.embedding = embedding


class RetrievedChunk:
    __slots__ = ("chunk_id", "text", "metadata", "score")

    def __init__(self, chunk_id: str, text: str, metadata: dict[str, Any], score: float) -> None:
        self.chunk_id = chunk_id
        self.text = text
        self.metadata = metadata
        self.score = score


class RagStore:
    """Thin wrapper around ChromaDB for SkinSure's RAG needs."""

    def __init__(self, persist_dir: Path | str | None = None, collection_name: str = "skinsure_rag"):
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is required for RAG. Install with: pip install chromadb"
            )
        self._persist_dir = Path(persist_dir or _DEFAULT_DIR)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def add(self, chunks: list[Chunk]) -> None:
        """Add chunks to the store. Chunks with existing IDs are updated."""
        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=[c.embedding for c in chunks] if chunks[0].embedding else None,
        )

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k chunks closest to the query embedding."""
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self.count) if self.count > 0 else 1,
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)

        retrieved = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                retrieved.append(RetrievedChunk(
                    chunk_id=chunk_id,
                    text=results["documents"][0][i],
                    metadata=results["metadatas"][0][i],
                    score=1.0 - results["distances"][0][i],  # cosine distance → similarity
                ))
        return retrieved

    def clear(self) -> None:
        """Remove all chunks."""
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
