"""Ingest the YAML RAG corpus into ChromaDB.

Usage:
    ./venv/Scripts/python.exe scripts/ingest_rag_corpus.py [--persist-dir DIR]

Reads all .yaml files from data/rag/corpus/, embeds them with sentence-transformers,
and upserts into the local ChromaDB collection. Idempotent: re-running updates
existing entries by their ID.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml

from src.rag.embeddings import embed_texts
from src.rag.store import Chunk, RagStore


def load_corpus(corpus_dir: Path) -> list[dict]:
    entries = []
    for f in sorted(corpus_dir.glob("*.yaml")):
        with open(f, encoding="utf-8") as fh:
            docs = yaml.safe_load(fh)
        if isinstance(docs, list):
            entries.extend(docs)
    return entries


def main():
    parser = argparse.ArgumentParser(description="Ingest RAG corpus into ChromaDB")
    parser.add_argument("--persist-dir", type=Path, default=None)
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "rag" / "corpus")
    args = parser.parse_args()

    entries = load_corpus(args.corpus_dir)
    if not entries:
        print("No corpus entries found.")
        return

    print(f"Loaded {len(entries)} corpus entries")

    texts = [e["text"] for e in entries]
    print("Embedding texts...")
    embeddings = embed_texts(texts)

    chunks = []
    for entry, emb in zip(entries, embeddings):
        metadata = {
            "category": entry.get("category", ""),
            "source": entry.get("source", ""),
        }
        if entry.get("condition"):
            metadata["condition"] = entry["condition"]
        chunks.append(Chunk(
            id=entry["id"],
            text=entry["text"],
            metadata=metadata,
            embedding=emb,
        ))

    store = RagStore(persist_dir=args.persist_dir)
    store.add(chunks)
    print(f"Ingested {len(chunks)} chunks into ChromaDB (total: {store.count})")


if __name__ == "__main__":
    main()
