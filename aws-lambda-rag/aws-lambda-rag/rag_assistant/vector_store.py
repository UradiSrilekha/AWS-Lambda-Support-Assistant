"""Thin ChromaDB wrapper. We pass in our own embeddings so Chroma never tries to download its default model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import chromadb

from . import config


@dataclass
class Hit:
    text: str
    metadata: dict
    score: float  # cosine similarity in [-1, 1]; higher is better
    id: str = ""

    @property
    def doc_id(self) -> str:
        return self.metadata.get("doc_id", "")


class VectorStore:
    def __init__(self, path: Path = config.CHROMA_PATH, name: str = config.COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=str(path))
        self.name = name
        self.collection = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def add(self, ids, texts, embeddings, metadatas) -> None:
        self.collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def count(self) -> int:
        return self.collection.count()

    def query(self, embedding, k: int = config.TOP_K, where: dict | None = None) -> list[Hit]:
        if self.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding], n_results=min(k, self.count()), where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(text=d, metadata=m, score=1.0 - dist, id=i)
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
