"""Embedding backends.

* ``SentenceTransformerEmbedder`` -- the intended backend (Lesson 3): semantic dense vectors.
* ``TfidfEmbedder`` -- an offline fallback so the project still runs when the model cannot be
  downloaded (no internet / blocked Hugging Face). It is *lexical*, not semantic, and is
  weaker on paraphrased questions. The index manifest records which backend built the index,
  and queries always use the same one.
"""
from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from . import config

log = logging.getLogger(__name__)
MANIFEST = "index_manifest.json"

# words that appear in nearly every chunk of a Lambda corpus carry no signal
_DOMAIN_STOP = {"aws", "lambda", "function", "functions", "use", "using", "used", "need", "want", "get", "make"}
_STOP = set(ENGLISH_STOP_WORDS) | _DOMAIN_STOP
_TOKEN = re.compile(r"[a-z0-9_]+")


def _stem(w: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return w


def analyze(text: str) -> list[str]:
    """Tokenise, drop stop words, stem; add bigrams. Shared with the extractive LLM."""
    words = [_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP and len(w) > 1]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class Embedder(Protocol):
    backend: str
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    def save(self, directory: Path) -> None: ...


class SentenceTransformerEmbedder:
    backend = "sentence-transformers"

    def __init__(self, model: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = model
        self._st = SentenceTransformer(model)

    def embed_documents(self, texts):
        return self._st.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self._st.encode([text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()

    def save(self, directory: Path) -> None:  # model is re-downloaded/cached by name
        pass


class TfidfEmbedder:
    backend = "tfidf"
    model = "tfidf-unigram-bigram"

    def __init__(self, vectorizer: TfidfVectorizer | None = None):
        self.vectorizer = vectorizer or TfidfVectorizer(
            analyzer=analyze, sublinear_tf=True, norm="l2", min_df=1
        )

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vectorizer.fit(texts)
        return self

    def _encode(self, texts):
        return self.vectorizer.transform(texts).toarray().astype(np.float32).tolist()

    embed_documents = _encode

    def embed_query(self, text):
        return self._encode([text])[0]

    def save(self, directory: Path) -> None:
        (directory / "tfidf.pkl").write_bytes(pickle.dumps(self.vectorizer))


def build_embedder(texts: list[str], backend: str = config.EMBEDDING_BACKEND) -> Embedder:
    """Create the embedder used at *indexing* time (fits TF-IDF on the corpus if needed)."""
    if backend in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder()
        except Exception as exc:  # no internet, package missing, ...
            if backend == "sentence-transformers":
                raise
            log.warning("sentence-transformers unavailable (%s); falling back to TF-IDF.", type(exc).__name__)
    return TfidfEmbedder().fit(texts)


def write_manifest(directory: Path, embedder: Embedder, extra: dict | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    embedder.save(directory)
    info = {"backend": embedder.backend, "model": embedder.model, **(extra or {})}
    (directory / MANIFEST).write_text(json.dumps(info, indent=2))


def load_embedder(directory: Path) -> tuple[Embedder, dict]:
    """Load the embedder that built the index stored in ``directory``."""
    manifest_path = directory / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No index found at {directory}. Run `python -m rag_assistant.data_ingestion` first."
        )
    info = json.loads(manifest_path.read_text())
    if info["backend"] == "sentence-transformers":
        return SentenceTransformerEmbedder(info["model"]), info
    return TfidfEmbedder(pickle.loads((directory / "tfidf.pkl").read_bytes())), info
