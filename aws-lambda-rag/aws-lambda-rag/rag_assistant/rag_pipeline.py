"""Core RAG pipeline: query -> retrieve -> guard -> prompt -> generate -> cited answer."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .embeddings import load_embedder
from .llm import build_user_prompt, get_llm
from .vector_store import Hit, VectorStore


@dataclass
class RAGResponse:
    answer: str
    in_domain: bool
    sources: list[dict] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    retrieval_query: str = ""
    truncated: bool = False
    timings_ms: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, chroma_path: Path = config.CHROMA_PATH, llm=None, top_k: int = config.TOP_K,
                 min_score: float | None = None):
        self.embedder, self.index_info = load_embedder(Path(chroma_path))
        self.store = VectorStore(Path(chroma_path))
        if self.store.count() == 0:
            raise RuntimeError("The vector store is empty. Run `python -m rag_assistant.data_ingestion`.")
        self.llm = llm or get_llm()
        self.top_k = top_k
        self.min_score = min_score if min_score is not None else config.MIN_SCORE[self.embedder.backend]

    # -- retrieval ---------------------------------------------------------------
    @staticmethod
    def contextualise(question: str, history: list[dict] | None) -> str:
        """Short follow-ups ("What about GPU support?") borrow the previous user question for retrieval."""
        if history and len(question.split()) <= 7:
            prev = [m["content"] for m in history if m.get("role") == "user"]
            if prev:
                return f"{prev[-1]} {question}"
        return question

    def retrieve(self, query: str, k: int | None = None) -> list[Hit]:
        return self.store.query(self.embedder.embed_query(query), k or self.top_k)

    # -- main entry point --------------------------------------------------------
    def ask(self, question: str, history: list[dict] | None = None) -> RAGResponse:
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return RAGResponse("Please enter a question about AWS Lambda.", in_domain=False)
        truncated = len(question) > config.MAX_QUERY_CHARS
        question = question[: config.MAX_QUERY_CHARS]

        query = self.contextualise(question, history)
        hits = self.retrieve(query)
        t1 = time.perf_counter()
        timings = {"retrieve": round((t1 - t0) * 1000, 1)}

        if not hits or hits[0].score < self.min_score:
            timings["total"] = timings["retrieve"]
            return RAGResponse(config.NO_ANSWER, in_domain=False, hits=hits, retrieval_query=query,
                               truncated=truncated, timings_ms=timings)

        answer = self.llm.generate(question, hits, build_user_prompt(question, hits))
        t2 = time.perf_counter()
        timings |= {"generate": round((t2 - t1) * 1000, 1), "total": round((t2 - t0) * 1000, 1)}

        seen, sources = set(), []
        for h in hits:  # one source entry per document, best-scoring chunk first
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                sources.append({"doc_id": h.doc_id, "title": h.metadata.get("title", ""),
                                "url": h.metadata.get("url", ""), "source": h.metadata.get("source", ""),
                                "score": round(h.score, 3)})
        return RAGResponse(answer, True, sources, [h.text for h in hits], hits, query, truncated, timings)
