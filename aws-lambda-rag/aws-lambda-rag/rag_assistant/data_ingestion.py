"""Acquire -> Clean -> Chunk -> Embed -> Index (Lessons 2-3).

Run:  python -m rag_assistant.data_ingestion [--reset]
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .cleaning import clean_text, html_to_text
from .embeddings import build_embedder, write_manifest
from .vector_store import VectorStore

log = logging.getLogger("ingest")


# ------------------------------------------------------------------ loading
def _parse_txt(path: Path) -> dict:
    """Forum-style text file: `KEY: value` header lines, blank line, body."""
    head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    meta = {k.strip().lower(): v.strip() for k, _, v in (l.partition(":") for l in head.splitlines()) if v}
    return {
        "id": path.stem, "title": meta.get("title", path.stem), "source": meta.get("source", "Forum"),
        "url": meta.get("url", ""), "category": meta.get("category", "community"), "content": body,
    }


def _parse_html(path: Path) -> dict:
    html = path.read_text(encoding="utf-8")
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S | re.I)
    meta = {m.group(1): m.group(2) for m in re.finditer(r'<meta name="kb-(\w+)" content="([^"]*)"', html)}
    return {
        "id": path.stem, "title": html_to_text(h1.group(1)).strip() if h1 else path.stem,
        "source": meta.get("source", "AWS Documentation (scraped HTML)"), "url": meta.get("url", ""),
        "category": meta.get("category", "documentation"), "content": html,
    }


def load_documents(raw_dir: Path = config.DATA_RAW) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix == ".json":
            docs += json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".html":
            docs.append(_parse_html(path))
        elif path.suffix == ".txt":
            docs.append(_parse_txt(path))
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document ids in data/raw")
    return docs


# ------------------------------------------------------------------ processing
def chunk_documents(docs: list[dict], size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for doc in docs:
        cleaned = clean_text(doc["content"])
        for i, piece in enumerate(splitter.split_text(cleaned)):
            chunks.append({
                "id": f"{doc['id']}::{i}", "text": piece,
                "metadata": {
                    "doc_id": doc["id"], "title": doc["title"], "source": doc["source"],
                    "url": doc.get("url", ""), "category": doc.get("category", ""), "chunk_index": i,
                },
            })
    return chunks


def embedding_text(chunk: dict) -> str:
    """Prefix the title so short chunks keep their topic when embedded."""
    return f"{chunk['metadata']['title']}\n{chunk['text']}"


def ingest(reset: bool = True, raw_dir: Path = config.DATA_RAW, chroma_path: Path = config.CHROMA_PATH,
           backend: str = config.EMBEDDING_BACKEND) -> dict:
    t0 = time.time()
    docs = load_documents(raw_dir)
    chunks = chunk_documents(docs)
    texts = [embedding_text(c) for c in chunks]
    embedder = build_embedder(texts, backend)
    embeddings = embedder.embed_documents(texts)

    store = VectorStore(chroma_path)
    if reset:
        store.reset()
    store.add([c["id"] for c in chunks], [c["text"] for c in chunks], embeddings, [c["metadata"] for c in chunks])

    stats = {
        "documents": len(docs), "chunks": len(chunks), "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP, "seconds": round(time.time() - t0, 2),
    }
    write_manifest(chroma_path, embedder, stats)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)  # keep chunks for inspection / debugging
    with open(config.DATA_PROCESSED / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return {**stats, "embedding_backend": embedder.backend, "embedding_model": embedder.model}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--append", action="store_true", help="keep the existing collection instead of rebuilding")
    args = ap.parse_args()
    print(json.dumps(ingest(reset=not args.append), indent=2))
