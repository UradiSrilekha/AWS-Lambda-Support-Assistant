from rag_assistant import config
from rag_assistant.data_ingestion import chunk_documents, load_documents


def test_all_sources_load_with_unique_ids():
    docs = load_documents()
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids)) >= 20
    assert any(d["id"] == "lambda-layers" and d["title"] == "Managing Lambda dependencies with layers" for d in docs)


def test_chunks_respect_size_and_carry_metadata():
    chunks = chunk_documents(load_documents())
    assert chunks
    assert all(len(c["text"]) <= config.CHUNK_SIZE for c in chunks)
    assert all({"doc_id", "title", "url", "source"} <= c["metadata"].keys() for c in chunks)


def test_no_pii_or_html_in_chunks():
    text = " ".join(c["text"] for c in chunk_documents(load_documents()))
    assert "@example.com" not in text and "123456789012" not in text and "<script" not in text
