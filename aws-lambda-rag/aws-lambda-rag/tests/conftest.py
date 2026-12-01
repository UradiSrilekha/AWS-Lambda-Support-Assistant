import pytest

from rag_assistant.data_ingestion import ingest
from rag_assistant.rag_pipeline import RAGPipeline


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """Isolated index built with the deterministic offline TF-IDF backend; never touches ./chroma_db."""
    path = tmp_path_factory.mktemp("chroma")
    ingest(chroma_path=path, backend="tfidf")
    return RAGPipeline(chroma_path=path)
