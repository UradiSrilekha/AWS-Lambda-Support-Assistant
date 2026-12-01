"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CHROMA_PATH = Path(os.getenv("RAG_CHROMA_PATH", ROOT / "chroma_db"))
FEEDBACK_LOG = ROOT / "reports" / "feedback.jsonl"
COLLECTION_NAME = "lambda_support_kb"

# --- Domain / scope (Lesson 1) -------------------------------------------------
DOMAIN = "AWS Cloud Services"
SCOPE = (
    "AWS Lambda: deployment errors, configuration (timeout, memory, environment "
    "variables, layers), API Gateway / S3 / SQS triggers, concurrency and cold "
    "starts, networking (VPC), logging and troubleshooting."
)

# --- Chunking (Lesson 2) ---------------------------------------------------------
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", 120))

# --- Embeddings (Lesson 3) -------------------------------------------------------
# auto -> sentence-transformers if the model can be loaded, otherwise TF-IDF fallback
EMBEDDING_BACKEND = os.getenv("RAG_EMBEDDING_BACKEND", "auto")  # auto|sentence-transformers|tfidf
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Retrieval -------------------------------------------------------------------
TOP_K = int(os.getenv("RAG_TOP_K", 4))
# Minimum cosine similarity of the best chunk for a question to count as "in domain".
# Scores are not comparable across embedding backends, hence one threshold each.
MIN_SCORE = {
    "sentence-transformers": float(os.getenv("RAG_MIN_SCORE_ST", 0.30)),
    "tfidf": float(os.getenv("RAG_MIN_SCORE_TFIDF", 0.12)),
}
MAX_QUERY_CHARS = 2000

# --- Generation (Lesson 4) -------------------------------------------------------
LLM_BACKEND = os.getenv("RAG_LLM_BACKEND", "extractive")  # extractive|hf
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_MAX_NEW_TOKENS = int(os.getenv("RAG_LLM_MAX_NEW_TOKENS", 300))
LLM_TEMPERATURE = float(os.getenv("RAG_LLM_TEMPERATURE", 0.1))

NO_ANSWER = (
    "I don't have enough information in my AWS Lambda knowledge base to answer that. "
    "I can help with Lambda deployment errors, configuration, triggers (API Gateway, "
    "S3, SQS), concurrency, networking and logging. Could you rephrase or ask about one of those?"
)
