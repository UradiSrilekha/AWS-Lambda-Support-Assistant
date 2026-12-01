"""Streamlit chat UI for the AWS Lambda support assistant.  Run: streamlit run app.py"""
import json
import time

import streamlit as st

from rag_assistant import config
from rag_assistant.data_ingestion import ingest
from rag_assistant.rag_pipeline import RAGPipeline

st.set_page_config(page_title="AWS Lambda Support Assistant", page_icon="⚡", layout="centered")

EXAMPLES = [
    "Why does my function fail with 'Task timed out after 3.00 seconds'?",
    "How do I configure an S3 trigger for Lambda?",
    "What does Runtime.ImportModuleError mean?",
    "How can I reduce cold starts?",
]


@st.cache_resource(show_spinner="Loading knowledge base and models…")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def log_feedback(index: int) -> None:
    value = st.session_state.get(f"fb_{index}")
    if value is None:
        return
    msg = st.session_state.messages[index]
    config.FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.FEEDBACK_LOG, "a", encoding="utf-8") as f:  # question text only, no user identifiers
        f.write(json.dumps({"ts": time.time(), "thumbs_up": bool(value), "question": msg.get("question", ""),
                            "answer": msg["content"]}) + "\n")


def render_details(msg: dict) -> None:
    if msg.get("sources"):
        with st.expander("Sources"):
            for s in msg["sources"]:
                link = f"[{s['title']}]({s['url']})" if s["url"] else s["title"]
                st.markdown(f"- {link} — _{s['source']}_ (similarity {s['score']})")
    if msg.get("contexts"):
        with st.expander("Retrieved context (what the answer is based on)"):
            for i, c in enumerate(msg["contexts"], 1):
                st.markdown(f"**Chunk {i}**")
                st.text(c)
    if msg.get("timings"):
        t = msg["timings"]
        st.caption(f"Retrieval {t.get('retrieve')} ms · generation {t.get('generate', 0)} ms · total {t.get('total')} ms")


# ------------------------------------------------------------------ page
st.title("⚡ AWS Lambda Support Assistant")
st.caption("AI assistant (not a human). Answers come from a curated AWS Lambda knowledge base and can be "
           "incomplete or outdated — verify against the official AWS documentation before changing production systems.")

try:
    pipeline = load_pipeline()
except (FileNotFoundError, RuntimeError):
    st.warning("The knowledge-base index has not been built yet.")
    if st.button("Build index now", type="primary"):
        with st.spinner("Cleaning, chunking, embedding and indexing documents…"):
            st.json(ingest())
        st.cache_resource.clear()
        st.rerun()
    st.stop()

with st.sidebar:
    st.header("About")
    st.write(f"**Scope:** {config.SCOPE}")
    st.header("Configuration")
    st.markdown(f"- Embeddings: `{pipeline.index_info['backend']}`\n- Generator: `{pipeline.llm.name}`\n"
                f"- Vector DB: ChromaDB ({pipeline.store.count()} chunks)\n- Top-k: {pipeline.top_k}\n"
                f"- Relevance threshold: {pipeline.min_score}")
    st.header("Try asking")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

st.session_state.setdefault("messages", [])
for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_details(m)
            if m.get("in_domain"):
                st.feedback("thumbs", key=f"fb_{i}", on_change=log_feedback, args=(i,))

question = st.chat_input("Ask a question about AWS Lambda…") or st.session_state.pop("pending", None)
if question is not None:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base…"):
            try:
                r = pipeline.ask(question, history)
                msg = {"role": "assistant", "content": r.answer, "sources": r.sources, "contexts": r.contexts,
                       "timings": r.timings_ms, "in_domain": r.in_domain, "question": question}
                if r.truncated:
                    msg["content"] += "\n\n_Your question was very long, so only the first 2,000 characters were used._"
            except Exception as exc:  # never show a stack trace to the user
                msg = {"role": "assistant", "content": f"Sorry, something went wrong while answering: {exc}"}
        st.session_state.messages.append(msg)
    st.rerun()
