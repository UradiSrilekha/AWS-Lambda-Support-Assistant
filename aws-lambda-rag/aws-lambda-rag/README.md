# AWS Lambda Support Assistant — Domain-Specific RAG Capstone

A Retrieval-Augmented Generation (RAG) assistant that answers technical-support questions about **AWS Lambda**,
grounded in a curated knowledge base and always showing its sources.

**Domain:** AWS Cloud Services · **Scope:** AWS Lambda deployment errors, configuration (timeout, memory,
environment variables, layers, `/tmp`), API Gateway / S3 / SQS triggers, concurrency and cold starts, VPC networking,
logging and troubleshooting.

## 1. Problem, goal and KPIs (Lesson 1)

| | |
|---|---|
| Problem | Support channels are flooded with repetitive Lambda questions; developers wait for answers; experts are tied up. |
| Goal | Understand a Lambda question, retrieve the relevant documentation, and return an accurate, cited, actionable answer — or say "I don't know". |
| KPIs | Response accuracy · Relevance of retrieved information · User satisfaction · Query resolution time (see §6) |

**Key query types covered** (also the basis of the evaluation set): timeouts, memory limits, environment variables,
deployment errors (`InvalidParameterValueException`, `Runtime.ImportModuleError`), API Gateway triggers, S3 triggers
(+ recursion loops), `NoSuchBucket`/`AccessDenied`, concurrency/throttling, cold starts, VPC, logging, retries/DLQ/SQS,
`/tmp` storage, cost, versions/aliases.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Offline ingestion
    A[data/raw: docs, HTML, forum Q&A] --> B[cleaning.py<br/>HTML→text, PII scrub]
    B --> C[RecursiveCharacterTextSplitter<br/>800 chars / 120 overlap]
    C --> D[Embedder]
    D --> E[(ChromaDB<br/>cosine HNSW)]
  end
  subgraph Online
    Q[User question] --> R[Follow-up rewrite]
    R --> S[Embed query → top-k]
    E --> S
    S --> G{best score ≥ threshold?}
    G -- no --> N[Polite 'out of scope' reply]
    G -- yes --> P[Prompt with context] --> L[Generator]
    L --> O[Answer + sources + retrieved chunks]
  end
```

| Component | Choice | Why |
|---|---|---|
| Chunking | `RecursiveCharacterTextSplitter`, 800 / 120 | Lesson guidance (500–1000 chars, 10–20 % overlap); splits on paragraph → line → sentence |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (**recommended**); TF-IDF fallback | Fast and strong for general semantic search; the fallback keeps the project runnable offline |
| Vector DB | ChromaDB (persistent, cosine) | Local, no API keys, easy to inspect |
| Generator | Local Hugging Face chat model (`RAG_LLM_BACKEND=hf`, default `Qwen/Qwen2.5-1.5B-Instruct`); extractive fallback | Open-source and private; the fallback quotes retrieved text so it cannot hallucinate |
| Guard-rail | Minimum similarity of the best chunk | Stops off-topic questions being answered from irrelevant chunks |
| UI | Streamlit chat with sources, retrieved chunks, timings, thumbs up/down | Lesson 4 |

## 3. Project layout

```
app.py                      Streamlit UI
rag_assistant/
  config.py                 all settings (env-var overridable)
  cleaning.py               HTML→text, boilerplate and PII scrubbing
  data_ingestion.py         load → clean → chunk → embed → index   (python -m rag_assistant.data_ingestion)
  embeddings.py             sentence-transformers + offline TF-IDF backends, index manifest
  vector_store.py           ChromaDB wrapper
  llm.py                    Hugging Face + extractive generators, RAG prompt
  rag_pipeline.py           retrieve → guard → generate → cite
  evaluate.py               KPI evaluation   (python -m rag_assistant.evaluate)
evaluation/eval_set.json    24 in-domain + 6 out-of-domain test questions
data/raw/                   22 source documents (see §4)
tests/                      25 pytest tests (cleaning, ingestion, pipeline, edge cases, UI)
reports/evaluation.md       latest evaluation report
```

## 4. Knowledge base

22 documents → 49 chunks: 18 curated AWS Lambda Developer-Guide-style articles, 1 raw scraped-style HTML page
(`lambda-layers.html`, with nav/scripts/footer noise) and 3 Stack-Overflow-style Q&A posts.
Every document carries `title`, `source`, `url`, `category` metadata that is shown as citations.

> **Important:** the articles are my own *paraphrased summaries* of the public AWS documentation, written so the
> project is self-contained (the build sandbox could not scrape the web). Facts such as limits change — before
> relying on this for real support, replace/extend `data/raw/` with content you scrape from
> <https://docs.aws.amazon.com/lambda/latest/dg/> (respect `robots.txt` and the terms of service) and re-run ingestion.
> Add files in the same formats: `.txt` (header lines `TITLE:/SOURCE:/URL:/CATEGORY:`, blank line, body), `.html`, or `.json`.

**Cleaning** deliberately differs from the generic lesson script: code blocks, URLs, indentation and punctuation are
*kept* (stripping them would destroy IAM policies and CLI commands); HTML is converted keeping headings, lists and fenced
code; e-mails, AWS access keys and 12-digit account IDs are replaced with placeholders.

## 5. Setup and usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag_assistant.data_ingestion   # build the ChromaDB index (also available as a button in the UI)
streamlit run app.py                     # open http://localhost:8501
python -m pytest -q                      # tests
python -m rag_assistant.evaluate         # KPI report -> reports/evaluation.md
```

| Env var | Default | Meaning |
|---|---|---|
| `RAG_EMBEDDING_BACKEND` | `auto` | `auto` (sentence-transformers, else TF-IDF) · `sentence-transformers` · `tfidf` |
| `RAG_LLM_BACKEND` | `extractive` | `hf` to generate with a local Hugging Face model (needs `torch`, `transformers`) |
| `RAG_LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | any chat model on the Hub; `mistralai/Mistral-7B-Instruct-v0.2` for better quality with a GPU |
| `RAG_TOP_K`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | 4, 800, 120 | retrieval / chunking |
| `RAG_MIN_SCORE_ST`, `RAG_MIN_SCORE_TFIDF` | 0.30, 0.12 | relevance thresholds per backend — **tune on your own data** |

**Recommended run for the demo:** `pip install sentence-transformers`, then re-run ingestion, then
`RAG_LLM_BACKEND=hf streamlit run app.py`. The index remembers which embedder built it, so queries always use the same one
(re-run ingestion after changing the backend).

Example questions: *"Why does my function fail with Task timed out after 3.00 seconds?"*, *"How do I configure an S3 trigger?"*,
*"How do I reduce cold starts?"* then *"What about provisioned concurrency?"* (follow-ups reuse the previous question), and an out-of-domain one such as *"What's the weather today?"*.

## 6. Evaluation (Lesson 5)

Latest run (`reports/evaluation.md`; offline **TF-IDF + extractive** configuration, 24 in-domain / 6 out-of-domain questions):

| KPI | Metric | Result |
|---|---|---|
| Relevance of retrieved info | Recall@4 / MRR / Precision@4 (doc level) | **0.98** / **0.96** / 0.49 |
| Response accuracy (proxy) | Answers containing the expected key fact | **0.79** |
| Safety | Out-of-domain questions refused | **6 / 6** |
| Resolution time | Mean / p95 latency | **~4 ms / ~5 ms** (retrieval + extractive answer on CPU) |
| User satisfaction | thumbs up/down in the UI → `reports/feedback.jsonl` | needs real users |

How to read this honestly:
* Fact coverage is an automatic **proxy** (does the answer contain e.g. "900"?). It is not human grading; do a manual
  review of a sample for your report.
* Precision@4 is low by construction (4 chunks retrieved, 1–2 relevant documents per question).
* The failures are lexical-matching misses of the fallback (e.g. "How big is `/tmp`?" does not share words with "default size is 512 MB").
  A semantic embedder and an LLM generator are designed to fix exactly this — **re-run the evaluation with them and report both
  rows** (baseline vs. final) in your write-up.
* Latency says nothing yet about an LLM; the "resolution time" KPI also needs a baseline (how long people take to search the docs).
* The evaluation set was written before tuning, but the knowledge base is small, so results will be optimistic compared with a real corpus.

## 7. Testing

`pytest` runs 25 tests: cleaning (HTML, PII, code preservation), ingestion (sizes, metadata, no PII leaks), retrieval,
cited answers, code-block answers, out-of-domain refusal, empty / whitespace / 10,000-character / special-character inputs,
follow-up handling, latency, and a headless Streamlit `AppTest`. These map to the TC_00x cases in the lesson
(basic, out-of-domain, empty, long, follow-up, performance).

## 8. Ethics and responsible use

* **Transparency** — the UI states it is an AI; every answer lists its source documents and the retrieved chunks; the caption warns that answers may be outdated.
* **Privacy** — PII/secret patterns are scrubbed at ingestion; feedback logs store only the question/answer text, no user identifiers; no query is sent to an external API in the default configuration.
* **Bias / coverage** — the corpus leans towards general guidance; scale-dependent advice (small team vs. enterprise) is not distinguished. Extend the knowledge base and test queries from both perspectives.
* **Safety** — answers are grounded or refused; the assistant is not a substitute for reviewing IAM/security changes.

## 9. Known limitations and future work

* Knowledge base is small and paraphrased; replace with scraped, versioned official docs and refresh periodically.
* Not yet verified here: the `sentence-transformers` and Hugging Face generation paths (the sandbox could not download models). They are implemented and isolated behind the same interfaces; run the evaluation after enabling them.
* Ideas: cross-encoder re-ranking, `MultiQueryRetriever`-style query expansion, hybrid BM25 + vector search, RAGAS faithfulness scoring, streaming answers, metadata filters (e.g. by category).

## 10. Deviations from the lesson code (and why)

* LangChain is used for text splitting only. Retrieval and the chain are ~100 lines of plain Python, which avoids the version churn in the lesson snippets (`HuggingFaceHub`, `Chroma.persist()`, `{"question": null}` placeholders that should be `RunnablePassthrough()`), and makes each step easy to unit-test and explain. The structure (retriever → prompt → LLM → parser) is the same as the LCEL chain.
* The cleaning function preserves code and punctuation (see §4).
* A relevance threshold and an extractive fallback were added so the system refuses out-of-scope questions and works offline.
