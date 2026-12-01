"""Evaluation harness (Lesson 5 / KPIs from Lesson 1).

    python -m rag_assistant.evaluate [--llm extractive|hf] [--out reports]

Metrics
  Retrieval  : Recall@k, Precision@k (document level), MRR  -> KPI "Relevance of retrieved information"
  Answer     : fact coverage = share of in-domain answers containing the expected key fact(s)
               (an automatic *proxy* for correctness; human review is still needed) -> KPI "Response accuracy"
  Guardrail  : out-of-domain refusal rate
  Latency    : mean / p95 end-to-end time                                           -> KPI "Resolution time"
User satisfaction cannot be measured offline; the app logs thumbs up/down to reports/feedback.jsonl.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from . import config
from .rag_pipeline import RAGPipeline

EVAL_SET = config.ROOT / "evaluation" / "eval_set.json"


def _unique_docs(hits):
    seen = []
    for h in hits:
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen


def run(pipeline: RAGPipeline, items: list[dict]) -> dict:
    rows, latencies = [], []
    for it in items:
        r = pipeline.ask(it["question"])
        row = {"id": it["id"], "type": it["type"], "question": it["question"], "in_domain_pred": r.in_domain,
               "latency_ms": r.timings_ms.get("total", 0.0), "retrieved": _unique_docs(r.hits)}
        latencies.append(row["latency_ms"])
        if it["type"] == "in_domain":
            rel = set(it["relevant_docs"])
            got = row["retrieved"]
            row["recall"] = len(rel & set(got)) / len(rel)
            row["precision"] = len(rel & set(got)) / max(len(got), 1)
            row["rr"] = next((1 / (i + 1) for i, d in enumerate(got) if d in rel), 0.0)
            row["answered"] = r.in_domain
            row["fact_hit"] = r.in_domain and all(f.lower() in r.answer.lower() for f in it["must_contain"])
            row["answer"] = r.answer
        else:
            row["refused"] = not r.in_domain
        rows.append(row)

    ind = [x for x in rows if x["type"] == "in_domain"]
    ood = [x for x in rows if x["type"] == "out_of_domain"]
    mean = lambda k, xs=ind: round(statistics.mean(x[k] for x in xs), 3) if xs else None
    lat = sorted(latencies)
    summary = {
        "embedding": pipeline.index_info.get("backend"), "llm": getattr(pipeline.llm, "name", "?"),
        "top_k": pipeline.top_k, "min_score": pipeline.min_score,
        "n_in_domain": len(ind), "n_out_of_domain": len(ood),
        "recall_at_k": mean("recall"), "precision_at_k": mean("precision"), "mrr": mean("rr"),
        "answer_rate_in_domain": mean("answered"), "fact_coverage": mean("fact_hit"),
        "ood_refusal_rate": mean("refused", ood),
        "latency_ms_mean": round(statistics.mean(latencies), 1), "latency_ms_p95": lat[int(0.95 * (len(lat) - 1))],
    }
    return {"summary": summary, "rows": rows}


def to_markdown(result: dict) -> str:
    s = result["summary"]
    md = ["# Evaluation report", "",
          f"Embedding backend: `{s['embedding']}` · generator: `{s['llm']}` · top-k = {s['top_k']} · min score = {s['min_score']}",
          f"Questions: {s['n_in_domain']} in-domain, {s['n_out_of_domain']} out-of-domain", "",
          "| KPI | Metric | Value |", "|---|---|---|",
          f"| Relevance of retrieved info | Recall@{s['top_k']} | {s['recall_at_k']} |",
          f"| Relevance of retrieved info | Precision@{s['top_k']} (doc level) | {s['precision_at_k']} |",
          f"| Relevance of retrieved info | MRR | {s['mrr']} |",
          f"| Response accuracy (proxy) | Answered in-domain questions | {s['answer_rate_in_domain']} |",
          f"| Response accuracy (proxy) | Key-fact coverage | {s['fact_coverage']} |",
          f"| Safety | Out-of-domain refusal rate | {s['ood_refusal_rate']} |",
          f"| Resolution time | Mean / p95 latency (ms) | {s['latency_ms_mean']} / {s['latency_ms_p95']} |", "",
          "## Per-question results", "", "| ID | Type | Recall | RR | Fact hit / Refused | Top documents |", "|---|---|---|---|---|---|"]
    for r in result["rows"]:
        flag = r.get("fact_hit", r.get("refused"))
        md.append(f"| {r['id']} | {r['type']} | {r.get('recall', '-')} | {round(r['rr'], 2) if 'rr' in r else '-'} | {flag} | {', '.join(r['retrieved'][:3])} |")
    md += ["", "_Fact coverage checks that the answer contains the expected key fact (e.g. “900”); it is an automatic proxy, "
           "not a substitute for human review. User satisfaction is collected through the app's thumbs up/down log._"]
    return "\n".join(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=config.LLM_BACKEND)
    ap.add_argument("--out", default=str(config.ROOT / "reports"))
    args = ap.parse_args()
    from .llm import get_llm

    result = run(RAGPipeline(llm=get_llm(args.llm)), json.loads(EVAL_SET.read_text()))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    (out / "evaluation.md").write_text(to_markdown(result))
    print(json.dumps(result["summary"], indent=2))
