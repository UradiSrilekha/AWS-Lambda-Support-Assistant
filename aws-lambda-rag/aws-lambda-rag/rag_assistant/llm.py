"""Answer generation backends (Lesson 4).

``HFLLM``         -- local Hugging Face chat model (needs `torch` + `transformers` + a model download).
``ExtractiveLLM`` -- offline fallback with no model: it *selects and quotes* the most relevant
                     sentences / code blocks from the retrieved chunks. It cannot hallucinate,
                     but it also cannot rephrase or reason across chunks.
"""
from __future__ import annotations

import math
import re

from . import config
from .embeddings import analyze
from .vector_store import Hit

SYSTEM_PROMPT = (
    "You are an AWS Lambda technical support assistant. Answer ONLY from the provided context. "
    "If the context does not contain the answer, reply exactly: \"I do not have enough information.\" "
    "Be concise, give step-by-step instructions where useful, keep code and policies verbatim, "
    "and mention important security or cost caveats found in the context."
)


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{i}] ({h.metadata.get('title', '')})\n{h.text}" for i, h in enumerate(hits, 1))
    return f"Context:\n{context}\n\nQuestion: {question}\n\nHelpful answer:"


_CODE_HINT = re.compile(r"\b(example|policy|json|code|snippet|format|command|sample|syntax|response)\b", re.I)
_CODE_BLOCK = re.compile(r"```.*?```", re.S)


def _units(text: str) -> list[tuple[str, bool]]:
    """Split a chunk into (unit, is_code) pieces: code fences stay whole, prose splits by sentence/line."""
    out, pos = [], 0
    for m in _CODE_BLOCK.finditer(text):
        out += [(s, False) for s in _sentences(text[pos : m.start()])]
        out.append((m.group(0), True))
        pos = m.end()
    out += [(s, False) for s in _sentences(text[pos:])]
    return out


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(])|\n+", text)
    return [p.strip().removeprefix("- ").strip() for p in parts if len(p.strip()) > 25]


class ExtractiveLLM:
    name = "extractive"

    def __init__(self, max_units: int = 6):
        self.max_units = max_units

    def generate(self, question: str, hits: list[Hit], prompt: str | None = None) -> str:
        q_tokens = set(analyze(question))
        wants_code = bool(_CODE_HINT.search(question))
        scored = []  # (score, hit_rank, position, unit, is_code)
        # answer from the dominant chunks only: weaker hits add unrelated sentences
        strong = [h for h in hits[:3] if h.score >= 0.85 * hits[0].score]
        for rank, hit in enumerate(strong):
            for pos, (unit, is_code) in enumerate(_units(hit.text)):
                tokens = analyze(unit) if not is_code else []
                overlap = len(q_tokens & set(tokens))
                if is_code:
                    overlap = 1 if (wants_code and rank == 0) else 0
                    score = 0.5 + hit.score if overlap else 0
                else:
                    score = overlap / math.sqrt(len(tokens) + 1) + 0.3 * hit.score if overlap else 0
                if score > 0 and rank == 0 and pos < 2 and not is_code:
                    score += 0.25  # documents lead with a summary; favour it
                if score > 0:
                    scored.append((score, rank, pos, unit, is_code))
        if not scored:  # nothing overlaps lexically: fall back to the best chunk's opening
            return "Based on the AWS Lambda knowledge base:\n\n" + hits[0].text[:500].strip()

        picked = sorted(scored, key=lambda s: -s[0])[: self.max_units]
        picked.sort(key=lambda s: (s[1], s[2]))  # restore reading order
        seen, lines = set(), []
        for _, _, _, unit, is_code in picked:
            if unit in seen:
                continue
            seen.add(unit)
            lines.append(unit if is_code else f"- {unit}")
        return "Based on the AWS Lambda knowledge base:\n\n" + "\n".join(lines)


class HFLLM:
    name = "hf"

    def __init__(self, model: str = config.LLM_MODEL):
        import torch
        from transformers import pipeline

        self.model = model
        self._pipe = pipeline(
            "text-generation", model=model,
            device_map="auto" if torch.cuda.is_available() else None,
            torch_dtype="auto",
        )

    def generate(self, question: str, hits: list[Hit], prompt: str | None = None) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt or build_user_prompt(question, hits)},
        ]
        out = self._pipe(
            messages, max_new_tokens=config.LLM_MAX_NEW_TOKENS, do_sample=config.LLM_TEMPERATURE > 0,
            temperature=config.LLM_TEMPERATURE or None, return_full_text=False,
        )[0]["generated_text"]
        if isinstance(out, list):  # some versions return the message list
            out = out[-1]["content"]
        return out.strip()


def get_llm(backend: str = config.LLM_BACKEND):
    if backend == "hf":
        return HFLLM()
    return ExtractiveLLM()
