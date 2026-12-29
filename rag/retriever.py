"""Hybrid BM25 + dense cosine retrieval (RRF) and grounded LLM Q&A with timestamp citations."""

import logging

from config import DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from rag.providers import embed_texts, generate_text
from rag.store import search_hybrid
from utils.video_utils import format_timestamp

logger = logging.getLogger(__name__)


def retrieve_data(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    document_names: list[str] | None = None,
) -> list[dict]:
    if not query.strip():
        return []

    vectors, embed_model = embed_texts([query])
    q_vec = vectors[0] if vectors else None

    results = search_hybrid(
        query=query,
        query_vector=q_vec,
        query_embed_model=embed_model,
        top_k=top_k,
        min_score=min_score,
        document_names=document_names,
    )
    if not results and min_score > 0:
        results = search_hybrid(
            query=query,
            query_vector=q_vec,
            query_embed_model=embed_model,
            top_k=min(top_k, 5),
            min_score=0.0,
            document_names=document_names,
        )
    return results


def answer_question(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> tuple[str, str]:
    """Synthesize a concise, strictly grounded answer with [MM:SS] citations."""
    if not chunks:
        return "No matching segments were found in the indexed videos.", "none"

    context_lines = []
    for i, c in enumerate(chunks, 1):
        ts = f"{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}"
        context_lines.append(f"[{i}] {c['document_name']} ({ts}):\n{c['text']}")
    context = "\n\n".join(context_lines)

    hist_text = ""
    if history:
        recent = history[-3:]
        hist_text = "Recent conversation:\n" + "\n".join(
            f"Q: {h['query']}\nA: {h.get('answer', '')[:300]}" for h in recent
        ) + "\n\n"

    system = (
        "You are a precise video research assistant. Answer ONLY using the provided video segments. "
        "Cite exact timestamps inline like [MM:SS] and reference the video name when multiple videos appear. "
        "If the context does not contain the answer, say so clearly without guessing."
    )
    user = f"{hist_text}Video segments:\n{context}\n\nQuestion: {query}\n\nWrite a clear, direct answer."
    ans, provider = generate_text(system, user, temperature=0.15)
    if ans:
        return ans, provider

    # Clean extractive fallback when no LLM API key is configured
    bullets = [
        f"- **{c['document_name']} [{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}]**: {c['text'][:260]}"
        for c in chunks[:4]
    ]
    return "Top matching segments (set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for synthesized answers):\n\n" + "\n".join(bullets), "extractive"
