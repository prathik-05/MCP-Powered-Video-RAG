"""Hybrid BM25 + dense cosine retrieval (RRF), cached query embeddings, safe HTML highlighting, and grounded Q&A."""

import html
import logging
import re
from functools import lru_cache

from config import DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from rag.providers import embed_texts, generate_text
from rag.store import search_hybrid, tokenize
from utils.video_utils import format_timestamp

logger = logging.getLogger(__name__)


@lru_cache(maxsize=64)
def _cached_query_embedding(query: str) -> tuple[tuple[float, ...] | None, str]:
    vectors, model = embed_texts([query])
    if vectors and len(vectors) == 1:
        return tuple(vectors[0]), model
    return None, model


def highlight_terms_html(text: str, query: str) -> str:
    """Escape untrusted text first, then highlight matched query terms safely."""
    safe = html.escape(text)
    terms = sorted(set(tokenize(query)), key=len, reverse=True)[:8]
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    return pattern.sub(r'<mark class="qhl">\1</mark>', safe)


def retrieve_data(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    document_names: list[str] | None = None,
    mode: str = "hybrid",
) -> list[dict]:
    q = query.strip()
    if not q:
        return []

    top_k = max(1, min(int(top_k), 50))
    min_score = max(0.0, min(float(min_score), 1.0))

    q_vec = None
    embed_model = "none"
    if mode != "lexical":
        vec_tuple, embed_model = _cached_query_embedding(q)
        q_vec = list(vec_tuple) if vec_tuple is not None else None

    results = search_hybrid(
        query=q,
        query_vector=q_vec,
        query_embed_model=embed_model,
        top_k=top_k,
        min_score=min_score,
        document_names=document_names,
        mode=mode,
    )
    if not results and min_score > 0:
        results = search_hybrid(
            query=q,
            query_vector=q_vec,
            query_embed_model=embed_model,
            top_k=min(top_k, 5),
            min_score=0.0,
            document_names=document_names,
            mode=mode,
        )
    return results


def answer_question(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> tuple[str, str]:
    """Synthesize a concise, strictly grounded answer with inline [MM:SS] citations."""
    if not chunks:
        return "No matching segments were found in the indexed videos.", "none"

    context_lines = [
        f"[{i}] {c['document_name']} ({format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}):\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    ]
    context = "\n\n".join(context_lines)

    hist_text = ""
    if history:
        hist_text = "Recent conversation:\n" + "\n".join(
            f"Q: {h['query']}\nA: {h.get('answer', '')[:300]}" for h in history[-3:]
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

    bullets = [
        f"- **{c['document_name']} [{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}]** ({c.get('match_type', 'lexical')}): {c['text'][:260]}"
        for c in chunks[:4]
    ]
    return "Top matching segments (set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for synthesized answers):\n\n" + "\n".join(bullets), "extractive"
