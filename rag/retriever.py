"""Multi-query expansion + hybrid BM25/dense RRF retrieval + LLM rerank & grounded reasoning."""

import html
import json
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


def _extract_json(raw: str, expect: type):
    """Extract the first valid JSON object/array even if wrapped in fences or prose."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, expect):
            return parsed
    except Exception:
        pass
    opener, closer = ("[", "]") if expect is list else ("{", "}")
    start = text.find(opener)
    end = text.rfind(closer)
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, expect):
                return parsed
        except Exception:
            pass
    return None


@lru_cache(maxsize=64)
def _expand_queries_cached(query: str) -> tuple[str, ...]:
    """Expand user question into 2-3 focused search phrases (cached to avoid redundant LLM calls)."""
    system = (
        "Generate 2 to 3 short, concrete search queries (3-6 words each) to find relevant moments in a video "
        "transcript and visual scene descriptions. Include synonyms and visual action words. "
        "Return ONLY a JSON array of strings."
    )
    raw, prov = generate_text(system, f"User question: {query}", temperature=0.1)
    if not raw or prov == "extractive":
        return (query,)
    arr = _extract_json(raw, list)
    if arr:
        extras = [str(x).strip() for x in arr if str(x).strip()][:3]
        return tuple([query] + [e for e in extras if e.lower() != query.lower()])
    return (query,)


def _expand_queries(query: str) -> list[str]:
    return list(_expand_queries_cached(query.strip()))


def highlight_terms_html(text: str, query: str) -> str:
    """Escape untrusted text first, then highlight matched raw query tokens safely."""
    safe = html.escape(text)
    terms = sorted(set(tokenize(query, stem=False)), key=len, reverse=True)[:10]
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r"\w*)\b", re.IGNORECASE)
    return pattern.sub(r'<mark class="qhl">\1</mark>', safe)


def retrieve_data(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    document_names: list[str] | None = None,
    mode: str = "hybrid",
    expand: bool = True,
) -> list[dict]:
    q = query.strip()
    if not q:
        return []

    top_k = max(1, min(int(top_k), 50))
    min_score = max(0.0, min(float(min_score), 1.0))

    queries = _expand_queries(q) if expand else [q]
    # Fuse rankings across original + expanded queries by (document, start_time)
    pooled: dict[tuple[str, int], dict] = {}
    for q_idx, sub_q in enumerate(queries):
        weight = 1.0 if q_idx == 0 else 0.72
        q_vec = None
        embed_model = "none"
        if mode != "lexical":
            vec_tuple, embed_model = _cached_query_embedding(sub_q)
            q_vec = list(vec_tuple) if vec_tuple is not None else None

        hits = search_hybrid(
            query=sub_q,
            query_vector=q_vec,
            query_embed_model=embed_model,
            top_k=max(top_k * 2, 12),
            min_score=0.0,
            document_names=document_names,
            mode=mode,
        )
        for h in hits:
            key = (h["document_name"], int(h["start_time"]))
            w_score = h["score"] * weight
            if key not in pooled:
                item = dict(h)
                item["score"] = round(min(w_score, 1.0), 4)
                pooled[key] = item
            else:
                pooled[key]["score"] = round(min(max(pooled[key]["score"], w_score) + 0.12, 1.0), 4)
                if h.get("match_type") == "hybrid":
                    pooled[key]["match_type"] = "hybrid"

    ranked = sorted(pooled.values(), key=lambda x: -x["score"])
    filtered = [r for r in ranked if r["score"] >= min_score]
    return (filtered or ranked)[:top_k]


def answer_with_reasoning(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> dict:
    """Rerank candidate chunks, verify evidence (anti-hallucination), and return answer + reasoning + filtered chunks."""
    if not chunks:
        return {
            "answer": "No matching segments were found in the indexed videos.",
            "reasoning": "The retrieval step returned zero candidate segments.",
            "confidence": "low",
            "provider": "none",
            "chunks": [],
        }

    context_lines = [
        f"[{i}] {c['document_name']} ({format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}):\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    ]
    context = "\n\n".join(context_lines)

    hist_text = ""
    if history:
        hist_text = "Recent conversation:\n" + "\n".join(
            f"Q: {h['query']}\nA: {h.get('answer', '')[:250]}" for h in history[-3:]
        ) + "\n\n"

    system = (
        "You are a careful, evidence-first video research assistant. NEVER invent, assume, or hallucinate "
        "anything not explicitly stated in the provided video segments.\n"
        "Return ONLY a JSON object with these keys:\n"
        '- "answer": clear, accurate answer citing exact timestamps inline like [MM:SS] (say explicitly if not shown/mentioned in the segments)\n'
        '- "reasoning": 1-2 concise sentences explaining which evidence supports the answer and why irrelevant clips were excluded\n'
        '- "confidence": "high", "medium", or "low"\n'
        '- "relevant_indices": array of 1-based integers of ALL segments that genuinely help answer the question (ordered most relevant first)'
    )
    user = f"{hist_text}Candidate segments:\n{context}\n\nQuestion: {query}"
    raw, provider = generate_text(system, user, temperature=0.1)

    if raw and provider != "extractive":
        data = _extract_json(raw, dict)
        if data is not None:
            try:
                idxs = [int(i) for i in data.get("relevant_indices", []) if 1 <= int(i) <= len(chunks)]
                selected = [chunks[i - 1] for i in dict.fromkeys(idxs)] if idxs else chunks
                conf = str(data.get("confidence", "medium")).lower()
                if conf not in ("high", "medium", "low"):
                    conf = "medium"
                return {
                    "answer": str(data.get("answer", "")).strip() or "No direct answer found in the indexed segments.",
                    "reasoning": str(data.get("reasoning", "")).strip(),
                    "confidence": conf,
                    "provider": provider,
                    "chunks": selected,
                }
            except Exception:
                pass
        return {
            "answer": raw.strip(),
            "reasoning": "Synthesized directly from the top retrieved segments.",
            "confidence": "medium",
            "provider": provider,
            "chunks": chunks,
        }

    bullets = [
        f"- **{c['document_name']} [{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}]** ({c.get('match_type', 'lexical')}): {c['text'][:240]}"
        for c in chunks[:5]
    ]
    return {
        "answer": "Top matching segments (configure a free Gemini or Groq key for reasoned synthesis):\n\n" + "\n".join(bullets),
        "reasoning": "Matched using stemmed BM25 + hybrid ranking (no active LLM key for reranking).",
        "confidence": "low",
        "provider": "extractive",
        "chunks": chunks,
    }


def answer_question(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> tuple[str, str]:
    res = answer_with_reasoning(query, chunks, history=history)
    return res["answer"], res["provider"]
