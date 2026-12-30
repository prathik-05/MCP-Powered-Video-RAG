"""Multi-query expansion + hybrid BM25/dense RRF retrieval + LLM rerank & grounded reasoning."""

import html
import json
import logging
import re
import time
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


_OUTCOME_QUERY_TERMS = frozenset({
    "final", "result", "results", "outcome", "winner", "won", "score", "scores", "total",
    "summary", "summarize", "conclusion", "end", "ending", "decided", "resolved", "answer",
    "goal", "goals", "penalty", "champion", "last",
})
_OUTCOME_TEXT_TERMS = frozenset({
    "final", "result", "outcome", "winner", "won", "score", "scored", "total", "conclusion",
    "decided", "resolved", "penalty", "summary", "celebrat", "trophy", "finish", "verdict",
})
_FILLER_TERMS = (
    "subscribe", "sponsored", "brought to you", "like and share", "ad on a",
    "advertisement", "promo", "fifa+ ad", "link in description", "trailer",
)


def _outcome_rerank(query: str, chunks: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Boost final-outcome metadata & penalize filler/ads; return (reranked, per_chunk_trace, ms)."""
    t0 = time.perf_counter()
    q_tokens = set(tokenize(query, stem=False))
    outcome_query = bool(q_tokens & _OUTCOME_QUERY_TERMS)

    max_end_by_doc: dict[str, float] = {}
    for c in chunks:
        dn = c.get("document_name", "")
        max_end_by_doc[dn] = max(max_end_by_doc.get(dn, 0.0), float(c.get("end_time", 0.0)))

    reranked = []
    trace_rows = []
    for c in chunks:
        raw = float(c.get("score", 0.0))
        text_l = (c.get("text") or "").lower()
        dn = c.get("document_name", "")
        doc_end = max(max_end_by_doc.get(dn, 0.0), 1.0)
        rel_pos = min(max(float(c.get("end_time", 0.0)) / doc_end, 0.0), 1.0)

        boost = 0.0
        notes = []
        if any(f in text_l for f in _FILLER_TERMS):
            boost -= 0.14
            notes.append("filler_penalty")
        if outcome_query:
            if any(t in text_l for t in _OUTCOME_TEXT_TERMS):
                boost += 0.08
                notes.append("outcome_terms")
            if rel_pos >= 0.65 and "filler_penalty" not in notes:
                boost += 0.05
                notes.append("late_outcome_pos")
        new_score = round(min(max(raw + boost, 0.0), 1.0), 4)
        item = dict(c)
        item["raw_score"] = round(raw, 4)
        item["outcome_boost"] = round(boost, 4)
        item["score"] = new_score
        reranked.append(item)
        trace_rows.append({
            "doc": dn,
            "ts": f"{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}",
            "match_type": c.get("match_type", "lexical"),
            "raw_score": round(raw, 4),
            "outcome_boost": round(boost, 4),
            "rerank_score": new_score,
            "signals": notes or ["base"],
        })

    reranked.sort(key=lambda x: -x["score"])
    trace_rows.sort(key=lambda x: -x["rerank_score"])
    ms = round((time.perf_counter() - t0) * 1000, 2)
    return reranked, trace_rows, ms


def answer_with_reasoning(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    retrieve_ms: float | None = None,
) -> dict:
    """Rerank with outcome metadata, verify evidence (anti-hallucination), and emit a full stage trace."""
    t_total = time.perf_counter()
    if not chunks:
        return {
            "answer": "No matching segments were found in the indexed videos.",
            "reasoning": "The retrieval step returned zero candidate segments.",
            "confidence": "low",
            "provider": "none",
            "chunks": [],
            "trace": {
                "retrieve_ms": round(retrieve_ms or 0.0, 1),
                "rerank_ms": 0.0,
                "select_ms": 0.0,
                "generate_ms": 0.0,
                "total_ms": round((time.perf_counter() - t_total) * 1000 + (retrieve_ms or 0.0), 1),
                "provider": "none",
                "candidates": 0,
                "selected_count": 0,
                "excluded_count": 0,
                "items": [],
            },
        }

    reranked, rerank_trace, rerank_ms = _outcome_rerank(query, chunks)

    context_lines = [
        f"[{i}] {c['document_name']} ({format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}):\n{c['text']}"
        for i, c in enumerate(reranked, 1)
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
    t_gen = time.perf_counter()
    raw, provider = generate_text(system, user, temperature=0.1)
    gen_ms = round((time.perf_counter() - t_gen) * 1000, 1)

    t_sel = time.perf_counter()
    selected = reranked
    selected_idx_set = set(range(1, len(reranked) + 1))
    answer_txt = ""
    reasoning_txt = ""
    conf = "medium"

    if raw and provider != "extractive":
        data = _extract_json(raw, dict)
        if data is not None:
            try:
                idxs = [int(i) for i in data.get("relevant_indices", []) if 1 <= int(i) <= len(reranked)]
                if idxs:
                    dedup = list(dict.fromkeys(idxs))
                    selected = [reranked[i - 1] for i in dedup]
                    selected_idx_set = set(dedup)
                conf = str(data.get("confidence", "medium")).lower()
                if conf not in ("high", "medium", "low"):
                    conf = "medium"
                answer_txt = str(data.get("answer", "")).strip() or "No direct answer found in the indexed segments."
                reasoning_txt = str(data.get("reasoning", "")).strip()
            except Exception:
                answer_txt = raw.strip()
                reasoning_txt = "Synthesized directly from the reranked segments."
        else:
            answer_txt = raw.strip()
            reasoning_txt = "Synthesized directly from the reranked segments."
    else:
        bullets = [
            f"- **{c['document_name']} [{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}]** ({c.get('match_type', 'lexical')}): {c['text'][:240]}"
            for c in reranked[:5]
        ]
        answer_txt = "Top matching segments (configure a free Gemini or Groq key for reasoned synthesis):\n\n" + "\n".join(bullets)
        reasoning_txt = "Outcome-aware rerank + stemmed BM25/hybrid (no active LLM key for synthesis)."
        conf = "low"
        provider = "extractive"

    sel_ms = round((time.perf_counter() - t_sel) * 1000, 2)
    trace_items = []
    for i, row in enumerate(rerank_trace, 1):
        included = i in selected_idx_set
        trace_items.append({
            **row,
            "idx": i,
            "status": "included" if included else "excluded",
            "reason": "selected_for_context" if included else "excluded_by_llm_rerank",
        })

    trace = {
        "retrieve_ms": round(retrieve_ms or 0.0, 1),
        "rerank_ms": rerank_ms,
        "select_ms": sel_ms,
        "generate_ms": gen_ms,
        "total_ms": round((time.perf_counter() - t_total) * 1000 + (retrieve_ms or 0.0), 1),
        "provider": provider,
        "candidates": len(reranked),
        "selected_count": len(selected),
        "excluded_count": len(reranked) - len(selected),
        "items": trace_items,
    }
    return {
        "answer": answer_txt,
        "reasoning": reasoning_txt,
        "confidence": conf,
        "provider": provider,
        "chunks": selected,
        "trace": trace,
    }


def answer_question(
    query: str,
    chunks: list[dict],
    history: list[dict] | None = None,
) -> tuple[str, str]:
    res = answer_with_reasoning(query, chunks, history=history)
    return res["answer"], res["provider"]
