"""Atomic, cached local hybrid store: Okapi BM25 (stop-words + phrase boost) + cosine + RRF."""

import json
import math
import os
import re
import tempfile
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import INDEX_DIR

_CHUNKS_FILE = Path(INDEX_DIR) / "chunks.json"
_EMBED_FILE = Path(INDEX_DIR) / "embeddings.npz"
_LOCK = threading.RLock()
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "will", "with", "what", "when", "where", "which", "who", "how",
})

# In-process mtime-keyed cache avoids re-parsing JSON / decompressing NPZ on every query
_CACHE: dict = {"sig": None, "chunks": [], "tokens": [], "vecs": None, "model": "none"}


def _stem(word: str) -> str:
    """Lightweight suffix stemmer so 'goals'/'goal', 'scoring'/'scored', 'explaining'/'explanation' match."""
    if len(word) <= 3:
        return word
    for suf in ("ation", "ition", "ment", "ness", "ing", "ies", "ied", "ers", "ed", "es", "ly", "er", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return word[:-3] + "y"
            return word[: -len(suf)]
    return word


def tokenize(text: str, drop_stopwords: bool = True, stem: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        filtered = [t for t in toks if t not in _STOP_WORDS and len(t) > 1]
        toks = filtered or toks
    if stem:
        toks = [_stem(t) for t in toks]
    return toks


def _file_sig() -> tuple:
    cs = _CHUNKS_FILE.stat() if _CHUNKS_FILE.exists() else None
    es = _EMBED_FILE.stat() if _EMBED_FILE.exists() else None
    return (
        str(_CHUNKS_FILE),
        cs.st_mtime_ns if cs else 0,
        cs.st_size if cs else 0,
        str(_EMBED_FILE),
        es.st_mtime_ns if es else 0,
        es.st_size if es else 0,
    )


def _load_state() -> tuple[list[dict], list[list[str]], np.ndarray | None, str]:
    with _LOCK:
        sig = _file_sig()
        if _CACHE["sig"] == sig:
            return _CACHE["chunks"], _CACHE["tokens"], _CACHE["vecs"], _CACHE["model"]

        chunks: list[dict] = []
        if _CHUNKS_FILE.exists():
            try:
                chunks = json.loads(_CHUNKS_FILE.read_text(encoding="utf-8"))
            except Exception:
                chunks = []

        vecs: np.ndarray | None = None
        model = "none"
        if _EMBED_FILE.exists():
            try:
                with np.load(_EMBED_FILE, allow_pickle=False) as data:
                    model = str(data["model"][0]) if "model" in data else "unknown"
                    vecs = data["vectors"].astype(np.float32)
            except Exception:
                vecs, model = None, "none"

        tokens = [tokenize(c.get("text", "")) for c in chunks]
        _CACHE.update({"sig": sig, "chunks": chunks, "tokens": tokens, "vecs": vecs, "model": model})
        return chunks, tokens, vecs, model


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _save(chunks: list[dict], vectors: np.ndarray | None, embed_model: str) -> None:
    with _LOCK:
        chunks_bytes = json.dumps(chunks, indent=2, ensure_ascii=False).encode("utf-8")
        _atomic_write_bytes(_CHUNKS_FILE, chunks_bytes)
        if vectors is not None and len(vectors) == len(chunks) and len(chunks) > 0:
            tmp_npz = _EMBED_FILE.parent / f".{_EMBED_FILE.name}.{os.getpid()}.tmp.npz"
            try:
                np.savez_compressed(tmp_npz, vectors=vectors.astype(np.float32), model=np.array([embed_model]))
                os.replace(tmp_npz, _EMBED_FILE)
            except Exception:
                tmp_npz.unlink(missing_ok=True)
                raise
        elif _EMBED_FILE.exists():
            _EMBED_FILE.unlink(missing_ok=True)
        _CACHE["sig"] = None


def clear_index() -> None:
    with _LOCK:
        _CHUNKS_FILE.unlink(missing_ok=True)
        _EMBED_FILE.unlink(missing_ok=True)
        _CACHE["sig"] = None


def get_index_health() -> dict:
    chunks, _, vecs, model = _load_state()
    has_vectors = vecs is not None and len(vecs) == len(chunks) and len(chunks) > 0
    return {
        "total_chunks": len(chunks),
        "total_docs": len({c["document_name"] for c in chunks}),
        "has_vectors": has_vectors,
        "embed_model": model if has_vectors else "bm25-only",
        "embed_dim": int(vecs.shape[1]) if has_vectors else 0,
    }


def list_documents() -> list[dict]:
    chunks, _, _, _ = _load_state()
    docs: dict[str, dict] = {}
    for c in chunks:
        name = c["document_name"]
        entry = docs.setdefault(
            name,
            {
                "document_name": name,
                "chunks": 0,
                "duration": 0.0,
                "provider": c.get("provider", "unknown"),
                "source_type": c.get("source_type", "file"),
                "source_url": c.get("source_url", ""),
                "indexed_at": c.get("indexed_at", ""),
            },
        )
        entry["chunks"] += 1
        entry["duration"] = max(entry["duration"], float(c.get("end_time", 0.0)))
    return sorted(docs.values(), key=lambda x: x["document_name"].lower())


def delete_document(document_name: str) -> int:
    chunks, _, vectors, model = _load_state()
    keep_idx = [i for i, c in enumerate(chunks) if c["document_name"] != document_name]
    removed = len(chunks) - len(keep_idx)
    if removed == 0:
        return 0
    new_chunks = [chunks[i] for i in keep_idx]
    new_vecs = vectors[keep_idx] if (vectors is not None and len(vectors) == len(chunks)) else None
    _save(new_chunks, new_vecs, model)
    return removed


def replace_all_embeddings(vectors_in: list[list[float]], embed_model: str) -> int:
    chunks, _, _, _ = _load_state()
    if len(vectors_in) != len(chunks):
        raise ValueError("Vector count does not match chunk count.")
    _save(chunks, np.array(vectors_in, dtype=np.float32), embed_model)
    return len(chunks)


def get_all_chunks() -> list[dict]:
    chunks, _, _, _ = _load_state()
    return list(chunks)


def upsert_document(
    document_name: str,
    chunks_in: list[dict],
    vectors_in: list[list[float]] | None = None,
    embed_model: str = "bm25-only",
    provider: str = "unknown",
    source_type: str = "file",
    source_url: str = "",
) -> int:
    existing, _, old_vecs, old_model = _load_state()
    keep_idx = [i for i, c in enumerate(existing) if c["document_name"] != document_name]
    kept_chunks = [existing[i] for i in keep_idx]
    kept_vecs = old_vecs[keep_idx] if (old_vecs is not None and len(old_vecs) == len(existing) and len(keep_idx) > 0) else None

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    new_chunks = [
        {
            "document_name": document_name,
            "start_time": round(float(c["start_time"]), 2),
            "end_time": round(float(c["end_time"]), 2),
            "text": c["text"].strip(),
            "provider": provider,
            "source_type": source_type,
            "source_url": source_url,
            "indexed_at": ts,
        }
        for c in chunks_in
        if c.get("text", "").strip()
    ]
    if not new_chunks:
        return 0

    final_chunks = kept_chunks + new_chunks
    final_vecs = None
    final_model = embed_model

    if vectors_in is not None and len(vectors_in) == len(new_chunks):
        new_arr = np.array(vectors_in, dtype=np.float32)
        if kept_vecs is not None and old_model == embed_model and kept_vecs.shape[1] == new_arr.shape[1]:
            final_vecs = np.vstack([kept_vecs, new_arr])
        elif len(kept_chunks) == 0:
            final_vecs = new_arr
        else:
            final_vecs = None
            final_model = "bm25-only"
    elif kept_vecs is not None and len(kept_chunks) == len(final_chunks):
        final_vecs = kept_vecs
        final_model = old_model

    _save(final_chunks, final_vecs, final_model)
    return len(new_chunks)


def _bm25_scores(query: str, raw_texts: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    n = len(docs_tokens)
    scores = np.zeros(n, dtype=np.float32)
    q_terms = tokenize(query)
    if n == 0 or not q_terms:
        return scores

    avgdl = sum(len(d) for d in docs_tokens) / max(n, 1)
    df = Counter()
    for d in docs_tokens:
        for term in set(d):
            df[term] += 1

    # Exact phrase match boost rewards contiguous multi-word queries
    phrase = " ".join(tokenize(query, drop_stopwords=False))
    has_phrase = len(q_terms) >= 2 and len(phrase) >= 5

    for i, doc in enumerate(docs_tokens):
        dl = len(doc)
        if dl == 0:
            continue
        tf = Counter(doc)
        s = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            s += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1e-6))))
        if has_phrase and s > 0 and phrase in raw_texts[i].lower():
            s *= 1.35
        scores[i] = s
    return scores


def _merge_adjacent(results: list[dict], max_gap_sec: float = 0.0) -> list[dict]:
    """Only collapse strictly duplicate/nearly-identical hits (never merge distinct moments into 2 blobs)."""
    if len(results) <= 1:
        return results
    kept: list[dict] = []
    for r in results:
        merged = False
        for k in kept:
            if r["document_name"] != k["document_name"]:
                continue
            ov = min(r["end_time"], k["end_time"]) - max(r["start_time"], k["start_time"])
            min_len = max(min(r["end_time"] - r["start_time"], k["end_time"] - k["start_time"]), 1.0)
            if ov / min_len >= 0.65:
                if len(r["text"]) > len(k["text"]):
                    k["text"] = r["text"]
                k["score"] = max(k["score"], r["score"])
                if r["match_type"] == "hybrid":
                    k["match_type"] = "hybrid"
                merged = True
                break
        if not merged:
            kept.append(dict(r))
    kept.sort(key=lambda x: -x["score"])
    return kept


def search_hybrid(
    query: str,
    query_vector: list[float] | None = None,
    query_embed_model: str = "none",
    top_k: int = 8,
    min_score: float = 0.0,
    document_names: list[str] | None = None,
    mode: str = "hybrid",
) -> list[dict]:
    """Hybrid Okapi BM25 + dense cosine fused with RRF and adjacent-segment deduplication."""
    chunks, all_tokens, vecs, store_model = _load_state()
    if not chunks:
        return []

    if document_names:
        allowed = set(document_names)
        idx_map = [i for i, c in enumerate(chunks) if c["document_name"] in allowed]
    else:
        idx_map = list(range(len(chunks)))
    if not idx_map:
        return []

    sub_chunks = [chunks[i] for i in idx_map]
    sub_tokens = [all_tokens[i] for i in idx_map]
    sub_texts = [c["text"] for c in sub_chunks]
    bm25 = _bm25_scores(query, sub_texts, sub_tokens)

    use_dense = (
        mode != "lexical"
        and query_vector is not None
        and vecs is not None
        and len(vecs) == len(chunks)
        and store_model == query_embed_model
        and len(query_vector) == vecs.shape[1]
    )

    dense = np.zeros(len(sub_chunks), dtype=np.float32)
    if use_dense:
        qv = np.array(query_vector, dtype=np.float32)
        qv_norm = np.linalg.norm(qv) + 1e-9
        sub_vecs = vecs[idx_map]
        norms = np.linalg.norm(sub_vecs, axis=1) + 1e-9
        dense = (sub_vecs @ qv) / (norms * qv_norm)

    k_rrf = 60.0
    rrf = np.zeros(len(sub_chunks), dtype=np.float32)
    if mode != "semantic":
        for rank, pos in enumerate(np.argsort(-bm25)):
            if bm25[pos] > 0:
                rrf[pos] += 1.0 / (k_rrf + rank + 1)

    if use_dense:
        for rank, pos in enumerate(np.argsort(-dense)):
            if dense[pos] > 0:
                rrf[pos] += 1.0 / (k_rrf + rank + 1)

    max_possible = (2.0 if (use_dense and mode != "semantic") else 1.0) / (k_rrf + 1.0)
    results = []
    for i, c in enumerate(sub_chunks):
        norm_score = float(rrf[i] / max_possible) if max_possible > 0 else 0.0
        if use_dense and dense[i] > 0 and bm25[i] > 0:
            match_type = "hybrid"
        elif use_dense and dense[i] > 0:
            match_type = "semantic"
        elif bm25[i] > 0:
            match_type = "lexical"
        else:
            continue
        if norm_score < min_score:
            continue
        results.append(
            {
                "document_name": c["document_name"],
                "text": c["text"],
                "start_time": float(c["start_time"]),
                "end_time": float(c["end_time"]),
                "score": round(norm_score, 4),
                "match_type": match_type,
                "source_url": c.get("source_url", ""),
                "provider": c.get("provider", "unknown"),
            }
        )

    results.sort(key=lambda r: -r["score"])
    # Return broader candidate pool so LLM reranker/reasoning sees all real moments (never just 2!)
    merged = _merge_adjacent(results[: max(top_k * 3, 15)])
    return merged[:top_k]
