"""Lightweight local hybrid store: Okapi BM25 + dense numpy cosine + Reciprocal Rank Fusion (RRF)."""

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import INDEX_DIR

_CHUNKS_FILE = Path(INDEX_DIR) / "chunks.json"
_EMBED_FILE = Path(INDEX_DIR) / "embeddings.npz"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _load_chunks() -> list[dict]:
    if not _CHUNKS_FILE.exists():
        return []
    try:
        return json.loads(_CHUNKS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _load_embeddings() -> tuple[np.ndarray | None, str]:
    if not _EMBED_FILE.exists():
        return None, "none"
    try:
        data = np.load(_EMBED_FILE, allow_pickle=False)
        model = str(data["model"][0]) if "model" in data else "unknown"
        return data["vectors"].astype(np.float32), model
    except Exception:
        return None, "none"


def _save(chunks: list[dict], vectors: np.ndarray | None, embed_model: str) -> None:
    Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)
    _CHUNKS_FILE.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    if vectors is not None and len(vectors) == len(chunks) and len(chunks) > 0:
        np.savez_compressed(_EMBED_FILE, vectors=vectors.astype(np.float32), model=np.array([embed_model]))
    elif _EMBED_FILE.exists():
        _EMBED_FILE.unlink(missing_ok=True)


def clear_index() -> None:
    _CHUNKS_FILE.unlink(missing_ok=True)
    _EMBED_FILE.unlink(missing_ok=True)


def list_documents() -> list[dict]:
    chunks = _load_chunks()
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
    chunks = _load_chunks()
    vectors, model = _load_embeddings()
    keep_idx = [i for i, c in enumerate(chunks) if c["document_name"] != document_name]
    removed = len(chunks) - len(keep_idx)
    if removed == 0:
        return 0
    new_chunks = [chunks[i] for i in keep_idx]
    new_vecs = vectors[keep_idx] if (vectors is not None and len(vectors) == len(chunks)) else None
    _save(new_chunks, new_vecs, model)
    return removed


def upsert_document(
    document_name: str,
    chunks_in: list[dict],
    vectors_in: list[list[float]] | None = None,
    embed_model: str = "bm25-only",
    provider: str = "unknown",
    source_type: str = "file",
    source_url: str = "",
) -> int:
    """Replace any existing chunks for document_name and append the new chunks + vectors."""
    existing = _load_chunks()
    old_vecs, old_model = _load_embeddings()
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
            # Mixed embedding dimensions/providers -> keep BM25 clean rather than corrupting vector space
            final_vecs = None
            final_model = "bm25-only"
    elif kept_vecs is not None and len(kept_chunks) == len(final_chunks):
        final_vecs = kept_vecs
        final_model = old_model

    _save(final_chunks, final_vecs, final_model)
    return len(new_chunks)


def _bm25_scores(query: str, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    n = len(docs_tokens)
    scores = np.zeros(n, dtype=np.float32)
    q_terms = _tokenize(query)
    if n == 0 or not q_terms:
        return scores

    avgdl = sum(len(d) for d in docs_tokens) / max(n, 1)
    df = Counter()
    for d in docs_tokens:
        for term in set(d):
            df[term] += 1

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
        scores[i] = s
    return scores


def search_hybrid(
    query: str,
    query_vector: list[float] | None = None,
    query_embed_model: str = "none",
    top_k: int = 8,
    min_score: float = 0.0,
    document_names: list[str] | None = None,
) -> list[dict]:
    """Hybrid Okapi BM25 + cosine similarity fused via Reciprocal Rank Fusion (RRF)."""
    chunks = _load_chunks()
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
    docs_tokens = [_tokenize(c["text"]) for c in sub_chunks]
    bm25 = _bm25_scores(query, docs_tokens)

    vecs, store_model = _load_embeddings()
    use_dense = (
        query_vector is not None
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

    # Reciprocal Rank Fusion (k=60)
    k_rrf = 60.0
    bm25_ranks = np.argsort(-bm25)
    rrf = np.zeros(len(sub_chunks), dtype=np.float32)
    for rank, pos in enumerate(bm25_ranks):
        if bm25[pos] > 0:
            rrf[pos] += 1.0 / (k_rrf + rank + 1)

    if use_dense:
        dense_ranks = np.argsort(-dense)
        for rank, pos in enumerate(dense_ranks):
            if dense[pos] > 0:
                rrf[pos] += 1.0 / (k_rrf + rank + 1)

    max_possible = (2.0 if use_dense else 1.0) / (k_rrf + 1.0)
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
    return results[:top_k]
