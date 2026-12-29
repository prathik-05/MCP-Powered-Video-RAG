"""Ragie-free video & YouTube ingestion with overlapping sliding-window chunking and re-embedding."""

import logging
import os
from pathlib import Path

from config import CHUNK_OVERLAP, CHUNK_SECONDS, safe_filename, safe_resolve_child
from rag.providers import analyze_video_file, embed_texts
from rag.store import clear_index, get_all_chunks, replace_all_embeddings, upsert_document
from utils.youtube_utils import fetch_youtube_transcript

logger = logging.getLogger(__name__)


def chunk_segments(
    segments: list[dict],
    window_sec: float = CHUNK_SECONDS,
    overlap_sec: float = CHUNK_OVERLAP,
) -> list[dict]:
    """Merge fine-grained transcript/scene segments into overlapping retrieval windows."""
    if not segments:
        return []
    segs = sorted(segments, key=lambda s: float(s["start_time"]))
    chunks: list[dict] = []
    i = 0
    n = len(segs)

    while i < n:
        w_start = float(segs[i]["start_time"])
        w_end = w_start
        texts = []
        j = i
        while j < n:
            seg = segs[j]
            s_end = float(seg["end_time"])
            if texts and (s_end - w_start) > window_sec:
                break
            txt = str(seg.get("text", "")).strip()
            if txt:
                texts.append(txt)
                w_end = max(w_end, s_end)
            j += 1
        if texts:
            chunks.append({"start_time": w_start, "end_time": w_end, "text": " ".join(texts)})
        if j >= n:
            break
        next_i = j
        target_start = max(w_start + 1.0, w_end - overlap_sec)
        while next_i > i + 1 and float(segs[next_i - 1]["start_time"]) >= target_start:
            next_i -= 1
        i = next_i

    return chunks


def ingest_video(video_path: str | Path, document_name: str | None = None) -> dict:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    name = safe_filename(document_name or path.name)

    segments, provider = analyze_video_file(path)
    chunks = chunk_segments(segments)
    vectors, embed_model = embed_texts([c["text"] for c in chunks])
    count = upsert_document(
        document_name=name,
        chunks_in=chunks,
        vectors_in=vectors,
        embed_model=embed_model,
        provider=provider,
        source_type="file",
    )
    return {"document_name": name, "chunks": count, "provider": provider, "embeddings": embed_model}


def ingest_youtube_url(url: str, title: str | None = None) -> dict:
    segments, default_name = fetch_youtube_transcript(url)
    name = f"{safe_filename(title)}.yt" if (title and title.strip()) else default_name
    chunks = chunk_segments(segments)
    vectors, embed_model = embed_texts([c["text"] for c in chunks])
    count = upsert_document(
        document_name=name,
        chunks_in=chunks,
        vectors_in=vectors,
        embed_model=embed_model,
        provider="youtube-captions",
        source_type="youtube",
        source_url=url.strip(),
    )
    return {"document_name": name, "chunks": count, "provider": "youtube-captions", "embeddings": embed_model}


def reembed_index() -> dict:
    """Recompute dense embeddings for every chunk currently in the index."""
    chunks = get_all_chunks()
    if not chunks:
        return {"chunks": 0, "embeddings": "none"}
    vectors, embed_model = embed_texts([c["text"] for c in chunks])
    if vectors is None:
        raise RuntimeError("No embedding API key configured (GEMINI_API_KEY or OPENAI_API_KEY).")
    count = replace_all_embeddings(vectors, embed_model)
    return {"chunks": count, "embeddings": embed_model}


def ingest_data(directory: str | Path, selected_files: list[str] | None = None) -> dict:
    directory = Path(directory)
    if not directory.exists():
        return {"ingested": [], "failed": []}

    files = sorted(f for f in os.listdir(directory) if f.lower().endswith(".mp4"))
    if selected_files is not None:
        allowed = {safe_filename(f) for f in selected_files}
        files = [f for f in files if f in allowed]

    ingested, failed = [], []
    for fname in files:
        try:
            target = safe_resolve_child(directory, fname)
            info = ingest_video(target, document_name=target.name)
            logger.info(f"Indexed {target.name}: {info['chunks']} chunks via {info['provider']}")
            ingested.append(info)
        except Exception as e:
            logger.error(f"Failed {fname}: {e}")
            failed.append((fname, str(e)))
    return {"ingested": ingested, "failed": failed}


__all__ = ["chunk_segments", "clear_index", "ingest_data", "ingest_video", "ingest_youtube_url", "reembed_index"]
