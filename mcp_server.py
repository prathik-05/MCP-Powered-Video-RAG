"""FastMCP server exposing hardened, Ragie-free hybrid Video RAG tools."""

from datetime import datetime

from mcp.server.fastmcp import FastMCP

from config import safe_filename
from pipeline import (
    answer_question,
    chunk_video,
    clear_index,
    generate_notes,
    get_index_health,
    ingest_data,
    ingest_youtube_url,
    list_documents,
    reembed_index,
    retrieve_data,
)

mcp = FastMCP("video-rag")


@mcp.tool()
def ingest_data_tool(directory: str, replace: bool = False) -> str:
    """Index all MP4 videos from a directory into the local hybrid BM25 + vector store."""
    try:
        if replace:
            clear_index()
        summary = ingest_data(directory)
        ok = [f"{x['document_name']} ({x['chunks']} chunks via {x['provider']})" for x in summary["ingested"]]
        bad = [f"{n}: {e}" for n, e in summary["failed"]]
        parts = []
        if ok:
            parts.append("Indexed: " + ", ".join(ok))
        if bad:
            parts.append("Failed: " + " | ".join(bad))
        return "\n".join(parts) or "No MP4 files found."
    except Exception as e:
        return f"Failed to index videos: {e}"


@mcp.tool()
def ingest_youtube_tool(url: str, title: str | None = None) -> str:
    """Instantly index a YouTube video's timestamped captions (no MP4 download required)."""
    try:
        info = ingest_youtube_url(url, title=title)
        return f"Indexed {info['document_name']}: {info['chunks']} chunks ({info['embeddings']})."
    except Exception as e:
        return f"Failed to index YouTube URL: {e}"


@mcp.tool()
def list_indexed_videos_tool() -> list[dict]:
    """List all indexed videos with chunk counts, durations, and source providers."""
    return list_documents()


@mcp.tool()
def index_health_tool() -> dict:
    """Return index health summary (chunk count, doc count, embedding model, dimension)."""
    return get_index_health()


@mcp.tool()
def reembed_index_tool() -> dict:
    """Recompute dense embeddings for all indexed chunks using the active API key."""
    try:
        return reembed_index()
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def retrieve_data_tool(
    query: str,
    min_score: float = 0.0,
    top_k: int = 8,
    document_names: list[str] | None = None,
    mode: str = "hybrid",
) -> list[dict]:
    """Run hybrid BM25 + semantic cosine retrieval (RRF) across indexed videos."""
    try:
        valid_mode = mode if mode in ("hybrid", "semantic", "lexical") else "hybrid"
        return retrieve_data(
            query,
            top_k=max(1, min(int(top_k), 50)),
            min_score=max(0.0, min(float(min_score), 1.0)),
            document_names=document_names,
            mode=valid_mode,
        )
    except Exception as e:
        return [{"error": str(e)}]


@mcp.tool()
def answer_question_tool(
    query: str,
    top_k: int = 8,
    document_names: list[str] | None = None,
) -> dict:
    """Retrieve matching video segments and synthesize a grounded answer with [MM:SS] citations."""
    try:
        chunks = retrieve_data(query, top_k=max(1, min(int(top_k), 50)), document_names=document_names)
        answer, provider = answer_question(query, chunks)
        return {"answer": answer, "provider": provider, "sources": chunks}
    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def show_video_tool(document_name: str, start_time: float, end_time: float) -> str:
    """Cut and save a video clip from a local MP4 between start_time and end_time (seconds)."""
    try:
        path = chunk_video(document_name, start_time, end_time)
        return f"Video clip created: {path}"
    except Exception as e:
        return f"Failed to create video clip: {e}"


@mcp.tool()
def generate_notes_tool(
    query_or_topic: str,
    document_names: list[str] | None = None,
    min_score: float = 0.0,
    output_path: str | None = None,
) -> str:
    """Generate structured grounded Markdown notes with timestamps and save safely inside notes/."""
    try:
        if output_path is None:
            safe = safe_filename(query_or_topic[:32], default="topic")
            ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            output_path = f"notes_{safe}_{ts}.md"
        return generate_notes(
            query_or_topic,
            document_names=document_names,
            min_score=max(0.0, min(float(min_score), 1.0)),
            output_path=output_path,
        )
    except Exception as e:
        return f"Failed to generate notes: {e}"


if __name__ == "__main__":
    mcp.run()
