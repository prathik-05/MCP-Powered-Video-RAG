"""Structured grounded note generation (Gemini / Groq / OpenAI + extractive fallback, path-safe)."""

from pathlib import Path

from config import NOTES_DIR, safe_output_path
from rag.providers import generate_text
from rag.retriever import retrieve_data
from utils.video_utils import format_timestamp


def generate_notes(
    topic: str,
    top_k: int = 12,
    document_names: list[str] | None = None,
    min_score: float = 0.0,
    output_path: str | None = None,
) -> str:
    chunks = retrieve_data(
        query=topic,
        top_k=top_k,
        min_score=min_score,
        document_names=document_names,
    )
    if not chunks:
        return "No relevant segments found for this topic."

    context = "\n\n".join(
        f"- {c['document_name']} [{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}]: {c['text']}"
        for c in chunks
    )
    system = (
        "Produce crisp, structured study notes in Markdown grounded ONLY in the supplied video segments. "
        "Include these sections: ## Overview, ## Key Takeaways, ## Timestamped Outline, and ## Open Questions / Action Items. "
        "Keep timestamps accurate as [MM:SS]. Do not invent facts."
    )
    user = f"Topic: {topic}\n\nRetrieved segments:\n{context}"
    notes, _ = generate_text(system, user, temperature=0.2)

    if not notes:
        notes = f"# Notes: {topic}\n\n## Retrieved Segments\n\n"
        for c in chunks:
            ts = f"{format_timestamp(c['start_time'])}–{format_timestamp(c['end_time'])}"
            notes += f"### {c['document_name']} · [{ts}]\n{c['text']}\n\n"

    if output_path:
        out = safe_output_path(NOTES_DIR, output_path, "notes.md")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        out.write_text(notes, encoding="utf-8")

    return notes
