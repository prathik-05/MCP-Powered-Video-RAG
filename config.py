"""Central configuration and path-safety helpers."""

import re
from pathlib import Path

VIDEOS_DIR = "videos"
CHUNKS_DIR = "video_chunks"
NOTES_DIR = "notes"
INDEX_DIR = "index"

CHUNK_SECONDS = 45
CHUNK_OVERLAP = 10

DEFAULT_TOP_K = 8
DEFAULT_MIN_SCORE = 0.05
VIDEO_PADDING = 2
MAX_UPLOAD_MB = 200
WHISPER_CHUNK_SEC = 600  # 10 min audio slices stay well under Whisper 25 MB limit

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def safe_filename(name: str, default: str = "file") -> str:
    """Strip directory traversal components and unsafe characters from a filename."""
    base = Path(name.replace("\\", "/")).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(" .")
    if not cleaned or cleaned in (".", ".."):
        return default
    return cleaned[:160]


def safe_resolve_child(base_dir: str | Path, child_name: str) -> Path:
    """Resolve child_name inside base_dir, rejecting path traversal or absolute escapes."""
    if not child_name or "\x00" in child_name:
        raise ValueError("Invalid filename.")
    if child_name.startswith(("/", "\\")):
        raise ValueError(f"Absolute path blocked: {child_name}")
    p = Path(child_name)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"Path traversal blocked: {child_name}")
    base = Path(base_dir).resolve()
    target = (base / p.name).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Path escapes allowed directory: {child_name}")
    return target


def safe_output_path(base_dir: str | Path, output_path: str | None, fallback_name: str) -> Path:
    """Resolve an optional output path strictly inside base_dir."""
    base = Path(base_dir).resolve()
    if not output_path:
        return (base / safe_filename(fallback_name)).resolve()
    return safe_resolve_child(base, output_path)
