"""Video clip cutting (MoviePy 1.x & 2.x compatible, path-traversal safe) + timestamp formatting."""

import logging
from pathlib import Path

try:
    from moviepy import VideoFileClip
    _MOVIEPY_V2 = True
except ImportError:
    from moviepy.editor import VideoFileClip
    _MOVIEPY_V2 = False

from config import CHUNKS_DIR, VIDEO_PADDING, VIDEOS_DIR, safe_filename, safe_resolve_child

logger = logging.getLogger(__name__)


def format_timestamp(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def chunk_video(
    document_name: str,
    start_time: float,
    end_time: float,
    directory: str = VIDEOS_DIR,
) -> Path:
    video_path = safe_resolve_child(directory, document_name)
    if not video_path.exists():
        raise FileNotFoundError(f"Local video file not found for clipping: {document_name}")

    output_dir = Path(CHUNKS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_filename(video_path.stem, default="clip")
    output_path = output_dir / f"{stem}_{max(0, int(start_time))}_{max(0, int(end_time))}.mp4"

    with VideoFileClip(str(video_path)) as video:
        duration = float(video.duration or end_time)
        t0 = max(0.0, float(start_time) - VIDEO_PADDING)
        t1 = min(duration, float(end_time) + VIDEO_PADDING)
        if t1 <= t0:
            raise ValueError(f"Invalid clip window: {t0:.1f}s – {t1:.1f}s")
        clip = video.subclipped(t0, t1) if _MOVIEPY_V2 else video.subclip(t0, t1)
        clip.write_videofile(str(output_path), codec="libx264", audio_codec="aac", logger=None)

    logger.info(f"Clip saved: {output_path}")
    return output_path
