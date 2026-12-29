"""Video clip cutting (MoviePy 1.x & 2.x compatible, path-traversal safe) + timestamp formatting."""

import hashlib
import logging
import subprocess
from pathlib import Path

try:
    from moviepy import VideoFileClip
    _MOVIEPY_V2 = True
except ImportError:
    from moviepy.editor import VideoFileClip
    _MOVIEPY_V2 = False

from config import CHUNKS_DIR, INDEX_DIR, VIDEO_PADDING, VIDEOS_DIR, safe_filename, safe_resolve_child

logger = logging.getLogger(__name__)


def _run_thumb_ffmpeg(cmd: list[str], out_path: Path) -> bool:
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=12)
        return res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
    except Exception:
        return False


def extract_thumbnail(document_name: str, timestamp: float, directory: str = VIDEOS_DIR) -> str | None:
    """Extract and cache a crisp 480px-wide JPEG frame thumbnail via ffmpeg with keyframe-safe fallbacks."""
    try:
        video_path = safe_resolve_child(directory, document_name)
        if not video_path.exists():
            return None
        thumb_dir = Path(INDEX_DIR) / "thumbs"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        t = max(0.0, float(timestamp))
        key = hashlib.sha1(f"{video_path.name}:{int(t)}:480".encode("utf-8")).hexdigest()[:16]
        thumb_path = thumb_dir / f"{key}.jpg"
        if thumb_path.exists() and thumb_path.stat().st_size > 0:
            return str(thumb_path)

        base_out = ["-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4", str(thumb_path)]
        attempts = [
            # 1. Fast keyframe seek
            ["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", str(video_path), *base_out],
            # 2. Accurate decode seek (fixes late-GOP / past-last-keyframe timestamps)
            ["ffmpeg", "-y", "-i", str(video_path), "-ss", f"{t:.2f}", *base_out],
            # 3. Slight nudge earlier if timestamp is right at EOF
            ["ffmpeg", "-y", "-ss", f"{max(0.0, t - 2.0):.2f}", "-i", str(video_path), *base_out],
            # 4. Last frame fallback if timestamp exceeded actual video duration
            ["ffmpeg", "-y", "-sseof", "-1", "-i", str(video_path), *base_out],
        ]
        for cmd in attempts:
            if _run_thumb_ffmpeg(cmd, thumb_path):
                return str(thumb_path)
    except Exception as e:
        logger.debug(f"Thumbnail extraction skipped for {document_name}@{timestamp}: {e}")
    return None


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
