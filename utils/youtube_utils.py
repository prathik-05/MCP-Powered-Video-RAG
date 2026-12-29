"""YouTube transcript fast-path (zero API key) + optional MP4 download via yt-dlp."""

import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from config import VIDEOS_DIR

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_youtube_id(url: str) -> str | None:
    url = url.strip()
    if _ID_RE.match(url):
        return url
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in ("youtu.be",):
        vid = parsed.path.strip("/").split("/")[0]
        return vid if _ID_RE.match(vid) else None
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and _ID_RE.match(qs["v"][0]):
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        for marker in ("shorts", "embed", "live", "v"):
            if marker in parts:
                idx = parts.index(marker)
                if idx + 1 < len(parts) and _ID_RE.match(parts[idx + 1]):
                    return parts[idx + 1]
    return None


def fetch_youtube_transcript(url: str) -> tuple[list[dict], str]:
    """Fetch timestamped captions without downloading video (handles v0.x and v1.x APIs)."""
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    from youtube_transcript_api import YouTubeTranscriptApi

    # v1.x uses instance .fetch(); v0.x uses classmethod .get_transcript()
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        raw = YouTubeTranscriptApi.get_transcript(video_id)
        entries = list(raw)
    else:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id)
        entries = [
            {"text": s.text, "start": s.start, "duration": s.duration}
            for s in fetched
        ]

    segments = []
    for item in entries:
        text = str(item.get("text", "")).replace("\n", " ").strip()
        start = float(item.get("start", 0.0))
        dur = float(item.get("duration", 4.0))
        if text:
            segments.append({"start_time": start, "end_time": start + max(dur, 1.0), "text": text})
    if not segments:
        raise RuntimeError("No transcript captions were available for this YouTube video.")
    return segments, f"youtube_{video_id}"


def download_youtube_video(url: str) -> str:
    import yt_dlp

    output_dir = Path(VIDEOS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "format": "best[ext=mp4]/mp4",
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)
