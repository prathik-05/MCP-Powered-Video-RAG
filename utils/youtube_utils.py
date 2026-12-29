"""YouTube transcript fast-path (zero API key), oEmbed title lookup, and safe yt-dlp download."""

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

from config import VIDEOS_DIR, safe_filename

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_youtube_id(url: str) -> str | None:
    url = url.strip()
    if _ID_RE.match(url):
        return url
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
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


def fetch_youtube_title(video_id: str) -> str | None:
    """Fetch human-readable video title via public oEmbed (zero API key, short timeout)."""
    try:
        target = quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
        req = Request(
            f"https://www.youtube.com/oembed?url={target}&format=json",
            headers={"User-Agent": "video-intelligence-rag/1.0"},
        )
        with urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        title = str(data.get("title", "")).strip()
        return safe_filename(title, default=f"youtube_{video_id}") if title else None
    except Exception:
        return None


def fetch_youtube_transcript(url: str) -> tuple[list[dict], str]:
    """Fetch timestamped captions without downloading video (handles v0.x and v1.x APIs)."""
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    from youtube_transcript_api import YouTubeTranscriptApi

    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        entries = list(YouTubeTranscriptApi.get_transcript(video_id))
    else:
        api = YouTubeTranscriptApi()
        entries = [
            {"text": s.text, "start": s.start, "duration": s.duration}
            for s in api.fetch(video_id)
        ]

    segments = []
    for item in entries:
        text = str(item.get("text", "")).replace("\n", " ").strip()
        start = max(0.0, float(item.get("start", 0.0)))
        dur = float(item.get("duration", 4.0))
        if text:
            segments.append({"start_time": start, "end_time": start + max(dur, 1.0), "text": text})
    if not segments:
        raise RuntimeError("No transcript captions were available for this YouTube video.")

    title = fetch_youtube_title(video_id)
    display_name = f"{title}.yt" if title else f"youtube_{video_id}"
    return segments, display_name


def download_youtube_video(url: str) -> str:
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")
    import yt_dlp

    output_dir = Path(VIDEOS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "outtmpl": str(output_dir / "%(title).80s.%(ext)s"),
        "format": "best[ext=mp4]/mp4",
        "restrictfilenames": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        return ydl.prepare_filename(info)
