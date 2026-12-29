"""Multi-provider AI helpers (Gemini native video, Groq Whisper/Llama, OpenAI, zero-key fallback)."""

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

from config import WHISPER_CHUNK_SEC

load_dotenv()
logger = logging.getLogger(__name__)


def _get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def get_api_keys() -> dict[str, str]:
    return {
        "gemini": _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY"),
        "groq": _get_secret("GROQ_API_KEY"),
        "openai": _get_secret("OPENAI_API_KEY"),
    }


def get_provider_status() -> dict[str, str]:
    keys = get_api_keys()
    if keys["gemini"]:
        video = "Gemini 2.5 Flash (audio+visual)"
    elif keys["groq"]:
        video = "Groq Whisper v3-turbo"
    elif keys["openai"]:
        video = "OpenAI Whisper-1"
    else:
        video = "YouTube captions only"

    if keys["gemini"]:
        embed = "Gemini embed-001"
    elif keys["openai"]:
        embed = "OpenAI embed-3-small"
    else:
        embed = "BM25 lexical only"

    if keys["gemini"]:
        llm = "Gemini 2.5 Flash"
    elif keys["groq"]:
        llm = "Groq Llama 3.3 70B"
    elif keys["openai"]:
        llm = "OpenAI GPT-4o-mini"
    else:
        llm = "Extractive fallback"

    return {"video": video, "embeddings": embed, "llm": llm, "has_any_key": str(any(keys.values()))}


def _retry(fn, attempts: int = 2, base_delay: float = 1.5):
    last_err = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            transient = any(tok in msg for tok in ("429", "rate", "timeout", "temporar", "503", "502", "connection"))
            if not transient or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_err  # pragma: no cover


def _extract_audio_slices(video_path: Path, slice_sec: int = WHISPER_CHUNK_SEC) -> list[tuple[Path, float]]:
    """Extract 16kHz mono 32k MP3 audio split into bounded slices (handles hour-long videos under 25 MB)."""
    out_dir = Path(tempfile.mkdtemp(prefix="vrag_audio_"))
    pattern = str(out_dir / "part_%03d.mp3")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
        "-f", "segment", "-segment_time", str(slice_sec), "-reset_timestamps", "1",
        pattern,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        for p in out_dir.glob("*"):
            p.unlink(missing_ok=True)
        out_dir.rmdir()
        raise RuntimeError(f"ffmpeg audio extraction failed: {res.stderr[-300:]}")

    parts = sorted(out_dir.glob("part_*.mp3"))
    if not parts:
        out_dir.rmdir()
        raise RuntimeError("No audio track found in video.")
    return [(p, idx * float(slice_sec)) for idx, p in enumerate(parts)]


def _cleanup_slices(slices: list[tuple[Path, float]]) -> None:
    dirs = set()
    for p, _ in slices:
        dirs.add(p.parent)
        p.unlink(missing_ok=True)
    for d in dirs:
        try:
            d.rmdir()
        except OSError:
            pass


def _transcribe_with_whisper(video_path: Path, provider: str, api_key: str) -> list[dict]:
    from openai import OpenAI

    kwargs = {"api_key": api_key}
    model = "whisper-1"
    if provider == "groq":
        kwargs["base_url"] = "https://api.groq.com/openai/v1"
        model = "whisper-large-v3-turbo"
    client = OpenAI(**kwargs)

    slices = _extract_audio_slices(video_path)
    out: list[dict] = []
    try:
        for audio_path, offset_sec in slices:
            if audio_path.stat().st_size == 0:
                continue

            def _call(path=audio_path):
                with open(path, "rb") as f:
                    return client.audio.transcriptions.create(
                        model=model,
                        file=f,
                        response_format="verbose_json",
                        timestamp_granularities=["segment"],
                    )

            resp = _retry(_call)
            segs = getattr(resp, "segments", None) or []
            slice_added = 0
            for s in segs:
                text = (s.get("text") if isinstance(s, dict) else getattr(s, "text", "")).strip()
                start = offset_sec + float(s.get("start") if isinstance(s, dict) else getattr(s, "start", 0.0))
                end = offset_sec + float(s.get("end") if isinstance(s, dict) else getattr(s, "end", start - offset_sec + 5.0))
                if text:
                    out.append({"start_time": start, "end_time": max(end, start + 0.5), "text": text})
                    slice_added += 1
            if slice_added == 0:
                full = (getattr(resp, "text", "") or "").strip()
                if full:
                    out.append({"start_time": offset_sec, "end_time": offset_sec + 30.0, "text": full})
        return out
    finally:
        _cleanup_slices(slices)


def _analyze_with_gemini(video_path: Path, api_key: str) -> list[dict]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=str(video_path))
    try:
        deadline = time.time() + 240
        while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError("Timed out waiting for Gemini video processing.")
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)
        if getattr(uploaded.state, "name", str(uploaded.state)) == "FAILED":
            raise RuntimeError("Gemini failed to process video file.")

        prompt = (
            "Break this video into chronological timestamped segments (15 to 45 seconds each). "
            "Include BOTH spoken content (transcript/key quotes) AND visual details "
            "(slides, code, text on screen, actions, objects, scene changes). "
            "Return ONLY a JSON array of objects with keys: "
            '"start_time" (number, seconds), "end_time" (number, seconds), "text" (string).'
        )
        resp = _retry(
            lambda: client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[uploaded, prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
        )
        data = json.loads((resp.text or "[]").strip())
        segments = []
        for item in data:
            txt = str(item.get("text", "")).strip()
            start = max(0.0, float(item.get("start_time", 0.0)))
            end = max(float(item.get("end_time", start + 15.0)), start + 1.0)
            if txt:
                segments.append({"start_time": start, "end_time": end, "text": txt})
        return segments
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def analyze_video_file(video_path: Path) -> tuple[list[dict], str]:
    keys = get_api_keys()
    errors = []

    if keys["gemini"]:
        try:
            segs = _analyze_with_gemini(video_path, keys["gemini"])
            if segs:
                return segs, "gemini-2.5-flash"
        except Exception as e:
            logger.warning(f"Gemini video analysis failed, trying fallback: {e}")
            errors.append(f"Gemini: {e}")

    if keys["groq"]:
        try:
            segs = _transcribe_with_whisper(video_path, "groq", keys["groq"])
            if segs:
                return segs, "groq-whisper-v3-turbo"
        except Exception as e:
            logger.warning(f"Groq Whisper failed, trying fallback: {e}")
            errors.append(f"Groq: {e}")

    if keys["openai"]:
        try:
            segs = _transcribe_with_whisper(video_path, "openai", keys["openai"])
            if segs:
                return segs, "openai-whisper-1"
        except Exception as e:
            logger.warning(f"OpenAI Whisper failed: {e}")
            errors.append(f"OpenAI: {e}")

    if not errors:
        raise RuntimeError(
            "No video API key configured. Add GEMINI_API_KEY (free tier), GROQ_API_KEY, "
            "or OPENAI_API_KEY — or paste a YouTube URL to use captions with zero keys."
        )
    raise RuntimeError("All video analysis providers failed: " + " | ".join(errors))


def embed_texts(texts: list[str]) -> tuple[list[list[float]] | None, str]:
    if not texts:
        return None, "none"
    keys = get_api_keys()

    if keys["gemini"]:
        try:
            from google import genai
            client = genai.Client(api_key=keys["gemini"])
            for model in ("gemini-embedding-001", "text-embedding-004"):
                try:
                    vectors = []
                    for i in range(0, len(texts), 64):
                        batch = texts[i : i + 64]
                        res = _retry(lambda b=batch, m=model: client.models.embed_content(model=m, contents=b))
                        vectors.extend([list(e.values) for e in res.embeddings])
                    return vectors, model
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"Gemini embeddings failed, trying fallback: {e}")

    if keys["openai"]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=keys["openai"])
            vectors = []
            for i in range(0, len(texts), 100):
                batch = texts[i : i + 100]
                res = _retry(lambda b=batch: client.embeddings.create(model="text-embedding-3-small", input=b))
                vectors.extend([d.embedding for d in res.data])
            return vectors, "text-embedding-3-small"
        except Exception as e:
            logger.warning(f"OpenAI embeddings failed, falling back to BM25: {e}")

    return None, "bm25-only"


def generate_text(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> tuple[str | None, str]:
    keys = get_api_keys()

    if keys["gemini"]:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=keys["gemini"])
            resp = _retry(
                lambda: client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                    ),
                )
            )
            if resp.text:
                return resp.text.strip(), "gemini-2.5-flash"
        except Exception as e:
            logger.warning(f"Gemini generation failed, trying fallback: {e}")

    if keys["groq"]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=keys["groq"], base_url="https://api.groq.com/openai/v1")
            resp = _retry(
                lambda: client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                )
            )
            return resp.choices[0].message.content.strip(), "groq-llama-3.3-70b"
        except Exception as e:
            logger.warning(f"Groq generation failed, trying fallback: {e}")

    if keys["openai"]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=keys["openai"])
            resp = _retry(
                lambda: client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                )
            )
            return resp.choices[0].message.content.strip(), "openai-gpt-4o-mini"
        except Exception as e:
            logger.warning(f"OpenAI generation failed: {e}")

    return None, "extractive"
