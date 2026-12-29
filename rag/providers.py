"""Multi-provider AI helpers (Gemini native video, Groq Whisper/Llama, OpenAI, zero-key fallback)."""

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def _get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    # Streamlit Cloud exposes secrets via st.secrets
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
        video = "Gemini 2.5 Flash (audio + visual)"
    elif keys["groq"]:
        video = "Groq Whisper large-v3-turbo (audio)"
    elif keys["openai"]:
        video = "OpenAI Whisper (audio)"
    else:
        video = "YouTube captions only (no key)"

    if keys["gemini"]:
        embed = "Gemini embeddings"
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


def _extract_audio_mp3(video_path: Path) -> Path:
    """Compress video audio to lightweight 16kHz mono MP3 for fast Whisper uploads."""
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
        tmp.name,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        Path(tmp.name).unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg audio extraction failed: {res.stderr[-300:]}")
    return Path(tmp.name)


def _transcribe_with_whisper(video_path: Path, provider: str, api_key: str) -> list[dict]:
    from openai import OpenAI

    audio_path = _extract_audio_mp3(video_path)
    try:
        kwargs = {"api_key": api_key}
        model = "whisper-1"
        if provider == "groq":
            kwargs["base_url"] = "https://api.groq.com/openai/v1"
            model = "whisper-large-v3-turbo"
        client = OpenAI(**kwargs)
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model=model,
                file=f,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        segs = getattr(resp, "segments", None) or []
        out = []
        for s in segs:
            text = (s.get("text") if isinstance(s, dict) else getattr(s, "text", "")).strip()
            start = float(s.get("start") if isinstance(s, dict) else getattr(s, "start", 0.0))
            end = float(s.get("end") if isinstance(s, dict) else getattr(s, "end", start + 5.0))
            if text:
                out.append({"start_time": start, "end_time": max(end, start + 0.5), "text": text})
        if not out:
            full = (getattr(resp, "text", "") or "").strip()
            if full:
                out.append({"start_time": 0.0, "end_time": 30.0, "text": full})
        return out
    finally:
        audio_path.unlink(missing_ok=True)


def _analyze_with_gemini(video_path: Path, api_key: str) -> list[dict]:
    """Native multimodal video+audio segmentation via Gemini 2.5 Flash."""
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
            "Break this video into chronological timestamped segments (about 15 to 45 seconds each). "
            "For each segment, include BOTH what is spoken (transcript summary/key quotes) AND important "
            "visual details (slides, code, text on screen, actions, objects, scene changes). "
            "Return ONLY a JSON array of objects with keys: "
            '"start_time" (number, seconds), "end_time" (number, seconds), "text" (string).'
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
        )
        raw = (resp.text or "[]").strip()
        data = json.loads(raw)
        segments = []
        for item in data:
            txt = str(item.get("text", "")).strip()
            start = float(item.get("start_time", 0.0))
            end = float(item.get("end_time", start + 15.0))
            if txt:
                segments.append({"start_time": max(0.0, start), "end_time": max(end, start + 1.0), "text": txt})
        return segments
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def analyze_video_file(video_path: Path) -> tuple[list[dict], str]:
    """Return (timestamped_segments, provider_used) with clean automatic fallback."""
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
            "No video API key configured. Set GEMINI_API_KEY (recommended, free tier), "
            "GROQ_API_KEY, or OPENAI_API_KEY — or paste a YouTube URL to use captions with zero keys."
        )
    raise RuntimeError("All video analysis providers failed: " + " | ".join(errors))


def embed_texts(texts: list[str]) -> tuple[list[list[float]] | None, str]:
    """Compute dense embeddings via Gemini or OpenAI; return (None, 'bm25-only') if unavailable."""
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
                        res = client.models.embed_content(model=model, contents=batch)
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
                res = client.embeddings.create(model="text-embedding-3-small", input=batch)
                vectors.extend([d.embedding for d in res.data])
            return vectors, "text-embedding-3-small"
        except Exception as e:
            logger.warning(f"OpenAI embeddings failed, falling back to BM25: {e}")

    return None, "bm25-only"


def generate_text(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> tuple[str | None, str]:
    """Generate grounded text via Gemini, Groq, or OpenAI. Returns (None, 'extractive') if no key."""
    keys = get_api_keys()

    if keys["gemini"]:
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=keys["gemini"])
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            if resp.text:
                return resp.text.strip(), "gemini-2.5-flash"
        except Exception as e:
            logger.warning(f"Gemini generation failed, trying fallback: {e}")

    if keys["groq"]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=keys["groq"], base_url="https://api.groq.com/openai/v1")
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            return resp.choices[0].message.content.strip(), "groq-llama-3.3-70b"
        except Exception as e:
            logger.warning(f"Groq generation failed, trying fallback: {e}")

    if keys["openai"]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=keys["openai"])
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            return resp.choices[0].message.content.strip(), "openai-gpt-4o-mini"
        except Exception as e:
            logger.warning(f"OpenAI generation failed: {e}")

    return None, "extractive"
