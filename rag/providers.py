"""Multi-provider AI helpers using zero-SDK Gemini REST API + Groq Whisper/Llama + OpenAI + zero-key fallback."""

import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from config import WHISPER_CHUNK_SEC

load_dotenv()
logger = logging.getLogger(__name__)

_GEMINI_BASE = "https://generativelanguage.googleapis.com"
_GEMINI_GEN_MODELS = ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash")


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
        video = "Gemini Flash-Lite (audio+visual)"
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
        llm = "Gemini Flash-Lite"
    elif keys["groq"]:
        llm = "Groq Llama 3.3 70B"
    elif keys["openai"]:
        llm = "OpenAI GPT-4o-mini"
    else:
        llm = "Extractive fallback"

    return {"video": video, "embeddings": embed, "llm": llm, "has_any_key": str(any(keys.values()))}


def _human_error(provider: str, err: Exception) -> str:
    msg = str(err)
    low = msg.lower()
    if "insufficient_quota" in low or "credit_balance_exhausted" in low or "no credits remaining" in low:
        return f"{provider}: No API credits remaining (add credits or switch to Gemini/Groq free tier)."
    if "api_key_invalid" in low or "invalid api key" in low or "incorrect api key" in low:
        return f"{provider}: Invalid API key."
    if len(msg) > 220:
        return f"{provider}: {msg[:220]}..."
    return f"{provider}: {msg}"


def _retry(fn, attempts: int = 2, base_delay: float = 1.5):
    last_err = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            permanent = any(tok in msg for tok in ("insufficient_quota", "credit_balance_exhausted", "no credits", "invalid_api_key", "incorrect api key"))
            transient = any(tok in msg for tok in ("429", "rate", "timeout", "temporar", "503", "502", "connection"))
            if permanent or not transient or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_err  # pragma: no cover


def _http_json(method: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: int = 120) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = Request(url, data=data, headers=hdrs, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e


def _gemini_upload_file(video_path: Path, api_key: str) -> tuple[str, str]:
    """Upload MP4 via Gemini resumable Files REST API (zero google-genai SDK import issues)."""
    file_size = video_path.stat().st_size
    start_url = f"{_GEMINI_BASE}/upload/v1beta/files?key={api_key}"
    start_meta = json.dumps({"file": {"display_name": video_path.name}}).encode("utf-8")
    start_req = Request(
        start_url,
        data=start_meta,
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(file_size),
            "X-Goog-Upload-Header-Content-Type": "video/mp4",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(start_req, timeout=60) as resp:
            upload_url = resp.headers.get("X-Goog-Upload-URL") or resp.headers.get("x-goog-upload-url")
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Upload init failed (HTTP {e.code}): {detail}") from e
    if not upload_url:
        raise RuntimeError("Gemini upload did not return an upload URL.")

    payload = video_path.read_bytes()
    upload_req = Request(
        upload_url,
        data=payload,
        headers={
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        method="POST",
    )
    try:
        with urlopen(upload_req, timeout=240) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Upload transfer failed (HTTP {e.code}): {detail}") from e

    file_obj = info.get("file", info)
    name = file_obj.get("name", "")
    uri = file_obj.get("uri", "")
    state = file_obj.get("state", "PROCESSING")
    deadline = time.time() + 240
    while state == "PROCESSING":
        if time.time() > deadline:
            raise TimeoutError("Timed out waiting for Gemini video processing.")
        time.sleep(2)
        polled = _http_json("GET", f"{_GEMINI_BASE}/v1beta/{name}?key={api_key}", timeout=30)
        state = polled.get("state", "")
        uri = polled.get("uri", uri)
    if state == "FAILED":
        raise RuntimeError("Gemini failed to process video file.")
    return name, uri


def _discover_gemini_flash_models(api_key: str) -> list[str]:
    """Query Google's live model list as a fallback if hardcoded model names are retired."""
    try:
        data = _http_json("GET", f"{_GEMINI_BASE}/v1beta/models?key={api_key}", timeout=20)
        names = []
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods") or []
            raw_name = str(m.get("name", "")).removeprefix("models/")
            if "generateContent" in methods and "flash" in raw_name.lower() and "tts" not in raw_name.lower() and "image" not in raw_name.lower():
                names.append(raw_name)
        return sorted(names, reverse=True)[:4]
    except Exception:
        return []


def _gemini_generate_with_fallback(api_key: str, body: dict, timeout: int = 180) -> tuple[dict, str]:
    tried = list(_GEMINI_GEN_MODELS)
    last_err = None
    for model in tried:
        try:
            resp = _retry(
                lambda m=model: _http_json(
                    "POST",
                    f"{_GEMINI_BASE}/v1beta/models/{m}:generateContent?key={api_key}",
                    body=body,
                    timeout=timeout,
                )
            )
            return resp, model
        except Exception as e:
            last_err = e
            low = str(e).lower()
            if "404" in low or "no longer available" in low or "not found" in low:
                logger.warning(f"Gemini model {model} unavailable, trying next fallback...")
                continue
            raise

    # If all known names 404'd, discover active Flash models dynamically from Google
    for model in _discover_gemini_flash_models(api_key):
        if model in tried:
            continue
        try:
            resp = _retry(
                lambda m=model: _http_json(
                    "POST",
                    f"{_GEMINI_BASE}/v1beta/models/{m}:generateContent?key={api_key}",
                    body=body,
                    timeout=timeout,
                )
            )
            return resp, model
        except Exception as e:
            last_err = e
            if "404" in str(e).lower() or "not found" in str(e).lower():
                continue
            raise
    raise last_err or RuntimeError("No available Gemini Flash model found for this API key.")


def _analyze_with_gemini(video_path: Path, api_key: str) -> tuple[list[dict], str]:
    name, uri = _gemini_upload_file(video_path, api_key)
    try:
        prompt = (
            "Break this video into chronological timestamped segments (15 to 45 seconds each). "
            "Include BOTH spoken content (transcript/key quotes) AND visual details "
            "(slides, code, text on screen, actions, objects, scene changes). "
            "Return ONLY a JSON array of objects with keys: "
            '"start_time" (number, seconds), "end_time" (number, seconds), "text" (string).'
        )
        body = {
            "contents": [
                {
                    "parts": [
                        {"file_data": {"mime_type": "video/mp4", "file_uri": uri}},
                        {"text": prompt},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
        }
        resp, used_model = _gemini_generate_with_fallback(api_key, body, timeout=180)
        candidates = resp.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        raw = "".join(p.get("text", "") for p in parts).strip() or "[]"
        data = json.loads(raw)
        segments = []
        for item in data:
            txt = str(item.get("text", "")).strip()
            start = max(0.0, float(item.get("start_time", 0.0)))
            end = max(float(item.get("end_time", start + 15.0)), start + 1.0)
            if txt:
                segments.append({"start_time": start, "end_time": end, "text": txt})
        return segments, used_model
    finally:
        if name:
            try:
                _http_json("DELETE", f"{_GEMINI_BASE}/v1beta/{name}?key={api_key}", timeout=15)
            except Exception:
                pass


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


def analyze_video_file(video_path: Path) -> tuple[list[dict], str]:
    keys = get_api_keys()
    errors = []

    if keys["gemini"]:
        try:
            segs, used_model = _analyze_with_gemini(video_path, keys["gemini"])
            if segs:
                return segs, used_model
        except Exception as e:
            logger.warning(f"Gemini video analysis failed: {e}")
            errors.append(_human_error("Gemini", e))

    if keys["groq"]:
        try:
            segs = _transcribe_with_whisper(video_path, "groq", keys["groq"])
            if segs:
                return segs, "groq-whisper-v3-turbo"
        except Exception as e:
            logger.warning(f"Groq Whisper failed: {e}")
            errors.append(_human_error("Groq", e))

    if keys["openai"]:
        try:
            segs = _transcribe_with_whisper(video_path, "openai", keys["openai"])
            if segs:
                return segs, "openai-whisper-1"
        except Exception as e:
            logger.warning(f"OpenAI Whisper failed: {e}")
            errors.append(_human_error("OpenAI", e))

    if not errors:
        raise RuntimeError(
            "No video API key configured. Add GEMINI_API_KEY (free tier), GROQ_API_KEY, "
            "or OPENAI_API_KEY — or paste a YouTube URL to use captions with zero keys."
        )
    raise RuntimeError(" | ".join(errors))


def embed_texts(texts: list[str]) -> tuple[list[list[float]] | None, str]:
    if not texts:
        return None, "none"
    keys = get_api_keys()

    if keys["gemini"]:
        for model in ("gemini-embedding-001", "text-embedding-004"):
            try:
                vectors = []
                for i in range(0, len(texts), 64):
                    batch = texts[i : i + 64]
                    body = {
                        "requests": [
                            {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
                            for t in batch
                        ]
                    }
                    res = _retry(
                        lambda b=body, m=model: _http_json(
                            "POST",
                            f"{_GEMINI_BASE}/v1beta/models/{m}:batchEmbedContents?key={keys['gemini']}",
                            body=b,
                            timeout=60,
                        )
                    )
                    vectors.extend([e["values"] for e in res.get("embeddings", [])])
                if len(vectors) == len(texts):
                    return vectors, model
            except Exception as e:
                logger.warning(f"Gemini embeddings ({model}) failed: {e}")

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
            logger.warning(f"OpenAI embeddings failed, falling back to BM25: {_human_error('OpenAI', e)}")

    return None, "bm25-only"


def generate_text(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> tuple[str | None, str]:
    keys = get_api_keys()

    if keys["gemini"]:
        try:
            body = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": temperature},
            }
            resp, used_model = _gemini_generate_with_fallback(keys["gemini"], body, timeout=90)
            candidates = resp.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text, used_model
        except Exception as e:
            logger.warning(f"Gemini generation failed: {_human_error('Gemini', e)}")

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
            logger.warning(f"Groq generation failed: {_human_error('Groq', e)}")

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
            logger.warning(f"OpenAI generation failed: {_human_error('OpenAI', e)}")

    return None, "extractive"
