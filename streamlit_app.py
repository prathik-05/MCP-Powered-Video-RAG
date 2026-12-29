"""ARCHIVE — Production Ragie-free Hybrid Video RAG & MCP Intelligence Platform."""

import html
import json
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from config import (
    CHUNKS_DIR,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    MAX_UPLOAD_MB,
    NOTES_DIR,
    VIDEOS_DIR,
    safe_filename,
    safe_resolve_child,
)
from pipeline import (
    answer_question,
    chunk_video,
    clear_index,
    delete_document,
    format_timestamp,
    generate_notes,
    get_all_chunks,
    get_index_health,
    get_provider_status,
    highlight_terms_html,
    ingest_data,
    ingest_youtube_url,
    list_documents,
    reembed_index,
    retrieve_data,
)
from utils.youtube_utils import download_youtube_video

st.set_page_config(
    page_title="ARCHIVE — Video Intelligence",
    page_icon="○",
    layout="wide",
    initial_sidebar_state="expanded",
)

for d in (VIDEOS_DIR, CHUNKS_DIR, NOTES_DIR):
    Path(d).mkdir(parents=True, exist_ok=True)

for k, v in (
    ("results", []),
    ("last_query", ""),
    ("answer", ""),
    ("answer_provider", ""),
    ("clips", {}),
    ("history", []),
    ("notes_text", ""),
):
    st.session_state.setdefault(k, v)


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _safe_http_url(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return url.strip()
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Darkroom Editorial / Restrained Emerald (#2F9E8B)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
:root {
  --bg:        #0A0D0C;
  --bg-side:   #101514;
  --surface:   #161D1B;
  --surface-2: #1E2725;
  --border:    rgba(239, 244, 243, 0.10);
  --border-hi: rgba(239, 244, 243, 0.22);
  --ink:       #EFF4F3;
  --mist:      #C8D4D1;
  --emerald:   #2F9E8B;
  --emerald-2: #3BB8A2;
  --em-soft:   rgba(47, 158, 139, 0.15);
  --sand:      #D4B47C;
  --muted:     #899B97;
  --serif:     'Times New Roman', Times, Georgia, serif;
  --micro:     -apple-system, BlinkMacSystemFont, 'SF Pro Text', Arial, sans-serif;
  --ease:      cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}

*, *::before, *::after { box-sizing: border-box; box-shadow: none !important; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: var(--serif) !important;
  -webkit-font-smoothing: antialiased;
}
.main .block-container {
  max-width: 1380px !important;
  padding: 24px clamp(18px, 4vw, 56px) 56px !important;
}
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: rgba(239, 244, 243, 0.14); border-radius: 9999px; }

/* Protect Streamlit Material icon fonts */
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
[data-testid="stSidebarCollapseButton"] { display: none !important; }

/* Query term highlight */
mark.qhl {
  background: rgba(59, 184, 162, 0.22);
  color: #EFF4F3;
  border-radius: 4px;
  padding: 1px 4px;
}

/* Masthead */
.masthead {
  padding-bottom: 18px;
  margin-bottom: 22px;
  border-bottom: 1px solid var(--border);
}
.masthead-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.wordmark {
  font: 500 13px/1 var(--serif);
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--mist);
}
.masthead h1 {
  font: 500 clamp(30px, 4vw, 48px)/0.95 var(--serif) !important;
  text-transform: uppercase !important;
  color: var(--ink) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.masthead h1 .hl { color: var(--emerald-2); }
.pill-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
.spec-pill {
  font: 500 10px/1 var(--micro);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9999px;
  padding: 6px 12px;
}
.spec-pill b { color: var(--mist); font-weight: 600; margin-left: 6px; }
.spec-pill b.em { color: var(--emerald-2); }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--bg-side) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding: 22px 18px !important; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 11px !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span:not([data-testid="stIconMaterial"]) {
  font-family: var(--serif) !important;
  color: var(--ink) !important;
}
.sb-brand { padding-bottom: 14px; border-bottom: 1px solid var(--border); }
.sb-name { font: 500 23px/1 var(--serif); letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink); }
.sb-tag { font: 600 9px/1 var(--micro); letter-spacing: 0.12em; text-transform: uppercase; color: var(--emerald-2); margin-top: 6px; }
.sb-sec {
  font: 600 10px/1 var(--micro);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-top: 10px;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--border);
}
.engine-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px;
}
.eng-row {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 0;
  border-bottom: 1px solid rgba(239, 244, 243, 0.05);
}
.eng-row:last-child { border-bottom: none; }
.eng-k { font: 600 9px/1.3 var(--micro); text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); flex-shrink: 0; }
.eng-v { font: 500 10px/1.3 var(--micro); color: var(--mist); text-align: right; }

/* Sidebar Navigation Radio */
section[data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 4px !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
  padding: 9px 12px !important;
  border-radius: 10px !important;
  border: 1px solid transparent !important;
  margin: 0 !important;
  font: 500 12px/1 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.1em !important;
  transition: background-color 180ms var(--ease), border-color 180ms var(--ease) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover { background: var(--surface) !important; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
  background: var(--em-soft) !important;
  border-color: rgba(47, 158, 139, 0.4) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p { color: var(--emerald-2) !important; }
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child { display: none !important; }

/* Version-proof circular + Upload Dropzone */
[data-testid="stFileUploaderDropzone"] {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  text-align: center !important;
  gap: 16px !important;
  height: auto !important;
  min-height: 212px !important;
  max-height: none !important;
  overflow: visible !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 20px !important;
  padding: 36px 24px !important;
  transition: border-color 220ms var(--ease), background-color 220ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: rgba(47, 158, 139, 0.55) !important;
  background: var(--surface-2) !important;
}
[data-testid="stFileUploaderDropzone"] > span {
  order: -1 !important;
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  margin: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
  order: 1 !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  width: 100% !important;
  margin: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > span { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 6px !important;
  margin: 0 !important;
  text-align: center !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
  font: 500 clamp(17px, 2vw, 21px)/1.15 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child,
[data-testid="stFileUploaderDropzoneInstructions"] small {
  font: 500 10px/1.35 var(--micro) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.1em !important;
  color: var(--muted) !important;
}
[data-testid="stFileUploaderDropzone"] button {
  position: relative !important;
  width: 72px !important;
  height: 72px !important;
  min-width: 72px !important;
  min-height: 72px !important;
  padding: 0 !important;
  margin: 0 !important;
  border-radius: 50% !important;
  background: var(--em-soft) !important;
  border: 1.5px solid var(--emerald) !important;
  font-size: 0 !important;
  line-height: 0 !important;
  overflow: hidden !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: transform 220ms var(--ease), background-color 220ms var(--ease), border-color 220ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"] button > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] button::after {
  content: '+';
  position: absolute !important;
  inset: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  font-size: 32px;
  font-weight: 300;
  color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] button:hover {
  background: var(--emerald) !important;
  border-color: var(--ink) !important;
  transform: scale(1.06) !important;
}

/* Inputs & Buttons */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
  font-family: var(--micro) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus { border-color: var(--emerald) !important; }
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  background: var(--surface) !important;
  border: 1px solid var(--border-hi) !important;
  border-radius: 9999px !important;
  color: var(--ink) !important;
  font: 500 12px/1 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  padding: 10px 20px !important;
  min-height: 40px !important;
  transition: background-color 180ms var(--ease), border-color 180ms var(--ease), transform 160ms var(--ease) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
  background: var(--surface-2) !important;
  border-color: var(--emerald-2) !important;
  transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"] {
  background: var(--emerald) !important;
  border-color: var(--emerald) !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: var(--emerald-2) !important;
  border-color: var(--emerald-2) !important;
}

/* Cards & Panels */
.sec-title {
  font: 500 clamp(22px, 2.4vw, 28px)/1.05 var(--serif);
  text-transform: uppercase;
  color: var(--ink);
  margin: 4px 0 14px;
}
.sec-kicker {
  font: 600 10px/1 var(--micro);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 18px 0 8px;
}
.file-row {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  height: 40px;
  min-height: 40px;
  padding: 0 16px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: nowrap;
}
div[data-testid="stMarkdownContainer"]:has(.file-row),
div[data-testid="stMarkdown"]:has(.file-row),
div[data-testid="stElementContainer"]:has(.file-row) {
  margin-bottom: 0 !important;
  padding-bottom: 0 !important;
  line-height: 1 !important;
}
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 12px;
  animation: fadeIn 300ms var(--ease);
}
.answer-head {
  background: var(--surface);
  border: 1px solid rgba(47, 158, 139, 0.35);
  border-left: 3px solid var(--emerald);
  border-radius: 12px;
  padding: 12px 18px;
  margin: 14px 0 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding-bottom: 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.panel-title { font: 500 12px/1 var(--serif); letter-spacing: 0.08em; text-transform: uppercase; color: var(--mist); }
.file-name { font: 500 13px/1.2 var(--micro); color: var(--ink); word-break: break-word; }
.badge {
  font: 600 9px/1 var(--micro);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  border-radius: 9999px;
  padding: 4px 9px;
  border: 1px solid var(--border);
  color: var(--sand);
  background: rgba(212, 180, 124, 0.10);
  white-space: nowrap;
}
.badge.hybrid { color: var(--emerald-2); border-color: rgba(47, 158, 139, 0.45); background: var(--em-soft); }
.seg-meta {
  font: 600 10px/1 var(--micro);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  display: flex;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.seg-meta b { color: var(--emerald-2); font-weight: 600; }
.seg-body { font: 400 14px/1.62 var(--micro); color: var(--ink); margin: 0; }
.score-bar { height: 3px; background: rgba(239, 244, 243, 0.08); border-radius: 9999px; overflow: hidden; margin-top: 12px; }
.score-fill { height: 100%; background: var(--emerald); border-radius: 9999px; }

/* Timeline */
.tl-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  font: 500 10px/1 var(--micro);
  color: var(--muted);
  margin: 8px 0 16px;
}
.tl-track { position: relative; flex: 1; height: 4px; background: rgba(239, 244, 243, 0.10); border-radius: 9999px; }
.tl-dot { position: absolute; top: -3px; width: 10px; height: 10px; border-radius: 50%; background: var(--emerald-2); transform: translateX(-50%); }

/* KPI Strip */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  overflow: hidden;
  margin-bottom: 18px;
}
.kpi-cell { padding: 16px 18px; border-right: 1px solid var(--border); }
.kpi-cell:last-child { border-right: none; }
.kpi-k { font: 600 9px/1 var(--micro); letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
.kpi-v { font: 500 clamp(22px, 2.2vw, 30px)/1 var(--serif); color: var(--ink); font-variant-numeric: tabular-nums; }
.kpi-v.em { color: var(--emerald-2); }

[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  margin-top: 12px !important;
}
.stAlert {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  color: var(--ink) !important;
}
@media (max-width: 640px) {
  .main .block-container { padding: 14px 14px 40px !important; }
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stButton > button, .stDownloadButton > button { min-height: 42px !important; }
  [data-testid="stFileUploaderDropzone"] button { width: 68px !important; min-width: 68px !important; height: 68px !important; min-height: 68px !important; }
}
#MainMenu, footer, .stDeployButton,
[data-testid="stAppDeployButton"],
.viewerBadge_container__1QSob { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; }
</style>
""",
    unsafe_allow_html=True,
)


def render_timeline(results: list[dict]) -> None:
    max_t = max((float(r["end_time"]) for r in results), default=0.0)
    if max_t <= 0:
        return
    dots = "".join(
        f'<span class="tl-dot" title="{_esc(r["document_name"])} {format_timestamp(r["start_time"])}" '
        f'style="left:{min(max(r["start_time"] / max_t * 100, 1), 99):.1f}%"></span>'
        for r in results
    )
    st.markdown(
        f'<div class="tl-wrap"><span>00:00</span><div class="tl-track">{dots}</div>'
        f'<span>{format_timestamp(max_t)}</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    status = get_provider_status()
    health = get_index_health()
    indexed_docs = list_documents()
    local_videos = sorted(Path(VIDEOS_DIR).glob("*.mp4"), key=lambda p: p.name.lower())

    with st.sidebar:
        st.markdown(
            '<div class="sb-brand"><div class="sb-name">ARCHIVE</div>'
            '<div class="sb-tag">VIDEO RAG · MCP</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sb-sec">WORKSPACE</div>', unsafe_allow_html=True)
        page = st.radio("NAVIGATION", ["LIBRARY", "INDEX", "SEARCH", "EXPORTS"], label_visibility="collapsed")

        st.markdown('<div class="sb-sec">ACTIVE BACKEND</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="engine-card">'
            f'<div class="eng-row"><span class="eng-k">VIDEO</span><span class="eng-v">{_esc(status["video"])}</span></div>'
            f'<div class="eng-row"><span class="eng-k">EMBED</span><span class="eng-v">{_esc(status["embeddings"])}</span></div>'
            f'<div class="eng-row"><span class="eng-k">LLM</span><span class="eng-v">{_esc(status["llm"])}</span></div>'
            f'<div class="eng-row"><span class="eng-k">INDEX</span><span class="eng-v">{_esc(health["embed_model"])}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="masthead">'
        f'<div class="masthead-top"><span class="wordmark">ARCHIVE</span></div>'
        f'<h1>VIDEO <span class="hl">INTELLIGENCE</span></h1>'
        f'<div class="pill-row">'
        f'<span class="spec-pill">LOCAL MP4<b>{len(local_videos)}</b></span>'
        f'<span class="spec-pill">INDEXED<b class="em">{health["total_docs"]}</b></span>'
        f'<span class="spec-pill">CHUNKS<b>{health["total_chunks"]}</b></span>'
        f'<span class="spec-pill">MODE<b class="em">{"HYBRID RRF" if health["has_vectors"] else "BM25"}</b></span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if status["has_any_key"] == "False":
        st.info("No API key set. YouTube captions index & search via BM25 with zero keys; add GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for MP4 analysis, dense embeddings, and AI answers.")

    # ── LIBRARY ────────────────────────────────────────────────────────────────
    if page == "LIBRARY":
        st.markdown('<div class="sec-title">LIBRARY</div>', unsafe_allow_html=True)

        st.markdown('<div class="sec-kicker">YOUTUBE IMPORT</div>', unsafe_allow_html=True)
        y1, y2, y3 = st.columns([3, 1.3, 1.3], vertical_alignment="center")
        with y1:
            yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
        with y2:
            idx_yt = st.button("INDEX CAPTIONS", type="primary", use_container_width=True)
        with y3:
            dl_yt = st.button("DOWNLOAD MP4", use_container_width=True)

        if idx_yt:
            if not yt_url.strip():
                st.warning("Paste a YouTube URL first.")
            else:
                try:
                    with st.spinner("Fetching transcript and indexing..."):
                        info = ingest_youtube_url(yt_url.strip())
                    st.success(f"Indexed {info['document_name']} ({info['chunks']} chunks · {info['embeddings']}).")
                    st.rerun()
                except Exception as e:
                    st.error(f"YouTube caption indexing failed: {e}")

        if dl_yt:
            if not yt_url.strip():
                st.warning("Paste a YouTube URL first.")
            else:
                try:
                    with st.spinner("Downloading MP4 via yt-dlp..."):
                        out_path = download_youtube_video(yt_url.strip())
                    st.success(f"Saved {Path(out_path).name}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Download failed: {e}")

        st.markdown('<div class="sec-kicker">UPLOAD LOCAL MP4</div>', unsafe_allow_html=True)
        uploads = st.file_uploader("VIDEO · MP4", type=["mp4"], accept_multiple_files=True, key="vid_up", label_visibility="collapsed")
        if uploads:
            saved = 0
            for f in uploads:
                data = f.read()
                if not data:
                    continue
                if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f"{f.name} exceeds {MAX_UPLOAD_MB} MB limit.")
                    continue
                clean_name = safe_filename(f.name, default="video.mp4")
                if not clean_name.lower().endswith(".mp4"):
                    clean_name += ".mp4"
                dest = safe_resolve_child(VIDEOS_DIR, clean_name)
                if not dest.exists():
                    dest.write_bytes(data)
                    saved += 1
            if saved:
                st.success(f"Saved {saved} video file(s).")
                st.rerun()

        if local_videos:
            st.markdown('<div class="sec-kicker">LOCAL FILES</div>', unsafe_allow_html=True)
            for vid in local_videos:
                mb = vid.stat().st_size / (1024 * 1024)
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="file-row">'
                        f'<span class="file-name">{_esc(vid.name)}</span>'
                        f'<span class="badge">{mb:.1f} MB</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("DELETE", key=f"del_vid_{vid.name}", use_container_width=True):
                        safe_resolve_child(VIDEOS_DIR, vid.name).unlink(missing_ok=True)
                        st.rerun()

    # ── INDEX ──────────────────────────────────────────────────────────────────
    elif page == "INDEX":
        st.markdown('<div class="sec-title">INDEX</div>', unsafe_allow_html=True)
        vec_label = f"{health['embed_dim']}D" if health["has_vectors"] else "BM25"
        st.markdown(
            f'<div class="kpi-strip">'
            f'<div class="kpi-cell"><div class="kpi-k">INDEXED VIDEOS</div><div class="kpi-v em">{health["total_docs"]}</div></div>'
            f'<div class="kpi-cell"><div class="kpi-k">TOTAL CHUNKS</div><div class="kpi-v">{health["total_chunks"]}</div></div>'
            f'<div class="kpi-cell"><div class="kpi-k">VECTOR SPACE</div><div class="kpi-v">{_esc(vec_label)}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        names = [v.name for v in local_videos]
        selected = st.multiselect("SELECT LOCAL MP4 FILES TO INDEX", names, default=names)
        replace_all = st.checkbox("Replace existing index before indexing", value=False)

        b1, b2 = st.columns([2, 1], vertical_alignment="center")
        with b1:
            run_idx = st.button("START INDEXING", type="primary", use_container_width=True)
        with b2:
            reembed_btn = st.button("RE-EMBED INDEX", use_container_width=True, disabled=health["total_chunks"] == 0)

        if run_idx:
            if not selected:
                st.warning("Select at least one MP4 file (or import a YouTube URL in LIBRARY).")
            else:
                try:
                    with st.spinner("Analyzing videos and building hybrid index..."):
                        if replace_all:
                            clear_index()
                        summary = ingest_data(VIDEOS_DIR, selected_files=selected)
                    for item in summary["ingested"]:
                        st.success(f"Indexed {item['document_name']}: {item['chunks']} chunks via {item['provider']} ({item['embeddings']}).")
                    for fname, err in summary["failed"]:
                        st.error(f"Failed {fname}: {err}")
                    if summary["ingested"]:
                        st.rerun()
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

        if reembed_btn:
            try:
                with st.spinner("Recomputing dense embeddings for all chunks..."):
                    res = reembed_index()
                st.success(f"Re-embedded {res['chunks']} chunks with {res['embeddings']}.")
                st.rerun()
            except Exception as e:
                st.error(f"Re-embed failed: {e}")

        if indexed_docs:
            st.markdown('<div class="sec-kicker">INDEXED DOCUMENTS</div>', unsafe_allow_html=True)
            for doc in indexed_docs:
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="file-row" style="padding:8px 16px">'
                        f'<span class="file-name">{_esc(doc["document_name"])}</span>'
                        f'<span class="seg-meta" style="margin:0">'
                        f'<span>CHUNKS <b>{doc["chunks"]}</b></span>'
                        f'<span>LENGTH <b>{format_timestamp(doc["duration"])}</b></span>'
                        f'<span>{_esc(doc["provider"])}</span>'
                        f'</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("REMOVE", key=f"rm_{doc['document_name']}", use_container_width=True):
                        delete_document(doc["document_name"])
                        st.rerun()

    # ── SEARCH ─────────────────────────────────────────────────────────────────
    elif page == "SEARCH":
        st.markdown('<div class="sec-title">SEARCH</div>', unsafe_allow_html=True)
        doc_names = [d["document_name"] for d in indexed_docs]
        if not doc_names:
            st.warning("No videos indexed yet. Import a YouTube URL in LIBRARY or index MP4s in INDEX.")
            return

        doc_filter = st.multiselect("FILTER VIDEOS", doc_names, default=doc_names)
        with st.expander("RETRIEVAL SETTINGS", expanded=False):
            r1, r2, r3 = st.columns(3)
            with r1:
                mode = st.selectbox("MODE", ["hybrid", "semantic", "lexical"], index=0)
            with r2:
                top_k = st.slider("TOP K", 3, 20, DEFAULT_TOP_K, 1)
            with r3:
                min_score = st.slider("MIN SCORE", 0.0, 0.8, DEFAULT_MIN_SCORE, 0.05)

        q1, q2 = st.columns([4, 1.2], vertical_alignment="center")
        with q1:
            query = st.text_input("Question", placeholder="Ask anything across your indexed videos...", label_visibility="collapsed")
        with q2:
            ask = st.button("ASK", type="primary", use_container_width=True)

        if ask:
            if not query.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Running hybrid retrieval and synthesizing answer..."):
                        hits = retrieve_data(
                            query.strip(),
                            top_k=top_k,
                            min_score=min_score,
                            document_names=doc_filter or None,
                            mode=mode,
                        )
                        ans, prov = answer_question(query.strip(), hits, history=st.session_state.history)
                    st.session_state.last_query = query.strip()
                    st.session_state.results = hits
                    st.session_state.answer = ans
                    st.session_state.answer_provider = prov
                    st.session_state.history.append({"query": query.strip(), "answer": ans})
                except Exception as e:
                    st.error(f"Search failed: {e}")

        if st.session_state.answer:
            st.markdown(
                f'<div class="answer-head">'
                f'<span class="panel-title">ANSWER</span>'
                f'<span class="badge hybrid">{_esc(st.session_state.answer_provider)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(st.session_state.answer)

        if st.session_state.results:
            st.markdown('<div class="sec-kicker">MATCHING SEGMENTS</div>', unsafe_allow_html=True)
            render_timeline(st.session_state.results)
            for i, r in enumerate(st.session_state.results):
                ts = f"{format_timestamp(r['start_time'])}–{format_timestamp(r['end_time'])}"
                score_pct = min(max(r["score"] * 100, 0), 100)
                badge_cls = "hybrid" if r.get("match_type") == "hybrid" else ""
                body_html = highlight_terms_html(r["text"], st.session_state.last_query)
                c1, c2 = st.columns([4, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="panel">'
                        f'<div class="panel-head">'
                        f'<span class="file-name">{_esc(r["document_name"])}</span>'
                        f'<span class="badge {badge_cls}">{_esc(r.get("match_type", "lexical"))} · {score_pct:.0f}%</span>'
                        f'</div>'
                        f'<div class="seg-meta"><span>TIMESTAMP <b>{ts}</b></span><span>{_esc(r.get("provider", ""))}</span></div>'
                        f'<p class="seg-body">{body_html}</p>'
                        f'<div class="score-bar"><div class="score-fill" style="width:{score_pct:.1f}%"></div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    safe_local = None
                    try:
                        cand = safe_resolve_child(VIDEOS_DIR, r["document_name"])
                        if cand.exists():
                            safe_local = cand
                    except ValueError:
                        pass
                    if safe_local:
                        if st.button("CUT CLIP", key=f"clip_{i}", use_container_width=True):
                            try:
                                with st.spinner("Cutting clip..."):
                                    cp = chunk_video(safe_local.name, r["start_time"], r["end_time"])
                                st.session_state.clips[f"clip_{i}"] = str(cp)
                            except Exception as e:
                                st.error(f"Clip failed: {e}")
                    else:
                        safe_url = _safe_http_url(r.get("source_url", ""))
                        if safe_url:
                            sep = "&" if "?" in safe_url else "?"
                            st.link_button("OPEN AT TS", f"{safe_url}{sep}t={int(r['start_time'])}s", use_container_width=True)
                if f"clip_{i}" in st.session_state.clips and Path(st.session_state.clips[f"clip_{i}"]).exists():
                    st.video(st.session_state.clips[f"clip_{i}"])

        st.markdown('<div class="sec-kicker">STRUCTURED NOTES</div>', unsafe_allow_html=True)
        n1, n2 = st.columns([4, 1.2], vertical_alignment="center")
        with n1:
            topic = st.text_input("Notes topic", placeholder="Topic for structured study notes...", label_visibility="collapsed")
        with n2:
            gen_btn = st.button("GENERATE NOTES", use_container_width=True)
        if gen_btn:
            if not topic.strip():
                st.warning("Enter a topic first.")
            else:
                try:
                    with st.spinner("Generating structured notes..."):
                        st.session_state.notes_text = generate_notes(topic.strip(), document_names=doc_filter or None)
                except Exception as e:
                    st.error(f"Notes failed: {e}")
        if st.session_state.notes_text:
            st.markdown(st.session_state.notes_text)

        if st.session_state.history:
            with st.expander("CONVERSATION HISTORY", expanded=False):
                if st.button("CLEAR HISTORY"):
                    st.session_state.history = []
                    st.session_state.results = []
                    st.session_state.answer = ""
                    st.rerun()
                for h in reversed(st.session_state.history[-6:]):
                    st.markdown(f"**Q:** {h['query']}\n\n{h['answer'][:400]}")
                    st.markdown("---")

    # ── EXPORTS ────────────────────────────────────────────────────────────────
    elif page == "EXPORTS":
        st.markdown('<div class="sec-title">EXPORTS</div>', unsafe_allow_html=True)

        clips_ok = [(k, p) for k, p in st.session_state.clips.items() if Path(p).exists()]
        if clips_ok:
            st.markdown('<div class="sec-kicker">VIDEO CLIPS</div>', unsafe_allow_html=True)
            for i, (_, p) in enumerate(clips_ok):
                with open(p, "rb") as f:
                    st.download_button(f"DOWNLOAD {Path(p).name}", f, file_name=Path(p).name, mime="video/mp4", key=f"dl_{i}")
        else:
            st.info("No clips generated yet.")

        st.markdown('<div class="sec-kicker">DOCUMENTS &amp; DATA</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            if st.session_state.notes_text:
                st.download_button("NOTES (.MD)", st.session_state.notes_text, file_name="video_notes.md", mime="text/markdown", use_container_width=True)
            else:
                st.caption("No notes generated yet.")
        with e2:
            if st.session_state.history:
                qa_md = "\n\n---\n\n".join(f"### Q: {h['query']}\n\n{h['answer']}" for h in st.session_state.history)
                st.download_button("Q&A LOG (.MD)", qa_md, file_name="video_qa_history.md", mime="text/markdown", use_container_width=True)
            else:
                st.caption("No Q&A history yet.")
        with e3:
            all_chunks = get_all_chunks()
            if all_chunks:
                st.download_button("INDEX (.JSON)", json.dumps(all_chunks, indent=2), file_name="video_index.json", mime="application/json", use_container_width=True)
            else:
                st.caption("No indexed chunks yet.")


if __name__ == "__main__":
    main()
