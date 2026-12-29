"""ARCHIVE — Ragie-free Hybrid Video RAG & MCP Intelligence Platform."""

from pathlib import Path

import streamlit as st

from config import CHUNKS_DIR, NOTES_DIR, VIDEOS_DIR
from pipeline import (
    answer_question,
    chunk_video,
    clear_index,
    delete_document,
    format_timestamp,
    generate_notes,
    get_provider_status,
    ingest_data,
    ingest_youtube_url,
    list_documents,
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

for k, v in (("results", []), ("answer", ""), ("answer_provider", ""), ("clips", {}), ("history", []), ("notes_text", "")):
    st.session_state.setdefault(k, v)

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
  --em-soft:   rgba(47, 158, 139, 0.14);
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
.pill-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 14px;
}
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
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
  background: var(--surface) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
  background: var(--em-soft) !important;
  border-color: rgba(47, 158, 139, 0.4) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
  color: var(--emerald-2) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child { display: none !important; }

/* Circular Upload Dropzone (version-proof across Streamlit 1.35+ / Cloud latest) */
.stFileUploader label {
  font: 600 10px/1 var(--micro) !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: var(--muted) !important;
  margin-bottom: 8px !important;
}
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
.stTextInput input, .stTextArea textarea,
[data-baseweb="select"] > div {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
  font-family: var(--micro) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--emerald) !important;
}
.stButton > button, .stDownloadButton > button {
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
.stButton > button:hover, .stDownloadButton > button:hover {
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
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 14px;
  animation: fadeIn 300ms var(--ease);
}
.answer-card {
  background: var(--surface);
  border: 1px solid rgba(47, 158, 139, 0.35);
  border-left: 3px solid var(--emerald);
  border-radius: 14px;
  padding: 20px 22px;
  margin: 16px 0;
  animation: fadeIn 300ms var(--ease);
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
.panel-title { font: 500 12px/1 var(--serif); letter-spacing: 0.1em; text-transform: uppercase; color: var(--mist); }
.badge {
  font: 600 9px/1 var(--micro);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  border-radius: 9999px;
  padding: 4px 9px;
  border: 1px solid var(--border);
  color: var(--sand);
  background: rgba(212, 180, 124, 0.10);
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
.seg-body {
  font: 400 14px/1.6 var(--micro);
  color: var(--ink);
  margin: 0;
}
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
  margin-bottom: 20px;
}
.kpi-cell { padding: 16px 18px; border-right: 1px solid var(--border); }
.kpi-cell:last-child { border-right: none; }
.kpi-k { font: 600 9px/1 var(--micro); letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
.kpi-v { font: 500 clamp(22px, 2.2vw, 30px)/1 var(--serif); color: var(--ink); font-variant-numeric: tabular-nums; }
.kpi-v.em { color: var(--emerald-2); }

.stAlert {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  color: var(--ink) !important;
}
@media (max-width: 640px) {
  .main .block-container { padding: 14px 14px 40px !important; }
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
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
        f'<span class="tl-dot" title="{r["document_name"]} {format_timestamp(r["start_time"])}" '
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
    indexed_docs = list_documents()
    local_videos = sorted(Path(VIDEOS_DIR).glob("*.mp4"), key=lambda p: p.name.lower())
    total_chunks = sum(d["chunks"] for d in indexed_docs)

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
            f'<div class="eng-row"><span class="eng-k">VIDEO</span><span class="eng-v">{status["video"]}</span></div>'
            f'<div class="eng-row"><span class="eng-k">EMBED</span><span class="eng-v">{status["embeddings"]}</span></div>'
            f'<div class="eng-row"><span class="eng-k">LLM</span><span class="eng-v">{status["llm"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="masthead">'
        f'<div class="masthead-top"><span class="wordmark">ARCHIVE</span></div>'
        f'<h1>VIDEO <span class="hl">INTELLIGENCE</span></h1>'
        f'<div class="pill-row">'
        f'<span class="spec-pill">LOCAL MP4<b>{len(local_videos)}</b></span>'
        f'<span class="spec-pill">INDEXED<b class="em">{len(indexed_docs)}</b></span>'
        f'<span class="spec-pill">CHUNKS<b>{total_chunks}</b></span>'
        f'<span class="spec-pill">SEARCH<b class="em">BM25 + RRF</b></span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if status["has_any_key"] == "False":
        st.info("No API key set. YouTube URLs with captions still index and search with BM25; add GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for MP4 video analysis, embeddings, and AI answers.")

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
                dest = Path(VIDEOS_DIR) / f.name
                if not dest.exists():
                    dest.write_bytes(f.read())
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
                        f'<div class="panel" style="padding:11px 16px;margin-bottom:0;display:flex;justify-content:space-between;align-items:center">'
                        f'<span class="panel-title" style="text-transform:none;letter-spacing:0">{vid.name}</span>'
                        f'<span class="badge">{mb:.1f} MB</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("DELETE", key=f"del_vid_{vid.name}", use_container_width=True):
                        vid.unlink(missing_ok=True)
                        st.rerun()

    # ── INDEX ──────────────────────────────────────────────────────────────────
    elif page == "INDEX":
        st.markdown('<div class="sec-title">INDEX</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="kpi-strip">'
            f'<div class="kpi-cell"><div class="kpi-k">INDEXED VIDEOS</div><div class="kpi-v em">{len(indexed_docs)}</div></div>'
            f'<div class="kpi-cell"><div class="kpi-k">TOTAL CHUNKS</div><div class="kpi-v">{total_chunks}</div></div>'
            f'<div class="kpi-cell"><div class="kpi-k">ENGINE</div><div class="kpi-v" style="font-size:16px;padding-top:6px">{status["embeddings"].split()[0].upper()}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        names = [v.name for v in local_videos]
        selected = st.multiselect("SELECT LOCAL MP4 FILES TO INDEX", names, default=names)
        replace_all = st.checkbox("Replace existing index before indexing", value=False)

        run_idx = st.button("START INDEXING", type="primary", use_container_width=True)

        if run_idx:
            if not selected:
                st.warning("Select at least one MP4 file (or import a YouTube URL from LIBRARY).")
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

        if indexed_docs:
            st.markdown('<div class="sec-kicker">INDEXED DOCUMENTS</div>', unsafe_allow_html=True)
            for doc in indexed_docs:
                c1, c2 = st.columns([5, 1])
                with c1:
                    st.markdown(
                        f'<div class="panel" style="padding:12px 16px;margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">'
                        f'<span class="panel-title" style="text-transform:none;letter-spacing:0">{doc["document_name"]}</span>'
                        f'<span class="seg-meta" style="margin:0">'
                        f'<span>CHUNKS <b>{doc["chunks"]}</b></span>'
                        f'<span>LENGTH <b>{format_timestamp(doc["duration"])}</b></span>'
                        f'<span>{doc["provider"]}</span>'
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
                        hits = retrieve_data(query.strip(), document_names=doc_filter or None)
                        ans, prov = answer_question(query.strip(), hits, history=st.session_state.history)
                    st.session_state.results = hits
                    st.session_state.answer = ans
                    st.session_state.answer_provider = prov
                    st.session_state.history.append({"query": query.strip(), "answer": ans})
                except Exception as e:
                    st.error(f"Search failed: {e}")

        if st.session_state.answer:
            st.markdown(
                f'<div class="answer-card" style="padding:12px 18px;margin-bottom:8px">'
                f'<div class="panel-head" style="border:none;padding:0;margin:0">'
                f'<span class="panel-title">ANSWER</span>'
                f'<span class="badge hybrid">{st.session_state.answer_provider}</span>'
                f'</div></div>',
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
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(
                        f'<div class="panel" style="margin-bottom:8px">'
                        f'<div class="panel-head">'
                        f'<span class="panel-title" style="text-transform:none;letter-spacing:0">{r["document_name"]}</span>'
                        f'<span class="badge {badge_cls}">{r.get("match_type", "lexical")} · {score_pct:.0f}%</span>'
                        f'</div>'
                        f'<div class="seg-meta"><span>TIMESTAMP <b>{ts}</b></span><span>{r.get("provider", "")}</span></div>'
                        f'<p class="seg-body">{r["text"]}</p>'
                        f'<div class="score-bar"><div class="score-fill" style="width:{score_pct:.1f}%"></div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    has_local = (Path(VIDEOS_DIR) / r["document_name"]).exists()
                    if has_local:
                        if st.button("CUT CLIP", key=f"clip_{i}", use_container_width=True):
                            try:
                                with st.spinner("Cutting clip..."):
                                    cp = chunk_video(r["document_name"], r["start_time"], r["end_time"])
                                st.session_state.clips[f"clip_{i}"] = str(cp)
                            except Exception as e:
                                st.error(f"Clip failed: {e}")
                    elif r.get("source_url"):
                        url = r["source_url"]
                        sep = "&" if "?" in url else "?"
                        st.link_button("OPEN AT TS", f"{url}{sep}t={int(r['start_time'])}s", use_container_width=True)
                if f"clip_{i}" in st.session_state.clips and Path(st.session_state.clips[f"clip_{i}"]).exists():
                    st.video(st.session_state.clips[f"clip_{i}"])

        st.markdown('<div class="sec-kicker">STRUCTURED NOTES</div>', unsafe_allow_html=True)
        n1, n2 = st.columns([4, 1.2])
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

        if st.session_state.notes_text:
            st.markdown('<div class="sec-kicker">NOTES</div>', unsafe_allow_html=True)
            st.download_button("DOWNLOAD NOTES (.MD)", st.session_state.notes_text, file_name="video_notes.md", mime="text/markdown")
        else:
            st.info("No notes generated yet.")


if __name__ == "__main__":
    main()
