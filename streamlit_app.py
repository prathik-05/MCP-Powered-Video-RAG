"""Video Intelligence — Ragie-free Hybrid Video RAG & MCP Platform (Raycast Midnight UI)."""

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
    page_title="Video Intelligence — MCP RAG",
    page_icon="◆",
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
# DESIGN SYSTEM — Raycast Midnight Command Center (#040506 / #ff6363 / #e6e6e6)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --void:      #040506;
  --ink:       #07080a;
  --obsidian:  #111214;
  --graphite:  #1b1c1e;
  --smoke:     #6a6b6c;
  --ash:       #9c9c9d;
  --mist:      #e6e6e6;
  --iron:      #454647;
  --slate:     #2f3031;
  --border:    #363739;
  --white:     #ffffff;
  --coral:     #ff6363;
  --ember:     #452324;
  --sky:       #63a1ff;
  --cobalt:    #143ca3;
  --green:     #59d499;
  --sans:      'Inter', ui-sans-serif, system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif;
  --mono:      'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
  --key:       inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 0 0 1px rgba(255, 255, 255, 0.11), inset 0 -1px 0 rgba(0, 0, 0, 0.28);
  --key-soft:  inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 0 0 1px rgba(54, 55, 57, 0.9);
  --ease:      cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(5px); }
  to   { opacity: 1; transform: translateY(0); }
}

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
  background-color: var(--void) !important;
  color: var(--white) !important;
  font-family: var(--sans) !important;
  font-feature-settings: 'calt', 'kern', 'liga', 'ss03';
  -webkit-font-smoothing: antialiased;
}
.main .block-container {
  max-width: 1200px !important;
  padding: 24px clamp(16px, 3vw, 40px) 64px !important;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: var(--slate); border-radius: 9999px; }

/* Protect Material icons */
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
[data-testid="stSidebarCollapseButton"] { display: none !important; }

/* Query highlight */
mark.qhl {
  background: rgba(255, 99, 99, 0.18);
  color: var(--white);
  border-radius: 4px;
  padding: 0 3px;
}

/* Floating Glass Top Hero (one atmospheric moment, austere surface below) */
.rc-hero {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 28px 32px 24px;
  margin-bottom: 24px;
  background:
    radial-gradient(62% 110% at 72% 10%, rgba(20, 60, 163, 0.42) 0%, rgba(2, 25, 59, 0.16) 55%, transparent 100%),
    radial-gradient(45% 90% at 92% 85%, rgba(255, 99, 99, 0.24) 0%, rgba(69, 35, 36, 0.18) 50%, transparent 100%),
    var(--ink);
  box-shadow: var(--key);
  animation: fadeIn 320ms var(--ease);
}
.rc-hero-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 18px;
}
.rc-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font: 500 13px/1 var(--sans);
  letter-spacing: 0.008em;
  color: var(--white);
}
.rc-diamond {
  width: 10px;
  height: 10px;
  background: var(--coral);
  transform: rotate(45deg);
  border-radius: 2px;
  display: inline-block;
  flex-shrink: 0;
}
.rc-ai-badge {
  font: 500 10px/1 var(--mono);
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--white);
  background: var(--ember);
  border: 1px solid rgba(255, 99, 99, 0.35);
  border-radius: 6px;
  padding: 4px 8px;
}
.rc-hero h1 {
  font: 400 clamp(30px, 4.4vw, 52px)/1.12 var(--sans) !important;
  letter-spacing: 0.004em !important;
  color: var(--white) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.rc-meta-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-top: 16px;
  font: 400 12px/1.2 var(--mono);
  letter-spacing: 0.017em;
  color: var(--ash);
}
.rc-meta-strip b { color: var(--white); font-weight: 500; }
.rc-pipe { color: var(--slate); }

/* Sidebar (Command Palette Rail) */
section[data-testid="stSidebar"] {
  background: var(--ink) !important;
  border-right: 1px solid var(--graphite) !important;
}
section[data-testid="stSidebar"] > div { padding: 20px 16px !important; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 14px !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span:not([data-testid="stIconMaterial"]) {
  font-family: var(--sans) !important;
}
.sb-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 4px 14px;
  border-bottom: 1px solid var(--graphite);
}
.sb-title { font: 500 14px/1.2 var(--sans); color: var(--white); }
.sb-sub { font: 400 10px/1 var(--mono); color: var(--smoke); letter-spacing: 0.05em; text-transform: uppercase; margin-top: 3px; }
.sb-eyebrow {
  font: 500 10px/1.4 var(--mono);
  letter-spacing: 0.073em;
  text-transform: uppercase;
  color: var(--smoke);
  padding: 10px 4px 6px;
  margin-bottom: 2px;
  display: block;
}

/* Sidebar Navigation */
section[data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 4px !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
  padding: 8px 10px !important;
  border-radius: 8px !important;
  margin: 0 !important;
  font: 500 13px/1.2 var(--sans) !important;
  color: var(--ash) !important;
  border: 1px solid transparent !important;
  transition: background-color 160ms var(--ease), color 160ms var(--ease) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
  background: var(--obsidian) !important;
  color: var(--white) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
  background: var(--graphite) !important;
  color: var(--white) !important;
  box-shadow: var(--key-soft) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p {
  color: var(--white) !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"]),
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > span:not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"]) {
  display: none !important;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
  gap: 0 !important;
}

/* Backend status card (key-shadow) */
.rc-status {
  background: var(--obsidian);
  border-radius: 12px;
  padding: 12px;
  box-shadow: var(--key-soft);
}
.rc-stat-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 5px 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}
.rc-stat-row:last-child { border-bottom: none; }
.rc-sk { font: 400 10px/1.2 var(--mono); color: var(--smoke); text-transform: uppercase; letter-spacing: 0.05em; }
.rc-sv { font: 400 11px/1.2 var(--mono); color: var(--ash); text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Section titles */
.rc-sec-title {
  font: 500 24px/1.15 var(--sans);
  color: var(--white);
  margin: 0 0 16px;
}
.rc-eyebrow {
  font: 500 11px/1 var(--mono);
  letter-spacing: 0.073em;
  text-transform: uppercase;
  color: var(--smoke);
  margin: 20px 0 8px;
}

/* Inset Inputs (Raycast well style) */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, 0.05) !important;
  border: 1px solid var(--slate) !important;
  border-radius: 8px !important;
  color: var(--white) !important;
  font: 400 14px/1.4 var(--sans) !important;
  transition: border-color 160ms var(--ease), background-color 160ms var(--ease) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--ash) !important;
  background: rgba(255, 255, 255, 0.07) !important;
}
.stTextInput input::placeholder { color: var(--smoke) !important; }

/* Buttons — Mist #e6e6e6 filled primary (Raycast signature) + Slate ghost secondary */
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  background: var(--obsidian) !important;
  border: 1px solid var(--slate) !important;
  border-radius: 8px !important;
  color: var(--mist) !important;
  font: 500 13px/1 var(--sans) !important;
  letter-spacing: 0.008em !important;
  padding: 10px 14px !important;
  min-height: 40px !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
  transition: background-color 160ms var(--ease), border-color 160ms var(--ease), color 160ms var(--ease) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
  background: var(--graphite) !important;
  border-color: var(--iron) !important;
  color: var(--white) !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"] {
  background: var(--mist) !important;
  border: 1px solid var(--mist) !important;
  color: var(--iron) !important;
  box-shadow: 0 7px 3px rgba(0, 0, 0, 0.03), 0 4px 4px rgba(0, 0, 0, 0.25) !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p {
  color: #1b1c1e !important;
  font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: var(--white) !important;
  border-color: var(--white) !important;
}

/* Version-proof circular + Upload Dropzone (key-shadow card) */
[data-testid="stFileUploaderDropzone"] {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  text-align: center !important;
  gap: 16px !important;
  height: auto !important;
  min-height: 208px !important;
  max-height: none !important;
  overflow: visible !important;
  background: var(--ink) !important;
  border: none !important;
  border-radius: 16px !important;
  box-shadow: var(--key) !important;
  padding: 32px 24px !important;
  transition: background-color 200ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  background: var(--obsidian) !important;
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
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
  font: 500 15px/1.2 var(--sans) !important;
  color: var(--white) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child,
[data-testid="stFileUploaderDropzoneInstructions"] small {
  font: 400 11px/1.3 var(--mono) !important;
  color: var(--smoke) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
}
[data-testid="stFileUploaderDropzone"] button {
  position: relative !important;
  width: 68px !important;
  height: 68px !important;
  min-width: 68px !important;
  min-height: 68px !important;
  padding: 0 !important;
  margin: 0 !important;
  border-radius: 99999px !important;
  background: var(--obsidian) !important;
  border: 1px solid var(--slate) !important;
  box-shadow: var(--key-soft) !important;
  font-size: 0 !important;
  line-height: 0 !important;
  overflow: hidden !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: transform 200ms var(--ease), background-color 200ms var(--ease), border-color 200ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"] button > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] button::after {
  content: '+';
  position: absolute !important;
  inset: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font: 300 28px/1 var(--sans);
  color: var(--mist);
}
[data-testid="stFileUploaderDropzone"] button:hover {
  background: var(--ember) !important;
  border-color: var(--coral) !important;
  transform: scale(1.05) !important;
}

/* Key-Shadow Cards, File Rows & Badges */
.rc-file-row {
  background: var(--ink);
  border-radius: 10px;
  box-shadow: var(--key-soft);
  height: 40px;
  padding: 0 14px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
div[data-testid="stMarkdownContainer"]:has(.rc-file-row),
div[data-testid="stMarkdown"]:has(.rc-file-row),
div[data-testid="stElementContainer"]:has(.rc-file-row) {
  margin-bottom: 0 !important;
  padding-bottom: 0 !important;
  line-height: 1 !important;
}
.rc-fname {
  font: 500 13px/1 var(--sans);
  color: var(--white);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.rc-badge {
  font: 400 10px/1 var(--mono);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  background: var(--graphite);
  color: var(--ash);
  border-radius: 6px;
  padding: 4px 7px;
  white-space: nowrap;
}
.rc-badge.coral { background: var(--ember); color: var(--coral); }
.rc-badge.ok    { background: rgba(89, 212, 153, 0.12); color: var(--green); }

.rc-card {
  background: var(--ink);
  border-radius: 16px;
  box-shadow: var(--key-soft);
  padding: 18px 20px;
  margin-bottom: 12px;
  animation: fadeIn 260ms var(--ease);
}
.rc-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding-bottom: 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--graphite);
}
.rc-seg-meta {
  font: 400 11px/1 var(--mono);
  color: var(--smoke);
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}
.rc-seg-meta b { color: var(--mist); font-weight: 500; }
.rc-body { font: 400 14px/1.6 var(--sans); color: var(--mist); margin: 0; }
.rc-bar { height: 3px; background: var(--graphite); border-radius: 9999px; overflow: hidden; margin-top: 12px; }
.rc-bar-fill { height: 100%; background: var(--coral); border-radius: 9999px; }

.rc-answer-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: var(--ember);
  border: 1px solid rgba(255, 99, 99, 0.30);
  border-radius: 10px;
  padding: 10px 16px;
  margin: 16px 0 8px;
}
.rc-answer-head span:first-child { font: 500 12px/1 var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--white); }

/* KPI Strip */
.rc-kpis {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.rc-kpi {
  background: var(--ink);
  border-radius: 16px;
  box-shadow: var(--key);
  padding: 18px 20px;
}
.rc-kpi-k { font: 500 10px/1 var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--smoke); margin-bottom: 10px; }
.rc-kpi-v { font: 500 28px/1.1 var(--sans); color: var(--white); font-variant-numeric: tabular-nums; }

/* Timeline */
.tl-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  font: 400 11px/1 var(--mono);
  color: var(--smoke);
  margin: 8px 0 16px;
}
.tl-track { position: relative; flex: 1; height: 4px; background: var(--graphite); border-radius: 9999px; }
.tl-dot { position: absolute; top: -3px; width: 10px; height: 10px; border-radius: 50%; background: var(--coral); transform: translateX(-50%); }

[data-testid="stExpander"] {
  background: var(--ink) !important;
  border: 1px solid var(--graphite) !important;
  border-radius: 12px !important;
  margin-top: 12px !important;
}
.stAlert {
  background: var(--obsidian) !important;
  border: 1px solid var(--graphite) !important;
  border-radius: 12px !important;
  color: var(--mist) !important;
}
@media (max-width: 640px) {
  .main .block-container { padding: 14px 14px 40px !important; }
  .rc-hero { padding: 20px 18px; }
  .rc-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .rc-pipe { display: none; }
  .rc-meta-strip { gap: 6px 14px; }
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
            '<div class="sb-brand">'
            '<span class="rc-diamond"></span>'
            '<div><div class="sb-title">Video RAG</div><div class="sb-sub">MCP · v0.2</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sb-eyebrow">Commands</div>', unsafe_allow_html=True)
        page = st.radio("NAVIGATION", ["Library", "Index", "Search", "Exports"], label_visibility="collapsed")

        st.markdown('<div class="sb-eyebrow">Runtime</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="rc-status">'
            f'<div class="rc-stat-row"><span class="rc-sk">Video</span><span class="rc-sv">{_esc(status["video"])}</span></div>'
            f'<div class="rc-stat-row"><span class="rc-sk">Embed</span><span class="rc-sv">{_esc(status["embeddings"])}</span></div>'
            f'<div class="rc-stat-row"><span class="rc-sk">LLM</span><span class="rc-sv">{_esc(status["llm"])}</span></div>'
            f'<div class="rc-stat-row"><span class="rc-sk">Index</span><span class="rc-sv">{_esc(health["embed_model"])}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="rc-hero">'
        f'<div class="rc-hero-top">'
        f'<span class="rc-brand"><span class="rc-diamond"></span>Video Intelligence</span>'
        f'<span class="rc-ai-badge">MCP · Hybrid RAG</span>'
        f'</div>'
        f'<h1>Search every frame.</h1>'
        f'<div class="rc-meta-strip">'
        f'<span><b>{len(local_videos)}</b> local mp4</span><span class="rc-pipe">|</span>'
        f'<span><b>{health["total_docs"]}</b> indexed</span><span class="rc-pipe">|</span>'
        f'<span><b>{health["total_chunks"]}</b> chunks</span><span class="rc-pipe">|</span>'
        f'<span>{"Hybrid RRF" if health["has_vectors"] else "BM25 lexical"}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if status["has_any_key"] == "False":
        st.info("No API key set. YouTube captions index & search via BM25 with zero keys; add GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for MP4 analysis, dense embeddings, and AI answers.")

    # ── Library ────────────────────────────────────────────────────────────────
    if page == "Library":
        st.markdown('<div class="rc-sec-title">Library</div>', unsafe_allow_html=True)

        st.markdown('<div class="rc-eyebrow">YouTube import</div>', unsafe_allow_html=True)
        y1, y2, y3 = st.columns([3, 1.3, 1.3], vertical_alignment="center")
        with y1:
            yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
        with y2:
            idx_yt = st.button("Index captions", type="primary", use_container_width=True)
        with y3:
            dl_yt = st.button("Download MP4", use_container_width=True)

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

        st.markdown('<div class="rc-eyebrow">Upload local MP4</div>', unsafe_allow_html=True)
        uploads = st.file_uploader("Upload MP4", type=["mp4"], accept_multiple_files=True, key="vid_up", label_visibility="collapsed")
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
            st.markdown('<div class="rc-eyebrow">Local files</div>', unsafe_allow_html=True)
            for vid in local_videos:
                mb = vid.stat().st_size / (1024 * 1024)
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="rc-file-row">'
                        f'<span class="rc-fname">{_esc(vid.name)}</span>'
                        f'<span class="rc-badge">{mb:.1f} MB</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("Delete", key=f"del_vid_{vid.name}", use_container_width=True):
                        safe_resolve_child(VIDEOS_DIR, vid.name).unlink(missing_ok=True)
                        st.rerun()

    # ── Index ──────────────────────────────────────────────────────────────────
    elif page == "Index":
        st.markdown('<div class="rc-sec-title">Index</div>', unsafe_allow_html=True)
        vec_label = f"{health['embed_dim']}d" if health["has_vectors"] else "BM25"
        st.markdown(
            f'<div class="rc-kpis">'
            f'<div class="rc-kpi"><div class="rc-kpi-k">Indexed videos</div><div class="rc-kpi-v">{health["total_docs"]}</div></div>'
            f'<div class="rc-kpi"><div class="rc-kpi-k">Total chunks</div><div class="rc-kpi-v">{health["total_chunks"]}</div></div>'
            f'<div class="rc-kpi"><div class="rc-kpi-k">Vector space</div><div class="rc-kpi-v">{_esc(vec_label)}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        names = [v.name for v in local_videos]
        selected = st.multiselect("Select local MP4 files to index", names, default=names)
        replace_all = st.checkbox("Replace existing index before indexing", value=False)

        b1, b2 = st.columns([2, 1], vertical_alignment="center")
        with b1:
            run_idx = st.button("Start indexing", type="primary", use_container_width=True)
        with b2:
            reembed_btn = st.button("Re-embed index", use_container_width=True, disabled=health["total_chunks"] == 0)

        if run_idx:
            if not selected:
                st.warning("Select at least one MP4 file (or import a YouTube URL in Library).")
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
            st.markdown('<div class="rc-eyebrow">Indexed documents</div>', unsafe_allow_html=True)
            for doc in indexed_docs:
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="rc-file-row">'
                        f'<span class="rc-fname">{_esc(doc["document_name"])}</span>'
                        f'<span class="rc-badge ok">{doc["chunks"]} chunks · {format_timestamp(doc["duration"])}</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("Remove", key=f"rm_{doc['document_name']}", use_container_width=True):
                        delete_document(doc["document_name"])
                        st.rerun()

    # ── Search ─────────────────────────────────────────────────────────────────
    elif page == "Search":
        st.markdown('<div class="rc-sec-title">Search</div>', unsafe_allow_html=True)
        doc_names = [d["document_name"] for d in indexed_docs]
        if not doc_names:
            st.warning("No videos indexed yet. Import a YouTube URL in Library or index MP4s in Index.")
            return

        doc_filter = st.multiselect("Filter videos", doc_names, default=doc_names)
        with st.expander("Retrieval settings", expanded=False):
            r1, r2, r3 = st.columns(3)
            with r1:
                mode = st.selectbox("Mode", ["hybrid", "semantic", "lexical"], index=0)
            with r2:
                top_k = st.slider("Top K", 3, 20, DEFAULT_TOP_K, 1)
            with r3:
                min_score = st.slider("Min score", 0.0, 0.8, DEFAULT_MIN_SCORE, 0.05)

        q1, q2 = st.columns([4, 1.2], vertical_alignment="center")
        with q1:
            query = st.text_input("Question", placeholder="Ask anything across your indexed videos...", label_visibility="collapsed")
        with q2:
            ask = st.button("Ask", type="primary", use_container_width=True)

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
                f'<div class="rc-answer-head">'
                f'<span>Answer</span>'
                f'<span class="rc-badge coral">{_esc(st.session_state.answer_provider)}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(st.session_state.answer)

        if st.session_state.results:
            st.markdown('<div class="rc-eyebrow">Matching segments</div>', unsafe_allow_html=True)
            render_timeline(st.session_state.results)
            for i, r in enumerate(st.session_state.results):
                ts = f"{format_timestamp(r['start_time'])}–{format_timestamp(r['end_time'])}"
                score_pct = min(max(r["score"] * 100, 0), 100)
                badge_cls = "coral" if r.get("match_type") == "hybrid" else ""
                body_html = highlight_terms_html(r["text"], st.session_state.last_query)
                c1, c2 = st.columns([4, 1], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="rc-card">'
                        f'<div class="rc-card-head">'
                        f'<span class="rc-fname">{_esc(r["document_name"])}</span>'
                        f'<span class="rc-badge {badge_cls}">{_esc(r.get("match_type", "lexical"))} · {score_pct:.0f}%</span>'
                        f'</div>'
                        f'<div class="rc-seg-meta"><span>Timestamp <b>{ts}</b></span><span>{_esc(r.get("provider", ""))}</span></div>'
                        f'<p class="rc-body">{body_html}</p>'
                        f'<div class="rc-bar"><div class="rc-bar-fill" style="width:{score_pct:.1f}%"></div></div>'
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
                        if st.button("Cut clip", key=f"clip_{i}", use_container_width=True):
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
                            st.link_button("Open at ts", f"{safe_url}{sep}t={int(r['start_time'])}s", use_container_width=True)
                if f"clip_{i}" in st.session_state.clips and Path(st.session_state.clips[f"clip_{i}"]).exists():
                    st.video(st.session_state.clips[f"clip_{i}"])

        st.markdown('<div class="rc-eyebrow">Structured notes</div>', unsafe_allow_html=True)
        n1, n2 = st.columns([4, 1.2], vertical_alignment="center")
        with n1:
            topic = st.text_input("Notes topic", placeholder="Topic for structured study notes...", label_visibility="collapsed")
        with n2:
            gen_btn = st.button("Generate notes", use_container_width=True)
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
            with st.expander("Conversation history", expanded=False):
                if st.button("Clear history"):
                    st.session_state.history = []
                    st.session_state.results = []
                    st.session_state.answer = ""
                    st.rerun()
                for h in reversed(st.session_state.history[-6:]):
                    st.markdown(f"**Q:** {h['query']}\n\n{h['answer'][:400]}")
                    st.markdown("---")

    # ── Exports ────────────────────────────────────────────────────────────────
    elif page == "Exports":
        st.markdown('<div class="rc-sec-title">Exports</div>', unsafe_allow_html=True)

        clips_ok = [(k, p) for k, p in st.session_state.clips.items() if Path(p).exists()]
        if clips_ok:
            st.markdown('<div class="rc-eyebrow">Video clips</div>', unsafe_allow_html=True)
            for i, (_, p) in enumerate(clips_ok):
                with open(p, "rb") as f:
                    st.download_button(f"Download {Path(p).name}", f, file_name=Path(p).name, mime="video/mp4", key=f"dl_{i}")
        else:
            st.info("No clips generated yet.")

        st.markdown('<div class="rc-eyebrow">Documents &amp; data</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            if st.session_state.notes_text:
                st.download_button("Notes (.md)", st.session_state.notes_text, file_name="video_notes.md", mime="text/markdown", use_container_width=True)
            else:
                st.caption("No notes generated yet.")
        with e2:
            if st.session_state.history:
                qa_md = "\n\n---\n\n".join(f"### Q: {h['query']}\n\n{h['answer']}" for h in st.session_state.history)
                st.download_button("Q&A log (.md)", qa_md, file_name="video_qa_history.md", mime="text/markdown", use_container_width=True)
            else:
                st.caption("No Q&A history yet.")
        with e3:
            all_chunks = get_all_chunks()
            if all_chunks:
                st.download_button("Index (.json)", json.dumps(all_chunks, indent=2), file_name="video_index.json", mime="application/json", use_container_width=True)
            else:
                st.caption("No indexed chunks yet.")


if __name__ == "__main__":
    main()
