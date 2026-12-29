"""Video Intelligence — Single-workspace Ragie-free Hybrid Video RAG & MCP Platform (Raycast Midnight UI)."""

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
    ingest_video,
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
    initial_sidebar_state="collapsed",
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
    ("pending_files", []),   # newly uploaded MP4s waiting for "Index now" vs "Add more"
    ("show_uploader", True), # keeps uploader visible when adding more videos
    ("up_key", 0),           # increments after upload save so uploader resets cleanly
    ("active_view", "add"),  # "add" | "search"
    ("auto_routed", False),
    ("last_notice", ""),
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


def _index_files(file_names: list[str]) -> tuple[list[dict], list[tuple[str, str]]]:
    ok, bad = [], []
    prog = st.progress(0, text="Preparing video indexing...")
    total = max(len(file_names), 1)
    for idx, fname in enumerate(file_names):
        prog.progress(idx / total, text=f"Indexing {fname} ({idx + 1}/{len(file_names)})...")
        try:
            target = safe_resolve_child(VIDEOS_DIR, fname)
            info = ingest_video(target, document_name=target.name)
            ok.append(info)
        except Exception as e:
            bad.append((fname, str(e)))
    prog.progress(1.0, text="Indexing complete.")
    return ok, bad


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Raycast Midnight Command Center (No Sidebar!)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --void:     #040506;
  --ink:      #07080a;
  --obsidian: #111214;
  --graphite: #1b1c1e;
  --smoke:    #6a6b6c;
  --ash:      #9c9c9d;
  --mist:     #e6e6e6;
  --iron:     #454647;
  --slate:    #2f3031;
  --white:    #ffffff;
  --coral:    #ff6363;
  --ember:    #452324;
  --green:    #59d499;
  --sans:     'Inter', ui-sans-serif, system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif;
  --mono:     'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;
  --key:      inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 0 0 1px rgba(255, 255, 255, 0.11), inset 0 -1px 0 rgba(0, 0, 0, 0.28);
  --key-soft: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 0 0 1px rgba(54, 55, 57, 0.9);
  --ease:     cubic-bezier(0.22, 1, 0.36, 1);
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
  max-width: 1120px !important;
  padding: 20px clamp(16px, 3vw, 36px) 56px !important;
  margin: 0 auto !important;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: var(--slate); border-radius: 9999px; }

/* Completely remove sidebar & toggle chrome */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"],
#MainMenu, footer, .stDeployButton,
[data-testid="stAppDeployButton"],
.viewerBadge_container__1QSob { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; min-height: 0 !important; }

/* Protect Material icons inside expanders/widgets */
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}

/* Query highlight */
mark.qhl {
  background: rgba(255, 99, 99, 0.22);
  color: var(--white);
  border-radius: 4px;
  padding: 1px 4px;
}

/* Floating Glass Top Nav + Atmospheric Hero */
.rc-hero {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 24px 28px 22px;
  margin-bottom: 18px;
  background:
    radial-gradient(60% 115% at 75% 8%, rgba(20, 60, 163, 0.42) 0%, rgba(2, 25, 59, 0.14) 55%, transparent 100%),
    radial-gradient(45% 95% at 92% 88%, rgba(255, 99, 99, 0.25) 0%, rgba(69, 35, 36, 0.16) 52%, transparent 100%),
    var(--ink);
  box-shadow: var(--key);
  animation: fadeIn 300ms var(--ease);
}
.rc-hero-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 16px;
}
.rc-brand {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  font: 500 13px/1 var(--sans);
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
  padding: 5px 8px;
}
.rc-hero h1 {
  font: 400 clamp(28px, 4.2vw, 48px)/1.12 var(--sans) !important;
  letter-spacing: 0.004em !important;
  color: var(--white) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.rc-meta-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  margin-top: 14px;
  font: 400 12px/1.2 var(--mono);
  color: var(--ash);
}
.rc-meta-strip b { color: var(--white); font-weight: 500; }
.rc-pipe { color: var(--slate); }

/* Eyebrows & Titles */
.rc-eyebrow {
  font: 500 11px/1.3 var(--mono);
  letter-spacing: 0.073em;
  text-transform: uppercase;
  color: var(--smoke);
  margin: 18px 0 8px;
}
.rc-sec-title {
  font: 500 18px/1.2 var(--sans);
  color: var(--white);
  margin: 4px 0 10px;
}

/* Inset Inputs */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, 0.05) !important;
  border: 1px solid var(--slate) !important;
  border-radius: 8px !important;
  color: var(--white) !important;
  font: 400 14px/1.4 var(--sans) !important;
  min-height: 40px !important;
  transition: border-color 160ms var(--ease), background-color 160ms var(--ease) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--ash) !important;
  background: rgba(255, 255, 255, 0.07) !important;
}
.stTextInput input::placeholder { color: var(--smoke) !important; }

/* Buttons — Mist #e6e6e6 neutral primary (Raycast signature) + Slate ghost secondary */
.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  background: var(--obsidian) !important;
  border: 1px solid var(--slate) !important;
  border-radius: 8px !important;
  color: var(--mist) !important;
  font: 500 13px/1 var(--sans) !important;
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
  color: #1b1c1e !important;
  box-shadow: 0 4px 10px rgba(0, 0, 0, 0.30) !important;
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

/* Circular + Upload Dropzone (version-proof across Streamlit 1.35+ / Cloud latest) */
[data-testid="stFileUploaderDropzone"] {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  text-align: center !important;
  gap: 14px !important;
  height: auto !important;
  min-height: 196px !important;
  max-height: none !important;
  overflow: visible !important;
  background: var(--ink) !important;
  border: none !important;
  border-radius: 16px !important;
  box-shadow: var(--key) !important;
  padding: 28px 24px !important;
  transition: background-color 200ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"]:hover { background: var(--obsidian) !important; }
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
  gap: 5px !important;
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

/* Pending-upload prompt card (tactile warm tint) */
.rc-prompt {
  background: var(--ember);
  border: 1px solid rgba(255, 99, 99, 0.30);
  border-radius: 14px;
  padding: 14px 18px;
  margin: 12px 0 10px;
  animation: fadeIn 260ms var(--ease);
}
.rc-prompt-title {
  font: 500 14px/1.3 var(--sans);
  color: var(--white);
  margin: 0 0 4px;
}
.rc-prompt-sub {
  font: 400 12px/1.4 var(--mono);
  color: var(--mist);
  margin: 0;
}

/* Rows & Cards (zero vertical stagger) */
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
  flex-shrink: 0;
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
.rc-body { font: 400 14px/1.62 var(--sans); color: var(--mist); margin: 0; }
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
  margin: 14px 0 8px;
}
.rc-answer-head span:first-child { font: 500 11px/1 var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--white); }

/* Timeline */
.tl-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  font: 400 11px/1 var(--mono);
  color: var(--smoke);
  margin: 6px 0 14px;
}
.tl-track { position: relative; flex: 1; height: 4px; background: var(--graphite); border-radius: 9999px; }
.tl-dot { position: absolute; top: -3px; width: 10px; height: 10px; border-radius: 50%; background: var(--coral); transform: translateX(-50%); }

/* Runtime Footer Strip (Raycast signature monospace pipe strip) */
.rc-footer {
  margin-top: 36px;
  padding-top: 16px;
  border-top: 1px solid var(--graphite);
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 6px 12px;
  font: 400 11px/1.4 var(--mono);
  color: var(--smoke);
  text-align: center;
}
.rc-footer b { color: var(--ash); font-weight: 500; }

/* Divider & Expander */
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
  .rc-pipe { display: none; }
  .rc-meta-strip { gap: 6px 14px; }
}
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
    indexed_names = {d["document_name"] for d in indexed_docs}
    local_videos = sorted(Path(VIDEOS_DIR).glob("*.mp4"), key=lambda p: p.name.lower())
    unindexed_local = [v.name for v in local_videos if v.name not in indexed_names]

    # Auto-route to Search once on initial load if videos are already indexed
    if not st.session_state.auto_routed:
        st.session_state.auto_routed = True
        if indexed_docs and not st.session_state.pending_files:
            st.session_state.active_view = "search"

    # ── Atmospheric Hero + Inline Command Switcher (NO sidebar!) ──────────────
    st.markdown(
        f'<div class="rc-hero">'
        f'<div class="rc-hero-top">'
        f'<span class="rc-brand"><span class="rc-diamond"></span>Video Intelligence</span>'
        f'<span class="rc-ai-badge">MCP · Hybrid RAG</span>'
        f'</div>'
        f'<h1>Search every frame.</h1>'
        f'<div class="rc-meta-strip">'
        f'<span><b>{len(local_videos)}</b> local</span><span class="rc-pipe">|</span>'
        f'<span><b>{health["total_docs"]}</b> indexed</span><span class="rc-pipe">|</span>'
        f'<span><b>{health["total_chunks"]}</b> chunks</span><span class="rc-pipe">|</span>'
        f'<span>{"Hybrid RRF" if health["has_vectors"] else "BM25 lexical"}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Floating top pill bar (only 2 clean modes: Add videos | Search & ask)
    nav1, nav2, nav_spacer = st.columns([1.2, 1.3, 4], vertical_alignment="center")
    with nav1:
        if st.button(
            f"Add videos ({len(local_videos)})" if local_videos else "Add videos",
            type="primary" if st.session_state.active_view == "add" else "secondary",
            use_container_width=True,
            key="nav_add",
        ):
            st.session_state.active_view = "add"
            st.session_state.show_uploader = True
            st.rerun()
    with nav2:
        if st.button(
            f"Ask & search ({health['total_docs']})" if health["total_docs"] else "Ask & search",
            type="primary" if st.session_state.active_view == "search" else "secondary",
            use_container_width=True,
            disabled=health["total_docs"] == 0,
            key="nav_search",
        ):
            st.session_state.active_view = "search"
            st.rerun()

    if st.session_state.last_notice:
        st.success(st.session_state.last_notice)
        st.session_state.last_notice = ""

    if status["has_any_key"] == "False":
        st.info("No API key set. YouTube URLs with captions index & search with zero keys; add GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for MP4 video analysis and AI answers.")

    # ══════════════════════════════════════════════════════════════════════════
    # VIEW 1: ADD & INDEX (Guided flow — never leaves user stuck!)
    # ══════════════════════════════════════════════════════════════════════════
    if st.session_state.active_view == "add" or health["total_docs"] == 0:
        st.markdown('<div class="rc-eyebrow">Option 1 · Paste a YouTube URL (instant captions)</div>', unsafe_allow_html=True)
        y1, y2, y3 = st.columns([3, 1.3, 1.3], vertical_alignment="center")
        with y1:
            yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
        with y2:
            idx_yt = st.button("Index & ask →", type="primary", use_container_width=True, key="yt_idx")
        with y3:
            dl_yt = st.button("Save MP4", use_container_width=True, key="yt_dl")

        if idx_yt:
            if not yt_url.strip():
                st.warning("Paste a YouTube URL first.")
            else:
                try:
                    with st.spinner("Fetching timestamped captions and indexing..."):
                        info = ingest_youtube_url(yt_url.strip())
                    st.session_state.last_notice = f"Indexed {info['document_name']} ({info['chunks']} chunks · {info['embeddings']}). Ask a question below."
                    st.session_state.active_view = "search"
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
                    saved_name = Path(out_path).name
                    if saved_name not in st.session_state.pending_files:
                        st.session_state.pending_files.append(saved_name)
                    st.session_state.show_uploader = False
                    st.rerun()
                except Exception as e:
                    st.error(f"Download failed: {e}")

        # Smart upload step: if files are pending, ASK whether to proceed or add more!
        if st.session_state.pending_files:
            pending_clean = [n for n in st.session_state.pending_files if (Path(VIDEOS_DIR) / n).exists()]
            st.session_state.pending_files = pending_clean
            if pending_clean:
                label_list = ", ".join(_esc(n) for n in pending_clean)
                n_cnt = len(pending_clean)
                st.markdown(
                    f'<div class="rc-prompt">'
                    f'<p class="rc-prompt-title">{n_cnt} video{"s" if n_cnt > 1 else ""} ready to index</p>'
                    f'<p class="rc-prompt-sub">{label_list} — index now to start asking questions, or add more videos first.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                p1, p2, p3 = st.columns([2, 1.4, 1], vertical_alignment="center")
                with p1:
                    if st.button(
                        f"Index {n_cnt} video{'s' if n_cnt > 1 else ''} & continue →",
                        type="primary",
                        use_container_width=True,
                        key="btn_idx_pending",
                    ):
                        ok, bad = _index_files(pending_clean)
                        for fname, err in bad:
                            st.error(f"Failed {fname}: {err}")
                        if ok:
                            st.session_state.pending_files = []
                            st.session_state.show_uploader = True
                            total_new = sum(x["chunks"] for x in ok)
                            st.session_state.last_notice = f"Indexed {len(ok)} video(s) · {total_new} chunks ready for search."
                            st.session_state.active_view = "search"
                            st.rerun()
                with p2:
                    if st.button("Add more videos", use_container_width=True, key="btn_add_more"):
                        st.session_state.show_uploader = True
                        st.rerun()
                with p3:
                    if st.button("Clear queue", use_container_width=True, key="btn_clear_pending"):
                        st.session_state.pending_files = []
                        st.session_state.show_uploader = True
                        st.rerun()

        if st.session_state.show_uploader or not st.session_state.pending_files:
            st.markdown('<div class="rc-eyebrow">Option 2 · Upload MP4 video(s)</div>', unsafe_allow_html=True)
            uploads = st.file_uploader(
                "Upload MP4",
                type=["mp4"],
                accept_multiple_files=True,
                key=f"vid_up_{st.session_state.up_key}",
                label_visibility="collapsed",
            )
            if uploads:
                added = []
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
                    dest.write_bytes(data)
                    if clean_name not in st.session_state.pending_files:
                        st.session_state.pending_files.append(clean_name)
                    added.append(clean_name)
                if added:
                    # Reset uploader key so Streamlit doesn't re-loop the same file
                    st.session_state.up_key += 1
                    st.session_state.show_uploader = False
                    st.rerun()

        # Existing local unindexed videos (quick 1-click index-all or per-file actions)
        remaining = [n for n in unindexed_local if n not in st.session_state.pending_files]
        if remaining:
            st.markdown('<div class="rc-eyebrow">Unindexed local videos</div>', unsafe_allow_html=True)
            if len(remaining) > 1:
                if st.button(f"Index all {len(remaining)} local videos →", type="primary", key="btn_idx_all_local"):
                    ok, bad = _index_files(remaining)
                    for fname, err in bad:
                        st.error(f"Failed {fname}: {err}")
                    if ok:
                        st.session_state.last_notice = f"Indexed {len(ok)} video(s)."
                        st.session_state.active_view = "search"
                        st.rerun()
            for fname in remaining:
                p = Path(VIDEOS_DIR) / fname
                mb = p.stat().st_size / (1024 * 1024)
                c1, c2, c3 = st.columns([4.2, 1.1, 0.9], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="rc-file-row">'
                        f'<span class="rc-fname">{_esc(fname)}</span>'
                        f'<span class="rc-badge">{mb:.1f} MB</span></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button("Index", key=f"idx_one_{fname}", use_container_width=True):
                        ok, bad = _index_files([fname])
                        for fn, err in bad:
                            st.error(f"Failed {fn}: {err}")
                        if ok:
                            st.session_state.last_notice = f"Indexed {fname}."
                            st.session_state.active_view = "search"
                            st.rerun()
                with c3:
                    if st.button("Delete", key=f"del_one_{fname}", use_container_width=True):
                        safe_resolve_child(VIDEOS_DIR, fname).unlink(missing_ok=True)
                        st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    # VIEW 2: UNIFIED SEARCH, Q&A, CLIPS, NOTES & EXPORTS
    # ══════════════════════════════════════════════════════════════════════════
    if indexed_docs and st.session_state.active_view == "search":
        doc_names = [d["document_name"] for d in indexed_docs]

        # Clean Command Bar
        st.markdown('<div class="rc-eyebrow">Ask across your videos</div>', unsafe_allow_html=True)
        q1, q2 = st.columns([4.4, 1.1], vertical_alignment="center")
        with q1:
            query = st.text_input(
                "Ask",
                placeholder="Ask a question, find a moment, or search exact words...",
                label_visibility="collapsed",
                key="search_query",
            )
        with q2:
            ask = st.button("Ask", type="primary", use_container_width=True, key="btn_ask")

        # Compact inline controls (replaces the entire sidebar cleanly!)
        with st.expander("Filters, settings & manage videos", expanded=False):
            s1, s2, s3 = st.columns(3)
            with s1:
                mode = st.selectbox("Retrieval mode", ["hybrid", "semantic", "lexical"], index=0)
            with s2:
                top_k = st.slider("Results (top K)", 3, 20, DEFAULT_TOP_K, 1)
            with s3:
                min_score = st.slider("Min score", 0.0, 0.8, DEFAULT_MIN_SCORE, 0.05)

            doc_filter = (
                st.multiselect("Limit to videos", doc_names, default=doc_names)
                if len(doc_names) > 1
                else doc_names
            )

            m1, m2 = st.columns(2, vertical_alignment="center")
            with m1:
                if st.button("Re-embed all chunks", use_container_width=True, key="btn_reembed"):
                    try:
                        with st.spinner("Recomputing dense embeddings..."):
                            res = reembed_index()
                        st.success(f"Re-embedded {res['chunks']} chunks ({res['embeddings']}).")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Re-embed failed: {e}")
            with m2:
                if st.button("Clear entire index", use_container_width=True, key="btn_clear_all"):
                    clear_index()
                    st.session_state.results = []
                    st.session_state.answer = ""
                    st.session_state.history = []
                    st.session_state.active_view = "add"
                    st.rerun()

            st.markdown('<div class="rc-eyebrow" style="margin-top:12px">Indexed videos</div>', unsafe_allow_html=True)
            for doc in indexed_docs:
                d1, d2 = st.columns([4.5, 1], vertical_alignment="center")
                with d1:
                    st.markdown(
                        f'<div class="rc-file-row">'
                        f'<span class="rc-fname">{_esc(doc["document_name"])}</span>'
                        f'<span class="rc-badge ok">{doc["chunks"]} chunks · {format_timestamp(doc["duration"])}</span></div>',
                        unsafe_allow_html=True,
                    )
                with d2:
                    if st.button("Remove", key=f"rm_idx_{doc['document_name']}", use_container_width=True):
                        delete_document(doc["document_name"])
                        st.session_state.results = []
                        st.session_state.answer = ""
                        if not list_documents():
                            st.session_state.active_view = "add"
                        st.rerun()

        if ask:
            if not query.strip():
                st.warning("Type a question first.")
            else:
                try:
                    with st.spinner("Searching videos and writing answer..."):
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
            st.markdown('<div class="rc-eyebrow">Matching moments</div>', unsafe_allow_html=True)
            render_timeline(st.session_state.results)
            for i, r in enumerate(st.session_state.results):
                ts = f"{format_timestamp(r['start_time'])}–{format_timestamp(r['end_time'])}"
                score_pct = min(max(r["score"] * 100, 0), 100)
                badge_cls = "coral" if r.get("match_type") == "hybrid" else ""
                body_html = highlight_terms_html(r["text"], st.session_state.last_query)
                c1, c2 = st.columns([4.2, 1.1], vertical_alignment="center")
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

        # Notes + Exports inline (never buried in a hidden sidebar page!)
        st.markdown('<div class="rc-eyebrow">Study notes</div>', unsafe_allow_html=True)
        n1, n2 = st.columns([4.4, 1.1], vertical_alignment="center")
        with n1:
            topic = st.text_input("Notes topic", placeholder="Generate structured notes for a topic...", label_visibility="collapsed", key="notes_topic")
        with n2:
            gen_btn = st.button("Generate", use_container_width=True, key="btn_notes")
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

        # Inline Exports bar
        clips_ok = [(k, p) for k, p in st.session_state.clips.items() if Path(p).exists()]
        all_chunks = get_all_chunks()
        if clips_ok or st.session_state.notes_text or st.session_state.history or all_chunks:
            with st.expander("Exports & history", expanded=bool(clips_ok or st.session_state.notes_text)):
                e1, e2, e3 = st.columns(3)
                with e1:
                    if st.session_state.notes_text:
                        st.download_button("Notes (.md)", st.session_state.notes_text, file_name="video_notes.md", mime="text/markdown", use_container_width=True)
                with e2:
                    if st.session_state.history:
                        qa_md = "\n\n---\n\n".join(f"### Q: {h['query']}\n\n{h['answer']}" for h in st.session_state.history)
                        st.download_button("Q&A log (.md)", qa_md, file_name="video_qa_history.md", mime="text/markdown", use_container_width=True)
                with e3:
                    if all_chunks:
                        st.download_button("Index (.json)", json.dumps(all_chunks, indent=2), file_name="video_index.json", mime="application/json", use_container_width=True)
                for i, (_, p) in enumerate(clips_ok):
                    with open(p, "rb") as f:
                        st.download_button(f"Clip · {Path(p).name}", f, file_name=Path(p).name, mime="video/mp4", key=f"dl_{i}")
                if st.session_state.history:
                    if st.button("Clear Q&A history", key="btn_clear_hist"):
                        st.session_state.history = []
                        st.session_state.results = []
                        st.session_state.answer = ""
                        st.rerun()

    # ── Raycast Monospace Runtime Footer (replaces sidebar Runtime card!) ─────
    st.markdown(
        f'<div class="rc-footer">'
        f'<span>Video <b>{_esc(status["video"])}</b></span><span class="rc-pipe">|</span>'
        f'<span>Embed <b>{_esc(status["embeddings"])}</b></span><span class="rc-pipe">|</span>'
        f'<span>LLM <b>{_esc(status["llm"])}</b></span><span class="rc-pipe">|</span>'
        f'<span>Index <b>{_esc(health["embed_model"])}</b></span>'
        f'</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
