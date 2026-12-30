"""Video Intelligence — Apple-grade Ragie-free Hybrid Video RAG & MCP Platform."""

import base64
import html
import json
import time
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
    answer_with_reasoning,
    chunk_video,
    clear_index,
    delete_document,
    extract_thumbnail,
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
from utils.youtube_utils import download_youtube_video, extract_youtube_id

st.set_page_config(
    page_title="Video Intelligence",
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
    ("reasoning", ""),
    ("confidence", ""),
    ("answer_provider", ""),
    ("trace", None),
    ("clips", {}),
    ("history", []),
    ("notes_text", ""),
    ("pending_files", []),
    ("show_uploader", True),
    ("up_key", 0),
    ("last_notice", ""),
    ("filter_mode", "hybrid"),
    ("filter_top_k", DEFAULT_TOP_K),
    ("filter_min_score", 0.0),
    ("filter_docs", None),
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


def _thumb_html(doc_name: str, start_time: float, source_url: str, ts_label: str) -> str:
    """Return crisp 16:9 thumbnail HTML (local ffmpeg frame, YouTube thumb, or styled poster)."""
    img_src = None
    if source_url:
        yt_id = extract_youtube_id(source_url)
        if yt_id:
            img_src = f"https://img.youtube.com/vi/{yt_id}/mqdefault.jpg"
    if not img_src:
        tpath = extract_thumbnail(doc_name, start_time)
        if tpath and Path(tpath).exists():
            b64 = base64.b64encode(Path(tpath).read_bytes()).decode("ascii")
            img_src = f"data:image/jpeg;base64,{b64}"
    if img_src:
        return (
            f'<div class="thumb-box">'
            f'<img src="{img_src}" alt="frame preview" />'
            f'<span class="thumb-ts">{_esc(ts_label)}</span>'
            f'</div>'
        )
    return (
        f'<div class="thumb-box thumb-fallback">'
        f'<span class="thumb-play">▶</span>'
        f'<span class="thumb-ts">{_esc(ts_label)}</span>'
        f'</div>'
    )


def _index_files(file_names: list[str]) -> tuple[list[dict], list[tuple[str, str]]]:
    ok, bad = [], []
    prog = st.progress(0, text="Preparing video analysis...")
    total = max(len(file_names), 1)
    for idx, fname in enumerate(file_names):
        prog.progress(idx / total, text=f"Analyzing {fname} ({idx + 1}/{len(file_names)})...")
        try:
            target = safe_resolve_child(VIDEOS_DIR, fname)
            ok.append(ingest_video(target, document_name=target.name))
        except Exception as e:
            bad.append((fname, str(e)))
    prog.progress(1.0, text="Done.")
    return ok, bad


def _render_add_controls(key_prefix: str = "main") -> None:
    """Clean YouTube URL + circular + MP4 uploader (used directly when empty, or inside + Add popover)."""
    st.markdown('<div class="kicker">YouTube link · instant captions</div>', unsafe_allow_html=True)
    y1, y2, y3 = st.columns([3, 1.3, 1.1], vertical_alignment="center")
    with y1:
        yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed", key=f"{key_prefix}_yt")
    with y2:
        idx_yt = st.button("Index captions", type="primary", use_container_width=True, key=f"{key_prefix}_yt_idx")
    with y3:
        dl_yt = st.button("Save MP4", use_container_width=True, key=f"{key_prefix}_yt_dl")

    if idx_yt:
        if not yt_url.strip():
            st.warning("Paste a YouTube URL first.")
        else:
            try:
                with st.spinner("Indexing timestamped captions..."):
                    info = ingest_youtube_url(yt_url.strip())
                st.session_state.last_notice = f"Indexed {info['document_name']} ({info['chunks']} chunks)."
                st.rerun()
            except Exception as e:
                st.error(f"YouTube indexing failed: {e}")

    if dl_yt:
        if not yt_url.strip():
            st.warning("Paste a YouTube URL first.")
        else:
            try:
                with st.spinner("Downloading MP4..."):
                    out_path = download_youtube_video(yt_url.strip())
                saved_name = Path(out_path).name
                if saved_name not in st.session_state.pending_files:
                    st.session_state.pending_files.append(saved_name)
                st.session_state.show_uploader = False
                st.rerun()
            except Exception as e:
                st.error(f"Download failed: {e}")

    if st.session_state.show_uploader or not st.session_state.pending_files:
        st.markdown('<div class="kicker">Upload MP4 video(s)</div>', unsafe_allow_html=True)
        uploads = st.file_uploader(
            "Upload MP4",
            type=["mp4"],
            accept_multiple_files=True,
            key=f"{key_prefix}_up_{st.session_state.up_key}",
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
                clean = safe_filename(f.name, default="video.mp4")
                if not clean.lower().endswith(".mp4"):
                    clean += ".mp4"
                safe_resolve_child(VIDEOS_DIR, clean).write_bytes(data)
                if clean not in st.session_state.pending_files:
                    st.session_state.pending_files.append(clean)
                added.append(clean)
            if added:
                st.session_state.up_key += 1
                st.session_state.show_uploader = False
                st.rerun()

    if st.session_state.pending_files:
        pending_clean = [n for n in st.session_state.pending_files if (Path(VIDEOS_DIR) / n).exists()]
        st.session_state.pending_files = pending_clean
        if pending_clean:
            n_cnt = len(pending_clean)
            names_html = ", ".join(_esc(n) for n in pending_clean)
            st.markdown(
                f'<div class="prompt-card">'
                f'<div class="prompt-title">{n_cnt} video{"s" if n_cnt > 1 else ""} ready to index</div>'
                f'<div class="prompt-sub">{names_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            p1, p2, p3 = st.columns([2, 1.3, 1], vertical_alignment="center")
            with p1:
                if st.button(f"Index {n_cnt} & ask →", type="primary", use_container_width=True, key=f"{key_prefix}_idx_pend"):
                    ok, bad = _index_files(pending_clean)
                    for fn, err in bad:
                        st.error(f"Failed {fn}: {err}")
                    if ok:
                        st.session_state.pending_files = []
                        st.session_state.show_uploader = True
                        st.session_state.last_notice = f"Indexed {len(ok)} video(s) ({sum(x['chunks'] for x in ok)} chunks)."
                        st.rerun()
            with p2:
                if st.button("Add more", use_container_width=True, key=f"{key_prefix}_more"):
                    st.session_state.show_uploader = True
                    st.rerun()
            with p3:
                if st.button("Clear", use_container_width=True, key=f"{key_prefix}_clr"):
                    st.session_state.pending_files = []
                    st.session_state.show_uploader = True
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — Raycast: Midnight Command Center, Coral Neon
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@300;400;500&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --canvas:     #040506;
  --card:       #07080a;
  --recessed:   #111214;
  --badge:      #1b1c1e;
  --smoke:      #6a6b6c;
  --ash:        #9c9c9d;
  --mist:       #e6e6e6;
  --iron:       #454647;
  --slate:      #2f3031;
  --border:     #363739;
  --white:      #ffffff;
  --coral:      #ff6363;
  --ember-hush: #452324;
  --sky-art:    #63a1ff;
  --cobalt:     #143ca3;
  --deep-space: #02193b;
  --info-blue:  #56c2ff;
  --success:    #59d499;
  --key-shadow: rgba(255, 255, 255, 0.05) 0px 1px 0px 0px inset,
                rgba(255, 255, 255, 0.25) 0px 0px 0px 1px,
                rgba(0, 0, 0, 0.20) 0px -1px 0px 0px inset;
  --key-edge:   rgba(255, 255, 255, 0.06) 0px 1px 0px 0px inset,
                0px 0px 0px 1px #363739,
                rgba(0, 0, 0, 0.25) 0px -1px 0px 0px inset;
  --sans:       'Inter', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif;
  --mono:       'Geist Mono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --ease:       cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes rise {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: translateY(0); }
}

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background: var(--canvas) !important;
  color: var(--white) !important;
  font-family: var(--sans) !important;
  font-feature-settings: 'calt', 'kern', 'liga', 'ss03';
  -webkit-font-smoothing: antialiased;
}
.main .block-container {
  max-width: 1200px !important;
  padding: 24px clamp(16px, 3vw, 40px) 56px !important;
  margin: 0 auto !important;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: #2f3031; border-radius: 9999px; }

/* Hide sidebar & Streamlit chrome */
section[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"],
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"],
.viewerBadge_container__1QSob { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; min-height: 0 !important; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }

/* Query term highlight */
mark.qhl {
  background: rgba(255, 255, 255, 0.14);
  color: var(--white);
  border-radius: 4px;
  padding: 0 3px;
}

/* Dramatic Raycast Hero (empty state only) */
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 24px 32px 56px;
  margin-bottom: 24px;
  background: var(--card);
  box-shadow: var(--key-edge);
  text-align: center;
  animation: rise 280ms var(--ease);
}
.hero::before {
  content: '';
  position: absolute;
  inset: -40% -15%;
  background:
    radial-gradient(48% 58% at 50% 28%, rgba(4, 63, 150, 0.70) 0%, rgba(20, 60, 163, 0.25) 42%, rgba(6, 18, 37, 0.0) 72%),
    radial-gradient(36% 46% at 24% 62%, rgba(2, 25, 59, 0.90) 0%, transparent 70%);
  pointer-events: none;
  z-index: 0;
}
.hero::after {
  content: '';
  position: absolute;
  width: 58%;
  height: 180px;
  left: 22%;
  top: 34%;
  transform: rotate(-16deg);
  background: linear-gradient(90deg, transparent 0%, rgba(255, 99, 99, 0.34) 38%, rgba(99, 161, 255, 0.28) 65%, transparent 100%);
  filter: blur(44px);
  pointer-events: none;
  z-index: 0;
}
.hero > * { position: relative; z-index: 1; }
.hero-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding: 8px 14px;
  margin-bottom: 44px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: rgba(4, 5, 6, 0.55);
  backdrop-filter: blur(48px);
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font: 500 13px/1 var(--sans);
  letter-spacing: 0.008em;
  color: var(--white);
}
.brand-gem {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  transform: rotate(45deg);
  background: var(--coral);
  display: inline-block;
  flex-shrink: 0;
}
.chip-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }

/* Raycast Badge Tags (Graphite #1b1c1e, 6px radius) */
.pill {
  font: 500 11px/1.4 var(--mono);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 2px 7px;
  border-radius: 6px;
  background: var(--badge);
  border: 1px solid rgba(255, 255, 255, 0.07);
  color: var(--ash);
  white-space: nowrap;
}
.pill.coral  { background: var(--ember-hush); border-color: rgba(255, 99, 99, 0.35); color: var(--coral); }
.pill.mint   { background: var(--badge); border-color: rgba(89, 212, 153, 0.28); color: var(--success); }
.pill.sky    { background: var(--badge); border-color: rgba(86, 194, 255, 0.28); color: var(--info-blue); }
.pill.amber  { background: var(--badge); border-color: rgba(255, 255, 255, 0.14); color: var(--mist); }
.pill.indigo { background: var(--badge); border-color: rgba(255, 255, 255, 0.14); color: var(--white); }

.hero h1 {
  font: 400 clamp(34px, 5vw, 56px)/1.12 var(--sans) !important;
  letter-spacing: 0.004em !important;
  color: var(--white) !important;
  margin: 0 auto 12px !important;
  padding: 0 !important;
  max-width: 680px;
}
.hero-sub {
  font: 400 16px/1.45 var(--sans);
  color: var(--ash);
  max-width: 480px;
  margin: 0 auto;
}

/* Floating Glass Navigation Bar + Atmospheric Raycast Header (indexed state) */
.compact-bar {
  position: relative;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  gap: 18px;
  padding: 20px 24px 24px;
  border-radius: 16px;
  margin-bottom: 16px;
  background: var(--card);
  box-shadow: var(--key-edge);
  animation: rise 260ms var(--ease);
}
.compact-bar::before {
  content: '';
  position: absolute;
  inset: -60% -10%;
  background:
    radial-gradient(46% 90% at 78% 12%, rgba(4, 63, 150, 0.56) 0%, rgba(20, 60, 163, 0.18) 46%, transparent 74%),
    radial-gradient(32% 72% at 22% 90%, rgba(2, 25, 59, 0.72) 0%, transparent 72%);
  pointer-events: none;
  z-index: 0;
}
.compact-bar::after {
  content: '';
  position: absolute;
  width: 44%;
  height: 110px;
  right: 8%;
  top: 20%;
  transform: rotate(-14deg);
  background: linear-gradient(90deg, transparent 0%, rgba(255, 99, 99, 0.28) 42%, rgba(99, 161, 255, 0.22) 72%, transparent 100%);
  filter: blur(40px);
  pointer-events: none;
  z-index: 0;
}
.compact-bar > * { position: relative; z-index: 1; }
.cmd-nav {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.cmd-title-row {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  flex-wrap: wrap;
}
.cmd-title {
  font: 400 clamp(24px, 3vw, 34px)/1.14 var(--sans);
  letter-spacing: 0.004em;
  color: var(--white);
  margin: 0;
}
.cmd-sub {
  font: 400 13px/1.4 var(--sans);
  color: var(--ash);
  margin: 4px 0 0;
}
.cmd-hint {
  font: 400 11px/1 var(--mono);
  color: var(--smoke);
  border: 1px solid var(--border);
  background: rgba(4, 5, 6, 0.55);
  border-radius: 6px;
  padding: 5px 8px;
}

/* Tactile Overview Library & Storyboard Cards */
.lib-card {
  display: grid;
  grid-template-columns: 220px minmax(0, 1fr);
  gap: 18px;
  background: var(--card);
  box-shadow: var(--key-edge);
  border-radius: 16px;
  overflow: hidden;
  padding: 12px;
  margin-bottom: 12px;
  align-items: center;
  transition: box-shadow 160ms var(--ease);
}
.lib-card:hover { box-shadow: var(--key-shadow); }
.lib-thumb { border-radius: 10px; overflow: hidden; border: 1px solid var(--slate); }
.lib-meta { display: flex; flex-direction: column; gap: 8px; min-width: 0; padding-right: 6px; }
.lib-name {
  font: 500 17px/1.25 var(--sans);
  color: var(--white);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.lib-stats { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.lib-desc { font: 400 13px/1.5 var(--sans); color: var(--ash); margin: 0; }
.kbd-eyebrow {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin: 22px 0 10px;
}
.kbd-eyebrow .kicker { margin: 0; }
@media (max-width: 640px) {
  .lib-card { grid-template-columns: 1fr; gap: 12px; }
}
.kicker {
  font: 500 11px/1.2 var(--mono);
  letter-spacing: 0.073em;
  text-transform: uppercase;
  color: var(--smoke);
  margin: 20px 0 10px;
}

/* Recessed Input Wells (8px radius, rgba(255,255,255,0.05)) */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, 0.05) !important;
  border: 1px solid var(--slate) !important;
  border-radius: 8px !important;
  color: var(--white) !important;
  font: 400 15px/1.4 var(--sans) !important;
  min-height: 42px !important;
  transition: border-color 150ms var(--ease), background-color 150ms var(--ease) !important;
}
.stTextInput input { height: 42px !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--ash) !important; opacity: 0.65 !important; }
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: rgba(255, 255, 255, 0.35) !important;
  background: rgba(255, 255, 255, 0.07) !important;
  box-shadow: none !important;
}

/* Ghost / Dark Buttons (8px radius, Slate/Border hairline) */
.stButton > button, .stDownloadButton > button, .stLinkButton > a,
[data-testid="stPopover"] > button {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--ash) !important;
  font: 500 13px/1 var(--sans) !important;
  letter-spacing: 0.008em !important;
  padding: 8px 12px !important;
  min-height: 40px !important;
  box-shadow: rgba(255, 255, 255, 0.05) 0px 1px 0px 0px inset !important;
  transition: background-color 140ms var(--ease), border-color 140ms var(--ease), color 140ms var(--ease) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover,
[data-testid="stPopover"] > button:hover {
  background: var(--recessed) !important;
  border-color: var(--iron) !important;
  color: var(--white) !important;
}

/* Neutral Filled Primary CTA — Mist #e6e6e6 fill, Iron #454647 text */
button[kind="primary"], button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button {
  background: var(--mist) !important;
  border: 1px solid var(--mist) !important;
  border-radius: 8px !important;
  color: var(--iron) !important;
  font: 500 13px/1 var(--sans) !important;
  padding: 8px 14px !important;
  min-height: 42px !important;
  height: 42px !important;
  box-shadow: rgba(0, 0, 0, 0.03) 0px 7px 3px 0px, rgba(0, 0, 0, 0.25) 0px 4px 4px 0px !important;
  transition: background-color 140ms var(--ease), color 140ms var(--ease) !important;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {
  background: var(--white) !important;
  border-color: var(--white) !important;
  color: var(--canvas) !important;
}

/* Popover Surface — Raycast tactile key container */
[data-testid="stPopoverBody"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  box-shadow: rgba(255, 255, 255, 0.06) 0px 1px 0px 0px inset, rgba(0, 0, 0, 0.65) 0px 24px 48px 0px !important;
}

/* Single Circular + Upload Dropzone (strictly scoped so delete × stays intact) */
[data-testid="stFileUploaderDropzone"] {
  display: flex !important; flex-direction: column !important;
  align-items: center !important; justify-content: center !important;
  text-align: center !important; gap: 16px !important;
  height: auto !important; min-height: 192px !important; max-height: none !important;
  overflow: visible !important;
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  box-shadow: var(--key-edge) !important;
  border-radius: 16px !important;
  padding: 28px 24px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--iron) !important;
  background: var(--recessed) !important;
}
[data-testid="stFileUploaderDropzone"] > span { order: -1 !important; display: flex !important; justify-content: center !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { order: 1 !important; display: flex !important; flex-direction: column !important; align-items: center !important; width: 100% !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > span { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div { display: flex !important; flex-direction: column !important; align-items: center !important; gap: 6px !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child { font: 500 14px/1.2 var(--sans) !important; color: var(--white) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child,
[data-testid="stFileUploaderDropzoneInstructions"] small { font: 400 10px/1.3 var(--mono) !important; color: var(--smoke) !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }
[data-testid="stFileUploaderDropzone"] > span > button,
[data-testid="stFileUploaderDropzone"] > button {
  position: relative !important; width: 64px !important; height: 64px !important;
  min-width: 64px !important; min-height: 64px !important; padding: 0 !important; margin: 0 !important;
  border-radius: 99999px !important;
  background: var(--recessed) !important;
  border: 1px solid var(--border) !important;
  box-shadow: var(--key-shadow) !important;
  font-size: 0 !important; line-height: 0 !important; overflow: hidden !important;
}
[data-testid="stFileUploaderDropzone"] > span > button > *,
[data-testid="stFileUploaderDropzone"] > button > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] > span > button::after,
[data-testid="stFileUploaderDropzone"] > button::after {
  content: '+'; position: absolute !important; inset: 0 !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  font: 300 26px/1 var(--sans); color: var(--mist);
}
[data-testid="stFileUploaderDropzone"] > span > button:hover,
[data-testid="stFileUploaderDropzone"] > button:hover {
  background: var(--badge) !important;
  border-color: var(--ash) !important;
}
[data-testid="stFileUploaderFile"] button,
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderFileData"] button {
  width: auto !important; height: auto !important; min-width: 28px !important; min-height: 28px !important;
  padding: 4px !important; border-radius: 6px !important; background: transparent !important;
  border: none !important; box-shadow: none !important; font-size: 14px !important; line-height: 1 !important;
}
[data-testid="stFileUploaderFile"] button::after,
[data-testid="stFileUploaderDeleteBtn"] button::after,
[data-testid="stFileUploaderFileData"] button::after { content: none !important; display: none !important; }
[data-testid="stFileUploaderFile"] button > *,
[data-testid="stFileUploaderDeleteBtn"] button > *,
[data-testid="stFileUploaderFileData"] button > * { display: inline-flex !important; }

/* Answer & Prompt Cards — Key Shadow Treatment */
.prompt-card {
  background: var(--card);
  box-shadow: var(--key-edge);
  border-radius: 16px;
  padding: 16px 24px;
  margin: 16px 0 12px;
}
.prompt-title { font: 500 14px/1.3 var(--sans); color: var(--white); }
.prompt-sub { font: 400 12px/1.4 var(--mono); color: var(--ash); margin-top: 4px; }

.ans-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  background: var(--card);
  border-radius: 12px;
  padding: 10px 16px;
  margin: 16px 0 10px;
  box-shadow: var(--key-edge);
}
.ans-label {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font: 500 11px/1 var(--mono);
  letter-spacing: 0.073em;
  text-transform: uppercase;
  color: var(--white);
}
.ans-ai-dot {
  width: 7px; height: 7px; border-radius: 2px; transform: rotate(45deg);
  background: var(--coral); display: inline-block;
}
.reason-line {
  font: 400 13px/1.55 var(--sans);
  color: var(--ash);
  border-left: 2px solid var(--slate);
  padding: 4px 12px;
  margin: 8px 0 16px;
}
.reason-line strong { color: var(--mist); font-weight: 500; }

/* Compact Observability Trace Table */
.trace-kpis {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px; margin-bottom: 12px;
}
.trace-kpi {
  background: var(--recessed); border: 1px solid var(--slate); border-radius: 8px; padding: 8px 10px;
}
.trace-kpi span { display: block; font: 400 10px/1 var(--mono); color: var(--smoke); text-transform: uppercase; letter-spacing: 0.05em; }
.trace-kpi b { display: block; font: 500 14px/1.3 var(--mono); color: var(--white); margin-top: 4px; }
.trace-row {
  display: grid; grid-template-columns: 76px minmax(0, 1.3fr) 110px 72px 1fr;
  gap: 8px; align-items: center; padding: 7px 10px;
  border-top: 1px solid #1b1c1e; font: 400 11px/1.3 var(--mono); color: var(--ash);
}
.trace-row:first-of-type { border-top: none; }
.trace-in { color: var(--success); }
.trace-ex { color: var(--coral); }
@media (max-width: 640px) {
  .trace-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .trace-row { grid-template-columns: 70px 1fr 78px; }
  .trace-row .tr-hide { display: none; }
}

/* Clip Thumbnail Cards — Key Shadow Stack (no drop shadows) */
.clip-card {
  background: var(--card);
  border-radius: 16px;
  box-shadow: var(--key-edge);
  overflow: hidden;
  margin-bottom: 10px;
  transition: box-shadow 160ms var(--ease);
  animation: rise 240ms var(--ease);
}
.clip-card:hover { box-shadow: var(--key-shadow); }
.thumb-box {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #07080a;
  border-bottom: 1px solid var(--slate);
  overflow: hidden;
}
.thumb-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
.thumb-fallback {
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #0b0c0e, #151618);
}
.thumb-play { font-size: 24px; color: var(--ash); }
.thumb-ts {
  position: absolute; bottom: 8px; right: 8px;
  font: 400 11px/1 var(--mono); color: var(--white);
  background: rgba(4, 5, 6, 0.86);
  border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 7px;
}
.clip-body { padding: 16px 20px; }
.clip-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
.clip-title { font: 500 14px/1.25 var(--sans); color: var(--white); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.clip-text { font: 400 14px/1.55 var(--sans); color: var(--ash); margin: 0; }
.clip-bar { height: 2px; background: var(--badge); border-radius: 9999px; overflow: hidden; margin-top: 12px; }
.clip-bar-fill { height: 100%; border-radius: 9999px; background: var(--mist); }

/* File Row */
.file-row {
  background: var(--card);
  box-shadow: var(--key-edge);
  border-radius: 8px;
  height: 40px;
  padding: 0 14px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
div[data-testid="stMarkdownContainer"]:has(.file-row),
div[data-testid="stMarkdown"]:has(.file-row),
div[data-testid="stElementContainer"]:has(.file-row) { margin-bottom: 0 !important; padding-bottom: 0 !important; line-height: 1 !important; }
.fname { font: 500 13px/1 var(--sans); color: var(--white); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* Timeline */
.tl-wrap { display: flex; align-items: center; gap: 10px; font: 400 11px/1 var(--mono); color: var(--smoke); margin: 4px 0 16px; }
.tl-track { position: relative; flex: 1; height: 2px; background: var(--slate); border-radius: 9999px; }
.tl-dot { position: absolute; top: -4px; width: 10px; height: 10px; border-radius: 50%; background: var(--coral); border: 2px solid var(--canvas); transform: translateX(-50%); }

/* Geist Mono Footer Meta Strip (no orphan trailing pipe) */
.foot {
  margin-top: 40px;
  padding-top: 16px;
  border-top: 1px solid #1b1c1e;
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 6px 12px;
  font: 400 11px/1.4 var(--mono);
  letter-spacing: 0.017em;
  color: var(--smoke);
  text-align: center;
}
.foot b { color: var(--ash); font-weight: 400; }
.foot .sep { color: var(--border); }

[data-testid="stExpander"] { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; margin-top: 12px !important; }
.stAlert { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; color: var(--ash) !important; }

@media (max-width: 820px) {
  .foot .sep { display: none; }
}
@media (max-width: 640px) {
  .main .block-container { padding: 14px 12px 40px !important; }
  .hero { padding: 18px 18px 40px; }
  .hero-top { margin-bottom: 28px; }
}
</style>
""",
    unsafe_allow_html=True,
)


def _run_search(query_text: str, active_filter: list[str]) -> None:
    """Execute query expansion, hybrid RRF retrieval, outcome rerank, and emit full observability trace."""
    try:
        with st.spinner("Expanding query, searching segments, and reasoning..."):
            t_ret = time.perf_counter()
            candidates = retrieve_data(
                query_text,
                top_k=max(int(st.session_state.filter_top_k), 10),
                min_score=float(st.session_state.filter_min_score),
                document_names=active_filter,
                mode=st.session_state.filter_mode,
                expand=True,
            )
            ret_ms = (time.perf_counter() - t_ret) * 1000
            res = answer_with_reasoning(
                query_text,
                candidates,
                history=st.session_state.history,
                retrieve_ms=ret_ms,
            )
        st.session_state.last_query = query_text
        st.session_state.answer = res["answer"]
        st.session_state.reasoning = res["reasoning"]
        st.session_state.confidence = res["confidence"]
        st.session_state.answer_provider = res["provider"]
        st.session_state.trace = res.get("trace")
        st.session_state.results = res["chunks"][: int(st.session_state.filter_top_k)]
        st.session_state.history.append({"query": query_text, "answer": res["answer"]})
    except Exception as e:
        st.error(f"Search failed: {e}")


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

    if st.session_state.last_notice:
        st.success(st.session_state.last_notice)
        st.session_state.last_notice = ""

    # ══════════════════════════════════════════════════════════════════════════
    # STATE A: NO VIDEOS INDEXED YET -> CLEAN FOCUSED ONBOARDING
    # ══════════════════════════════════════════════════════════════════════════
    if not indexed_docs:
        st.markdown(
            f'<div class="hero">'
            f'<div class="hero-top">'
            f'<span class="brand"><span class="brand-gem"></span>Video Intelligence</span>'
            f'<span class="pill coral">MCP · Hybrid RAG</span>'
            f'</div>'
            f'<h1>Search every frame.</h1>'
            f'<p class="hero-sub">Index local MP4s or YouTube links, search by meaning, and inspect cited video moments with reasoning.</p>'
            f'<div class="chip-row" style="justify-content:center;margin-top:20px">'
            f'<span class="pill">{len(local_videos)} local</span>'
            f'<span class="pill">Audio + Visual</span>'
            f'<span class="pill">Timestamp citations</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        if status["has_any_key"] == "False":
            st.info("YouTube URLs with captions work with zero keys. Add GEMINI_API_KEY (free) or GROQ_API_KEY (free) for MP4 analysis & reasoned answers.")

        _render_add_controls(key_prefix="empty")

        remaining = [n for n in unindexed_local if n not in st.session_state.pending_files]
        if remaining:
            st.markdown('<div class="kicker">Ready to index</div>', unsafe_allow_html=True)
            if len(remaining) > 1:
                if st.button(f"Index all {len(remaining)} videos →", type="primary", key="idx_all_empty"):
                    ok, bad = _index_files(remaining)
                    for fn, err in bad:
                        st.error(f"Failed {fn}: {err}")
                    if ok:
                        st.session_state.last_notice = f"Indexed {len(ok)} video(s)."
                        st.rerun()
            for fname in remaining:
                mb = (Path(VIDEOS_DIR) / fname).stat().st_size / (1024 * 1024)
                c1, c2, c3 = st.columns([4.4, 1.1, 0.9], vertical_alignment="center")
                with c1:
                    st.markdown(f'<div class="file-row"><span class="fname">{_esc(fname)}</span><span class="pill">{mb:.1f} MB</span></div>', unsafe_allow_html=True)
                with c2:
                    if st.button("Index", key=f"idx_e_{fname}", use_container_width=True):
                        ok, bad = _index_files([fname])
                        for fn, err in bad:
                            st.error(f"Failed {fn}: {err}")
                        if ok:
                            st.session_state.last_notice = f"Indexed {fname}."
                            st.rerun()
                with c3:
                    if st.button("Delete", key=f"del_e_{fname}", use_container_width=True):
                        safe_resolve_child(VIDEOS_DIR, fname).unlink(missing_ok=True)
                        st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    # STATE B: VIDEOS INDEXED -> CLEAN TOOLBAR (NO UPLOADER/+ CLUTTER!) + SEARCH
    # ══════════════════════════════════════════════════════════════════════════
    else:
        doc_names = [d["document_name"] for d in indexed_docs]
        active_filter = [d for d in (st.session_state.filter_docs or doc_names) if d in doc_names] or doc_names

        # Atmospheric Raycast Command Center Header
        mode_tag = "Hybrid RRF" if health["has_vectors"] else "BM25+"
        st.markdown(
            f'<div class="compact-bar">'
            f'<div class="cmd-nav">'
            f'<span class="brand"><span class="brand-gem"></span>Video Intelligence</span>'
            f'<div class="chip-row">'
            f'<span class="pill mint">{health["total_docs"]} video{"s" if health["total_docs"] > 1 else ""}</span>'
            f'<span class="pill sky">{health["total_chunks"]} chunks</span>'
            f'<span class="pill coral">{mode_tag}</span>'
            f'</div></div>'
            f'<div class="cmd-title-row">'
            f'<div>'
            f'<h2 class="cmd-title">Your shortcut to every moment.</h2>'
            f'<p class="cmd-sub">Ask in plain English for timestamped answers, reasoning, and instant clip previews.</p>'
            f'</div>'
            f'<span class="cmd-hint">↵ Enter to ask</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        tb1, tb2, tb3, tb4, tb5 = st.columns(5, vertical_alignment="center")
        with tb1:
            with st.popover("＋ Add", use_container_width=True):
                _render_add_controls(key_prefix="pop")
                if unindexed_local:
                    st.divider()
                    st.caption("Unindexed local MP4s")
                    for fn in unindexed_local:
                        if st.button(f"Index {fn}", key=f"pop_idx_{fn}", use_container_width=True):
                            ok, bad = _index_files([fn])
                            for n, err in bad:
                                st.error(f"{n}: {err}")
                            if ok:
                                st.session_state.last_notice = f"Indexed {fn}."
                                st.rerun()
        with tb2:
            active_badge = f" ({len(active_filter)})" if len(active_filter) < len(doc_names) else ""
            with st.popover(f"⊞ Filter{active_badge}", use_container_width=True):
                st.session_state.filter_docs = st.multiselect(
                    "Videos", doc_names, default=active_filter, key="pop_docs"
                )
                st.session_state.filter_mode = st.selectbox(
                    "Search mode", ["hybrid", "semantic", "lexical"],
                    index=["hybrid", "semantic", "lexical"].index(st.session_state.filter_mode),
                )
                st.session_state.filter_top_k = st.slider("Max clips", 3, 20, int(st.session_state.filter_top_k), 1)
                st.session_state.filter_min_score = st.slider("Min score", 0.0, 0.8, float(st.session_state.filter_min_score), 0.05)
        with tb3:
            with st.popover("✎ Notes", use_container_width=True):
                with st.form("notes_form", border=False):
                    nt = st.text_input("Topic", placeholder="Summary, key concepts...", label_visibility="collapsed")
                    if st.form_submit_button("Generate notes", type="primary", use_container_width=True) and nt.strip():
                        with st.spinner("Writing structured notes..."):
                            st.session_state.notes_text = generate_notes(nt.strip(), document_names=active_filter)
                        st.rerun()
        with tb4:
            with st.popover("⚙ Manage", use_container_width=True):
                for doc in indexed_docs:
                    mc1, mc2 = st.columns([3, 1.1], vertical_alignment="center")
                    with mc1:
                        st.caption(f"**{doc['document_name']}** ({doc['chunks']} chunks · {format_timestamp(doc['duration'])})")
                    with mc2:
                        if st.button("Remove", key=f"rm_{doc['document_name']}", use_container_width=True):
                            delete_document(doc["document_name"])
                            st.session_state.results = []
                            st.session_state.answer = ""
                            st.rerun()
                st.divider()
                if st.button("Re-embed all", use_container_width=True, key="pop_reembed"):
                    try:
                        with st.spinner("Recomputing vectors..."):
                            r = reembed_index()
                        st.success(f"Embedded {r['chunks']} chunks ({r['embeddings']}).")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
                if st.button("Clear index", use_container_width=True, key="pop_clear"):
                    clear_index()
                    st.session_state.results = []
                    st.session_state.answer = ""
                    st.session_state.history = []
                    st.rerun()
        with tb5:
            with st.popover("↓ Export", use_container_width=True):
                all_chunks = get_all_chunks()
                if st.session_state.notes_text:
                    st.download_button("Notes (.md)", st.session_state.notes_text, file_name="video_notes.md", mime="text/markdown", use_container_width=True)
                if st.session_state.history:
                    qa_md = "\n\n---\n\n".join(f"### Q: {h['query']}\n\n{h['answer']}" for h in st.session_state.history)
                    st.download_button("Q&A log (.md)", qa_md, file_name="video_qa.md", mime="text/markdown", use_container_width=True)
                if all_chunks:
                    st.download_button("Index (.json)", json.dumps(all_chunks, indent=2), file_name="video_index.json", mime="application/json", use_container_width=True)
                for i, (_, p) in enumerate((k, v) for k, v in st.session_state.clips.items() if Path(v).exists()):
                    with open(p, "rb") as f:
                        st.download_button(f"Clip · {Path(p).name}", f, file_name=Path(p).name, mime="video/mp4", key=f"exp_c_{i}", use_container_width=True)
                if st.session_state.history and st.button("Clear Q&A history", use_container_width=True, key="pop_clr_hist"):
                    st.session_state.history = []
                    st.session_state.results = []
                    st.session_state.answer = ""
                    st.session_state.reasoning = ""
                    st.rerun()

        # Enter-key-friendly Search Command Form
        with st.form("search_form", border=False):
            q1, q2 = st.columns([4.6, 1.0], vertical_alignment="center")
            with q1:
                query = st.text_input(
                    "Ask",
                    placeholder="Ask anything — press Enter to search across your videos...",
                    label_visibility="collapsed",
                )
            with q2:
                submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

        if submitted:
            if not query.strip():
                st.warning("Type a question first.")
            else:
                _run_search(query.strip(), active_filter)

        # Rich Raycast Overview when idle (Quick Prompts + Library Cards + Storyboard Preview)
        if not st.session_state.answer and not st.session_state.results:
            st.markdown('<div class="kicker">Quick prompts</div>', unsafe_allow_html=True)
            prompts = [
                ("Summarize video", "Summarize every key moment with timestamps"),
                ("What happens first?", "What happens first in the video?"),
                ("Main highlights", "List all highlights with timestamps"),
                ("Key details", "What are the most important details and facts?"),
            ]
            pcols = st.columns(4, gap="small")
            for idx, (label, pq) in enumerate(prompts):
                with pcols[idx]:
                    if st.button(f"↗  {label}", key=f"qp_{idx}", use_container_width=True):
                        _run_search(pq, active_filter)
                        st.rerun()

            if st.session_state.history:
                recent_qs = list(dict.fromkeys(h["query"] for h in reversed(st.session_state.history)))[:3]
                st.markdown('<div class="kicker">Recent searches</div>', unsafe_allow_html=True)
                rcols = st.columns(len(recent_qs), gap="small")
                for ri, rq in enumerate(recent_qs):
                    with rcols[ri]:
                        short_rq = rq if len(rq) <= 34 else rq[:31].rstrip() + "…"
                        if st.button(f"↺  {short_rq}", key=f"rq_{ri}", use_container_width=True):
                            _run_search(rq, active_filter)
                            st.rerun()

            all_chunks_view = get_all_chunks()
            st.markdown(
                f'<div class="kbd-eyebrow"><span class="kicker">Indexed library</span>'
                f'<span class="pill">{len(indexed_docs)} source{"s" if len(indexed_docs) > 1 else ""}</span></div>',
                unsafe_allow_html=True,
            )
            for doc in indexed_docs:
                d_name = doc["document_name"]
                doc_chunks = [c for c in all_chunks_view if c.get("document_name") == d_name]
                sample_t = doc_chunks[0]["start_time"] if doc_chunks else 0.0
                sample_url = doc_chunks[0].get("source_url", "") if doc_chunks else ""
                sample_txt = (doc_chunks[0].get("text", "")[:180] + "…") if doc_chunks and len(doc_chunks[0].get("text", "")) > 180 else (doc_chunks[0].get("text", "") if doc_chunks else "Ready to search.")
                d_dur = format_timestamp(doc["duration"])
                thumb = _thumb_html(d_name, sample_t, sample_url, d_dur)
                st.markdown(
                    f'<div class="lib-card">'
                    f'<div class="lib-thumb">{thumb}</div>'
                    f'<div class="lib-meta">'
                    f'<div class="lib-name">{_esc(d_name)}</div>'
                    f'<div class="lib-stats">'
                    f'<span class="pill mint">Indexed</span>'
                    f'<span class="pill sky">{doc["chunks"]} scenes</span>'
                    f'<span class="pill">{d_dur}</span>'
                    f'</div>'
                    f'<p class="lib-desc">{_esc(sample_txt)}</p>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            if st.button("← Overview", key="back_overview"):
                st.session_state.answer = ""
                st.session_state.reasoning = ""
                st.session_state.results = []
                st.rerun()

        # Reasoned Answer Card
        if st.session_state.answer:
            conf = st.session_state.confidence or "medium"
            conf_cls = "mint" if conf == "high" else "amber" if conf == "medium" else "coral"
            st.markdown(
                f'<div class="ans-head">'
                f'<span class="ans-label"><span class="ans-ai-dot"></span>Answer</span>'
                f'<div class="chip-row">'
                f'<span class="pill {conf_cls}">{conf} confidence</span>'
                f'<span class="pill coral">{_esc(st.session_state.answer_provider)}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(st.session_state.answer)
            if st.session_state.reasoning:
                st.markdown(f'<div class="reason-line"><strong>Reasoning:</strong> {_esc(st.session_state.reasoning)}</div>', unsafe_allow_html=True)

            tr = st.session_state.trace
            if tr:
                with st.expander(
                    f"Trace · {tr['selected_count']}/{tr['candidates']} kept · {tr['excluded_count']} excluded · {tr['total_ms']:.0f}ms",
                    expanded=False,
                ):
                    st.markdown(
                        f'<div class="trace-kpis">'
                        f'<div class="trace-kpi"><span>Retrieve</span><b>{tr["retrieve_ms"]:.0f}ms</b></div>'
                        f'<div class="trace-kpi"><span>Rerank</span><b>{tr["rerank_ms"]:.1f}ms</b></div>'
                        f'<div class="trace-kpi"><span>Select</span><b>{tr["select_ms"]:.1f}ms</b></div>'
                        f'<div class="trace-kpi"><span>Generate</span><b>{tr["generate_ms"]:.0f}ms</b></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    rows_html = "".join(
                        f'<div class="trace-row">'
                        f'<span class="{"trace-in" if it["status"] == "included" else "trace-ex"}">{it["status"].upper()}</span>'
                        f'<span>{_esc(it["doc"])} [{_esc(it["ts"])}]</span>'
                        f'<span class="tr-hide">{it["raw_score"]:.2f} → {it["rerank_score"]:.2f}</span>'
                        f'<span>{it["outcome_boost"]:+.2f}</span>'
                        f'<span class="tr-hide">{_esc(it["reason"])} · {_esc(",".join(it["signals"]))}</span>'
                        f'</div>'
                        for it in tr["items"]
                    )
                    st.markdown(rows_html, unsafe_allow_html=True)
                    if st.button("↻ Regenerate & verify", key="regen_verify"):
                        _run_search(st.session_state.last_query, active_filter)
                        st.rerun()

        # Visual Thumbnail Clip Grid (2 columns on desktop!)
        if st.session_state.results:
            st.markdown(f'<div class="kicker">Relevant moments ({len(st.session_state.results)})</div>', unsafe_allow_html=True)
            render_timeline(st.session_state.results)

            cols = st.columns(2, gap="medium")
            for i, r in enumerate(st.session_state.results):
                ts = f"{format_timestamp(r['start_time'])} – {format_timestamp(r['end_time'])}"
                pct = min(max(r["score"] * 100, 0), 100)
                mtype = r.get("match_type", "lexical")
                bcls = "mint" if mtype == "hybrid" else "sky" if mtype == "semantic" else "amber"
                thumb = _thumb_html(r["document_name"], r["start_time"], r.get("source_url", ""), ts)
                body = highlight_terms_html(r["text"][:320], st.session_state.last_query)
                with cols[i % 2]:
                    st.markdown(
                        f'<div class="clip-card">'
                        f'{thumb}'
                        f'<div class="clip-body">'
                        f'<div class="clip-top">'
                        f'<span class="clip-title">{_esc(r["document_name"])}</span>'
                        f'<span class="pill {bcls}">{_esc(mtype)} · {pct:.0f}%</span>'
                        f'</div>'
                        f'<p class="clip-text">{body}{"…" if len(r["text"]) > 320 else ""}</p>'
                        f'<div class="clip-bar"><div class="clip-bar-fill" style="width:{pct:.1f}%"></div></div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                    safe_local = None
                    try:
                        cand = safe_resolve_child(VIDEOS_DIR, r["document_name"])
                        if cand.exists():
                            safe_local = cand
                    except ValueError:
                        pass
                    if safe_local:
                        if st.button("▶ Play clip", key=f"clip_{i}", use_container_width=True):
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
                            st.link_button("↗ Open at timestamp", f"{safe_url}{sep}t={int(r['start_time'])}s", use_container_width=True)
                    if f"clip_{i}" in st.session_state.clips and Path(st.session_state.clips[f"clip_{i}"]).exists():
                        st.video(st.session_state.clips[f"clip_{i}"])

        if st.session_state.notes_text:
            with st.expander("Study notes", expanded=True):
                st.markdown(st.session_state.notes_text)

    # ── Runtime Footer ─────────────────────────────────────────────────────────
    v_short = status["video"].split(" (")[0]
    st.markdown(
        f'<div class="foot">'
        f'<span>Video <b>{_esc(v_short)}</b></span><span class="sep">|</span>'
        f'<span>Embed <b>{_esc(status["embeddings"])}</b></span><span class="sep">|</span>'
        f'<span>LLM <b>{_esc(status["llm"])}</b></span><span class="sep">|</span>'
        f'<span>Index <b>{_esc(health["embed_model"])}</b></span>'
        f'</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
