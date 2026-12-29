"""Video Intelligence — Apple-grade Ragie-free Hybrid Video RAG & MCP Platform."""

import base64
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
# DESIGN SYSTEM — Apple Midnight Color Studio (Zero Sidebar, Zero Clutter)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg:       #07090D;
  --surface:  #10131C;
  --surf-2:   #171B26;
  --line:     rgba(255, 255, 255, 0.08);
  --line-hi:  rgba(255, 255, 255, 0.18);
  --ink:      #F5F7FF;
  --muted:    #939BB0;
  --dim:      #606980;
  --indigo:   #6E7BFF;
  --indigo-2: #8A95FF;
  --sky:      #38BDF8;
  --mint:     #34D399;
  --amber:    #FBBF24;
  --coral:    #FB7185;
  --sans:     'Inter', -apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif;
  --mono:     'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --ease:     cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes rise {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
  -webkit-font-smoothing: antialiased;
}
.main .block-container {
  max-width: 1180px !important;
  padding: 20px clamp(16px, 3vw, 36px) 56px !important;
  margin: 0 auto !important;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.14); border-radius: 9999px; }

/* Remove sidebar & Streamlit chrome completely */
section[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"],
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"],
.viewerBadge_container__1QSob { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; min-height: 0 !important; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }

/* Query term highlight */
mark.qhl {
  background: rgba(56, 189, 248, 0.22);
  color: #FFFFFF;
  border-radius: 4px;
  padding: 0 3px;
}

/* Vibrant Apple-grade Hero (shown full when empty, sleek compact bar when indexed!) */
.hero {
  position: relative;
  overflow: hidden;
  border-radius: 22px;
  padding: 26px 30px;
  margin-bottom: 18px;
  border: 1px solid var(--line);
  background:
    radial-gradient(65% 130% at 85% 0%, rgba(110, 123, 255, 0.34) 0%, transparent 65%),
    radial-gradient(45% 110% at 15% 100%, rgba(56, 189, 248, 0.20) 0%, transparent 60%),
    radial-gradient(35% 90% at 65% 100%, rgba(52, 211, 153, 0.14) 0%, transparent 60%),
    var(--surface);
  animation: rise 300ms var(--ease);
}
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
.brand { display: inline-flex; align-items: center; gap: 9px; font: 600 14px/1 var(--sans); color: var(--ink); }
.brand-gem {
  width: 11px; height: 11px; border-radius: 3px; transform: rotate(45deg);
  background: linear-gradient(135deg, var(--indigo), var(--sky));
  display: inline-block;
}
.chip-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.pill {
  font: 500 10px/1 var(--mono); letter-spacing: 0.05em; text-transform: uppercase;
  padding: 5px 10px; border-radius: 9999px;
  background: rgba(255, 255, 255, 0.06); border: 1px solid var(--line); color: var(--muted);
}
.pill.indigo { background: rgba(110, 123, 255, 0.16); border-color: rgba(110, 123, 255, 0.4); color: #B4BCFF; }
.pill.mint   { background: rgba(52, 211, 153, 0.14); border-color: rgba(52, 211, 153, 0.4); color: var(--mint); }
.pill.sky    { background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.4); color: var(--sky); }
.pill.amber  { background: rgba(251, 191, 36, 0.14); border-color: rgba(251, 191, 36, 0.4); color: var(--amber); }
.pill.coral  { background: rgba(251, 113, 133, 0.14); border-color: rgba(251, 113, 133, 0.4); color: var(--coral); }

.hero h1 {
  font: 600 clamp(28px, 4.2vw, 46px)/1.08 var(--sans) !important;
  letter-spacing: -0.025em !important;
  margin: 0 !important; padding: 0 !important;
  background: linear-gradient(120deg, #FFFFFF 0%, #C7D2FE 55%, #7DD3FC 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.compact-bar {
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
  padding: 12px 16px; border-radius: 16px; margin-bottom: 14px;
  background:
    radial-gradient(60% 180% at 90% 50%, rgba(110, 123, 255, 0.22), transparent 70%),
    var(--surface);
  border: 1px solid var(--line);
  flex-wrap: wrap;
}
.kicker {
  font: 500 10px/1.3 var(--mono); letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--dim); margin: 14px 0 7px;
}

/* Inputs, Buttons & Popovers */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: rgba(255, 255, 255, 0.05) !important;
  border: 1px solid var(--line-hi) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font: 400 14px/1.4 var(--sans) !important;
  min-height: 44px !important;
  transition: border-color 160ms var(--ease), background-color 160ms var(--ease) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--indigo) !important;
  background: rgba(255, 255, 255, 0.08) !important;
}
.stButton > button, .stDownloadButton > button, .stLinkButton > a,
[data-testid="stPopover"] > button, [data-testid="stFormSubmitButton"] > button {
  background: var(--surface) !important;
  border: 1px solid var(--line-hi) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font: 500 13px/1 var(--sans) !important;
  padding: 10px 14px !important;
  min-height: 42px !important;
  transition: background-color 160ms var(--ease), border-color 160ms var(--ease), transform 140ms var(--ease) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover,
[data-testid="stPopover"] > button:hover {
  background: var(--surf-2) !important;
  border-color: var(--indigo-2) !important;
  transform: translateY(-1px) !important;
}
button[kind="primary"], button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, #6E7BFF 0%, #4F9CF9 100%) !important;
  border: none !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
  filter: brightness(1.08) !important;
}

/* Single Circular + Upload Dropzone (never touches file delete/× buttons!) */
[data-testid="stFileUploaderDropzone"] {
  display: flex !important; flex-direction: column !important;
  align-items: center !important; justify-content: center !important;
  text-align: center !important; gap: 14px !important;
  height: auto !important; min-height: 190px !important; max-height: none !important;
  overflow: visible !important;
  background: var(--surface) !important;
  border: 1px solid var(--line-hi) !important;
  border-radius: 18px !important;
  padding: 28px 24px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(110, 123, 255, 0.6) !important; background: var(--surf-2) !important; }
[data-testid="stFileUploaderDropzone"] > span { order: -1 !important; display: flex !important; justify-content: center !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { order: 1 !important; display: flex !important; flex-direction: column !important; align-items: center !important; width: 100% !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > span { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div { display: flex !important; flex-direction: column !important; align-items: center !important; gap: 5px !important; margin: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child { font: 500 15px/1.2 var(--sans) !important; color: var(--ink) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child,
[data-testid="stFileUploaderDropzoneInstructions"] small { font: 400 10px/1.3 var(--mono) !important; color: var(--muted) !important; text-transform: uppercase !important; letter-spacing: 0.06em !important; }
[data-testid="stFileUploaderDropzone"] > span > button,
[data-testid="stFileUploaderDropzone"] > button {
  position: relative !important; width: 64px !important; height: 64px !important;
  min-width: 64px !important; min-height: 64px !important; padding: 0 !important; margin: 0 !important;
  border-radius: 50% !important;
  background: rgba(110, 123, 255, 0.16) !important;
  border: 1.5px solid var(--indigo) !important;
  font-size: 0 !important; line-height: 0 !important; overflow: hidden !important;
}
[data-testid="stFileUploaderDropzone"] > span > button > *,
[data-testid="stFileUploaderDropzone"] > button > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] > span > button::after,
[data-testid="stFileUploaderDropzone"] > button::after {
  content: '+'; position: absolute !important; inset: 0 !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
  font: 300 28px/1 var(--sans); color: #FFFFFF;
}
[data-testid="stFileUploaderDropzone"] > span > button:hover,
[data-testid="stFileUploaderDropzone"] > button:hover { background: var(--indigo) !important; transform: scale(1.06) !important; }
[data-testid="stFileUploaderFile"] button,
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderFileData"] button {
  width: auto !important; height: auto !important; min-width: 28px !important; min-height: 28px !important;
  padding: 4px !important; border-radius: 6px !important; background: transparent !important;
  border: none !important; font-size: 14px !important; line-height: 1 !important;
}
[data-testid="stFileUploaderFile"] button::after,
[data-testid="stFileUploaderDeleteBtn"] button::after,
[data-testid="stFileUploaderFileData"] button::after { content: none !important; display: none !important; }
[data-testid="stFileUploaderFile"] button > *,
[data-testid="stFileUploaderDeleteBtn"] button > *,
[data-testid="stFileUploaderFileData"] button > * { display: inline-flex !important; }

/* Answer & Prompt Cards */
.prompt-card {
  background: linear-gradient(135deg, rgba(110, 123, 255, 0.14), rgba(56, 189, 248, 0.08));
  border: 1px solid rgba(110, 123, 255, 0.35);
  border-radius: 14px; padding: 14px 18px; margin: 12px 0 10px;
}
.prompt-title { font: 600 14px/1.3 var(--sans); color: var(--ink); }
.prompt-sub { font: 400 12px/1.4 var(--mono); color: var(--muted); margin-top: 3px; }

.ans-head {
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  background: linear-gradient(90deg, rgba(110, 123, 255, 0.18), rgba(52, 211, 153, 0.08));
  border: 1px solid rgba(110, 123, 255, 0.35);
  border-radius: 12px; padding: 10px 16px; margin: 16px 0 8px;
}
.ans-label { font: 600 11px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: #FFFFFF; }
.reason-line {
  font: 400 12px/1.5 var(--sans); color: var(--muted);
  border-left: 2px solid var(--sky); padding: 4px 12px; margin: 8px 0 14px;
}

/* Clip Thumbnail Cards */
.clip-card {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 16px; overflow: hidden; margin-bottom: 10px;
  transition: border-color 180ms var(--ease);
  animation: rise 260ms var(--ease);
}
.clip-card:hover { border-color: rgba(110, 123, 255, 0.45); }
.thumb-box {
  position: relative; width: 100%; aspect-ratio: 16 / 9;
  background: #0B0D14; overflow: hidden;
}
.thumb-box img { width: 100%; height: 100%; object-fit: cover; display: block; }
.thumb-fallback {
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #111524, #1A1F33);
}
.thumb-play { font-size: 26px; color: rgba(255, 255, 255, 0.55); }
.thumb-ts {
  position: absolute; bottom: 8px; right: 8px;
  font: 500 11px/1 var(--mono); color: #FFFFFF;
  background: rgba(7, 9, 13, 0.82); border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 6px; padding: 4px 7px;
}
.clip-body { padding: 14px 16px; }
.clip-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
.clip-title { font: 600 13px/1.2 var(--sans); color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.clip-text { font: 400 13px/1.55 var(--sans); color: var(--muted); margin: 0; }
.clip-bar { height: 3px; background: rgba(255, 255, 255, 0.07); border-radius: 9999px; overflow: hidden; margin-top: 10px; }
.clip-bar-fill { height: 100%; border-radius: 9999px; background: linear-gradient(90deg, var(--indigo), var(--sky)); }

/* File row (0px stagger) */
.file-row {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
  height: 42px; padding: 0 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px;
}
div[data-testid="stMarkdownContainer"]:has(.file-row),
div[data-testid="stMarkdown"]:has(.file-row),
div[data-testid="stElementContainer"]:has(.file-row) { margin-bottom: 0 !important; padding-bottom: 0 !important; line-height: 1 !important; }
.fname { font: 500 13px/1 var(--sans); color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* Timeline */
.tl-wrap { display: flex; align-items: center; gap: 10px; font: 400 11px/1 var(--mono); color: var(--dim); margin: 4px 0 14px; }
.tl-track { position: relative; flex: 1; height: 4px; background: rgba(255, 255, 255, 0.09); border-radius: 9999px; }
.tl-dot { position: absolute; top: -4px; width: 12px; height: 12px; border-radius: 50%; background: var(--sky); border: 2px solid var(--bg); transform: translateX(-50%); }

/* Runtime Footer */
.foot {
  margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--line);
  display: flex; justify-content: center; flex-wrap: wrap; gap: 6px 14px;
  font: 400 11px/1.4 var(--mono); color: var(--dim); text-align: center;
}
.foot b { color: var(--muted); font-weight: 500; }

[data-testid="stExpander"] { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 14px !important; margin-top: 10px !important; }
.stAlert { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; color: var(--ink) !important; }

@media (max-width: 640px) {
  .main .block-container { padding: 14px 12px 40px !important; }
  .hero { padding: 20px 18px; }
  .sep { display: none; }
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
            f'<span class="pill indigo">MCP · Hybrid RAG</span>'
            f'</div>'
            f'<h1>Search every frame.</h1>'
            f'<div class="chip-row" style="margin-top:14px">'
            f'<span class="pill sky">{len(local_videos)} local</span>'
            f'<span class="pill mint">Audio + Visual</span>'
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

        # Compact Apple-style Top Bar with Popover Icons (Add / Filters / Notes / Manage / Export)
        st.markdown(
            f'<div class="compact-bar">'
            f'<span class="brand"><span class="brand-gem"></span>Video Intelligence</span>'
            f'<div class="chip-row">'
            f'<span class="pill mint">{health["total_docs"]} video{"s" if health["total_docs"] > 1 else ""}</span>'
            f'<span class="pill sky">{health["total_chunks"]} chunks</span>'
            f'<span class="pill indigo">{"Hybrid RRF" if health["has_vectors"] else "BM25+"}</span>'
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
                try:
                    with st.spinner("Expanding query, searching segments, and reasoning..."):
                        candidates = retrieve_data(
                            query.strip(),
                            top_k=max(int(st.session_state.filter_top_k), 10),
                            min_score=float(st.session_state.filter_min_score),
                            document_names=active_filter,
                            mode=st.session_state.filter_mode,
                            expand=True,
                        )
                        res = answer_with_reasoning(query.strip(), candidates, history=st.session_state.history)
                    st.session_state.last_query = query.strip()
                    st.session_state.answer = res["answer"]
                    st.session_state.reasoning = res["reasoning"]
                    st.session_state.confidence = res["confidence"]
                    st.session_state.answer_provider = res["provider"]
                    st.session_state.results = res["chunks"][: int(st.session_state.filter_top_k)]
                    st.session_state.history.append({"query": query.strip(), "answer": res["answer"]})
                except Exception as e:
                    st.error(f"Search failed: {e}")

        # Reasoned Answer Card
        if st.session_state.answer:
            conf = st.session_state.confidence or "medium"
            conf_cls = "mint" if conf == "high" else "amber" if conf == "medium" else "coral"
            st.markdown(
                f'<div class="ans-head">'
                f'<span class="ans-label">Answer</span>'
                f'<div class="chip-row">'
                f'<span class="pill {conf_cls}">{conf} confidence</span>'
                f'<span class="pill sky">{_esc(st.session_state.answer_provider)}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(st.session_state.answer)
            if st.session_state.reasoning:
                st.markdown(f'<div class="reason-line"><strong>Reasoning:</strong> {_esc(st.session_state.reasoning)}</div>', unsafe_allow_html=True)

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
    st.markdown(
        f'<div class="foot">'
        f'<span>Video <b>{_esc(status["video"])}</b></span><span class="sep">|</span>'
        f'<span>Embed <b>{_esc(status["embeddings"])}</b></span><span class="sep">|</span>'
        f'<span>LLM <b>{_esc(status["llm"])}</b></span><span class="sep">|</span>'
        f'<span>Index <b>{_esc(health["embed_model"])}</b></span>'
        f'</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
