---
title: Video Intelligence — MCP RAG
emoji: 🎥
colorFrom: red
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
---

# Video Intelligence — Ragie-Free Hybrid Video RAG & MCP Platform

Multimodal video search, timestamped Q&A, clip cutting, and structured note generation — **zero Ragie dependency**.

## Architecture

| Layer | Implementation |
|---|---|
| **Video & Audio Indexing** | **Gemini 2.5 Flash** (native audio + visual frames) → fallback **Groq Whisper `large-v3-turbo`** → **OpenAI `whisper-1`** |
| **YouTube Fast-Path** | **`youtube-transcript-api`** instant timestamped captions (zero key required) + optional `yt-dlp` MP4 download |
| **Chunking** | Overlapping sliding windows (`45s` / `10s` overlap) preserving exact `[MM:SS]` timestamps |
| **Retrieval** | Local **Okapi BM25 + dense cosine embeddings** (`numpy`) fused with **Reciprocal Rank Fusion (RRF)** |
| **Answers & Notes** | Grounded LLM synthesis with inline `[MM:SS]` citations (Gemini / Groq / OpenAI + extractive fallback) |
| **MCP Server** | `mcp_server.py` (FastMCP) exposing 7 tools over the same hybrid engine |

## API Keys (all optional for YouTube caption search)

Copy `.env.example` to `.env` (or add in **Streamlit Community Cloud → Secrets**):

```toml
GEMINI_API_KEY = "your_key"   # Recommended (free tier): native video+audio, embeddings, Q&A
GROQ_API_KEY = "your_key"     # Optional (free tier): fast Whisper + Llama 3.3
OPENAI_API_KEY = "your_key"   # Optional: Whisper, text-embedding-3-small, GPT-4o-mini
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run the MCP server (stdio):

```bash
python mcp_server.py
```

## Deployment

Recommended: **Streamlit Community Cloud** (`share.streamlit.io` → `prathik-05/MCP-Powered-Video-RAG` → `main` → `streamlit_app.py`).  
`packages.txt` installs `ffmpeg` automatically. Because inference runs through cloud APIs + pure-numpy hybrid search, memory usage stays tiny on the free tier.

*(For persistent disk storage across restarts or a remote HTTP MCP endpoint, deploy the included `Dockerfile` on Hugging Face Spaces, Render, or Railway with a volume.)*
