"""Production test suite & retrieval benchmark for Video Intelligence RAG."""

import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mcp_server
import rag.store as store
from config import safe_filename, safe_output_path, safe_resolve_child
from rag.ingest import chunk_segments
from rag.retriever import highlight_terms_html
from utils.video_utils import format_timestamp
from utils.youtube_utils import extract_youtube_id


def test_security_path_safety():
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        assert safe_filename("../../evil<script>.mp4") == "evil_script_.mp4"
        assert safe_filename("   ...  ") == "file"

        for bad in ("../../etc/passwd", "/etc/passwd", "sub/../secret.mp4", "bad\x00.mp4"):
            try:
                safe_resolve_child(base, bad)
                raise AssertionError(f"Expected ValueError for {bad}")
            except ValueError:
                pass

        good = safe_resolve_child(base, "demo.mp4")
        assert good.parent == base.resolve()

        out = safe_output_path(base, "notes_ok.md", "fallback.md")
        assert out.parent == base.resolve()


def test_xss_highlighting():
    raw = '<script>alert("xss")</script> gradient descent optimizes neural networks'
    out = highlight_terms_html(raw, "gradient descent")
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert '<mark class="qhl">gradient</mark>' in out
    assert '<mark class="qhl">descent</mark>' in out


def test_chunking_and_formatting():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(75.4) == "01:15"
    assert format_timestamp(3723) == "1:02:03"

    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("javascript:alert(1)") is None

    segs = [
        {"start_time": 0, "end_time": 20, "text": "Part one covers tokenization."},
        {"start_time": 20, "end_time": 42, "text": "Part two covers embeddings."},
        {"start_time": 42, "end_time": 65, "text": "Part three covers attention."},
    ]
    chunks = chunk_segments(segs, window_sec=45, overlap_sec=10)
    assert len(chunks) == 2
    assert chunks[0]["start_time"] == 0
    assert chunks[1]["end_time"] == 65


def test_atomic_store_cache_merge_and_benchmark():
    orig_c, orig_e = store._CHUNKS_FILE, store._EMBED_FILE
    try:
        with tempfile.TemporaryDirectory() as td:
            store._CHUNKS_FILE = pathlib.Path(td) / "chunks.json"
            store._EMBED_FILE = pathlib.Path(td) / "embeddings.npz"
            store._CACHE["sig"] = None

            corpus = [
                # (doc, start, end, text, vec)
                ("ml_course.mp4", 0, 30, "Gradient descent minimizes the loss function by updating weights iteratively.", [1.0, 0.1, 0.0, 0.0]),
                ("ml_course.mp4", 25, 55, "Learning rate scheduling prevents gradient descent from diverging.", [0.95, 0.2, 0.0, 0.0]),
                ("transformers.mp4", 0, 30, "Multi-head self-attention lets tokens attend to distant context in parallel.", [0.0, 0.1, 1.0, 0.0]),
                ("systems.mp4", 0, 30, "Redis token bucket rate limiting protects APIs from sudden traffic spikes.", [0.0, 0.0, 0.1, 1.0]),
                ("ml_course.mp4", 120, 150, "Overfitting occurs when a model memorizes training noise; dropout helps.", [0.6, 0.8, 0.0, 0.0]),
            ]
            # Group by doc
            by_doc = {}
            for doc, s, e, txt, vec in corpus:
                by_doc.setdefault(doc, ([], []))[0].append({"start_time": s, "end_time": e, "text": txt})
                by_doc[doc][1].append(vec)
            for doc, (cks, vecs) in by_doc.items():
                assert store.upsert_document(doc, cks, vecs, embed_model="bench-4d", provider="test") == len(cks)

            health = store.get_index_health()
            assert health["total_docs"] == 3 and health["total_chunks"] == 5 and health["has_vectors"]

            # Measure lexical vs hybrid RRF recall@1 and query latency (with mtime cache)
            queries = [
                ("gradient descent learning rate", "ml_course.mp4", [1.0, 0.15, 0.0, 0.0]),
                ("parallel context attention mechanism", "transformers.mp4", [0.0, 0.1, 0.99, 0.0]),
                ("api traffic protection", "systems.mp4", [0.0, 0.0, 0.1, 0.99]),
                ("prevent model memorizing training data", "ml_course.mp4", [0.58, 0.81, 0.0, 0.0]),
            ]
            lex_hit = hyb_hit = 0
            t0 = time.perf_counter()
            for q, expected, qv in queries:
                r_lex = store.search_hybrid(q, mode="lexical", top_k=3)
                r_hyb = store.search_hybrid(q, query_vector=qv, query_embed_model="bench-4d", mode="hybrid", top_k=3)
                if r_lex and r_lex[0]["document_name"] == expected:
                    lex_hit += 1
                if r_hyb and r_hyb[0]["document_name"] == expected:
                    hyb_hit += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000

            # Distinct overlapping-by-5s clips should STAY separate (not collapse into 1 blob!)
            gd = store.search_hybrid("gradient descent", query_vector=[1.0, 0.15, 0.0, 0.0], query_embed_model="bench-4d", top_k=5)
            assert len(gd) >= 2, f"Expected separate clips, got {len(gd)}"
            assert gd[0]["match_type"] == "hybrid"

            # Stemming check: 'goals'/'goal' and 'scoring'/'scored' normalize identically
            assert store.tokenize("goals scored") == store.tokenize("goal scoring")

            # Re-embed replacement check
            store.replace_all_embeddings([[0.1, 0.2, 0.3, 0.4]] * 5, "bench-v2")
            assert store.get_index_health()["embed_model"] == "bench-v2"

            # Delete doc check
            assert store.delete_document("systems.mp4") == 1
            assert store.get_index_health()["total_docs"] == 2

            print(
                f"BENCHMARK: Lexical R@1={lex_hit}/{len(queries)}, "
                f"Hybrid RRF R@1={hyb_hit}/{len(queries)}, "
                f"8 cached queries in {elapsed_ms:.2f}ms"
            )
            assert hyb_hit >= lex_hit and hyb_hit == len(queries)
    finally:
        store._CHUNKS_FILE, store._EMBED_FILE = orig_c, orig_e
        store._CACHE["sig"] = None


def test_mcp_server_tools():
    assert mcp_server.index_health_tool() is not None
    bad_clip = mcp_server.show_video_tool("../../secret.mp4", 0, 5)
    assert "blocked" in bad_clip.lower() or "failed" in bad_clip.lower()
    assert mcp_server.retrieve_data_tool("", top_k=999, min_score=5.0) == []


if __name__ == "__main__":
    test_security_path_safety()
    test_xss_highlighting()
    test_chunking_and_formatting()
    test_atomic_store_cache_merge_and_benchmark()
    test_mcp_server_tools()
    print("ALL PRODUCTION TESTS PASSED")
