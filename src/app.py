#!/usr/bin/env python3
"""FrugalRAG dashboard (Streamlit, fully offline).

Run from the project root:

    streamlit run src/app.py

Tabs:
  * Live Q&A           - pick a PDF, retrieval method and local Ollama model, ask a
                         question, and watch latency, RAM and grounding update live.
  * Benchmark results  - 02_Benchmark_Results.csv plus the PNG charts in 03_Charts/.
"""

import os
import sys
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import ollama  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import run_benchmark as rb  # noqa: E402

CHART_FILES = [
    ("1_ram_vs_throughput.png", "RAM footprint vs decode throughput"),
    ("2_retrieval_ablation.png", "Retrieval ablation"),
]

st.set_page_config(page_title="FrugalRAG", page_icon="🪙", layout="wide")


# --------------------------------------------------------------------------- #
# Cached data loaders
# --------------------------------------------------------------------------- #
def list_pdfs(docs_dir):
    if not os.path.isdir(docs_dir):
        return []
    return sorted(f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf"))


@st.cache_data(show_spinner=False)
def load_chunks(pdf_path, mtime):
    """Read and chunk a PDF once. mtime is only here so edits bust the cache."""
    return rb.chunk_text(rb.load_pdf_text(pdf_path, 0))


@st.cache_data(ttl=10, show_spinner=False)
def get_installed_models():
    """Return (model names, error message). The error is '' when Ollama answered."""
    try:
        names = rb.installed_models(ollama.Client())
    except Exception as exc:
        return [], str(exc)
    chat_models = sorted(n for n in names if "embed" not in n.lower())
    return chat_models, ""


@st.cache_data(show_spinner=False)
def load_results(csv_path, mtime):
    return pd.read_csv(csv_path)


# --------------------------------------------------------------------------- #
# Live metric rendering
# --------------------------------------------------------------------------- #
def render_metrics(slot, stats, answer_text, context_chunks):
    grounding = rb.grounding_score(answer_text, context_chunks) if answer_text else 0.0
    with slot.container():
        cols = st.columns(6)
        cols[0].metric("Retrieval", "%.2f ms" % stats["retrieval_ms"])
        cols[1].metric("TTFT (prefill)", "%.0f ms" % stats["ttft_ms"] if stats["ttft_ms"] else "waiting...")
        cols[2].metric("Decode speed", "%.1f tok/s" % stats["tok_s"])
        cols[3].metric("Elapsed", "%.1f s" % stats["elapsed_s"])
        cols[4].metric("Ollama RAM", "%.0f MB" % stats["ram_mb"])
        cols[5].metric("Swap change", "%+.1f MB" % stats["swap_mb"])
        st.progress(min(max(grounding, 0.0), 1.0), text="Bigram grounding: %.3f (0.0 - 1.0)" % grounding)


def token_stream(client, model, messages, max_tokens, stats, context_chunks, slot):
    """Yield answer tokens while updating the live metrics in `stats`."""
    swap_before = rb.swap_used_mb()
    start = time.perf_counter()
    first_token_time = None
    n_chunks = 0
    pieces = []
    final_part = None

    stream = client.chat(
        model=model,
        messages=messages,
        stream=True,
        options={
            "temperature": 0,
            "seed": 0,
            "num_predict": max_tokens,
            "num_ctx": rb.NUM_CTX,
        },
        keep_alive=rb.KEEP_ALIVE,
    )
    for part in stream:
        piece = part["message"]["content"]
        if piece:
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
                stats["ttft_ms"] = (now - start) * 1000.0
            n_chunks += 1
            pieces.append(piece)
            stats["elapsed_s"] = now - start
            if n_chunks > 1 and now > first_token_time:
                stats["tok_s"] = (n_chunks - 1) / (now - first_token_time)
            if n_chunks == 1 or n_chunks % 8 == 0:
                stats["ram_mb"] = rb.ollama_ram_mb()
                stats["swap_mb"] = rb.swap_used_mb() - swap_before
            if n_chunks == 1 or n_chunks % 4 == 0:
                render_metrics(slot, stats, "".join(pieces), context_chunks)
            yield piece
        if rb.field(part, "done", False):
            final_part = part

    end = time.perf_counter()
    stats["elapsed_s"] = end - start
    stats["ram_mb"] = rb.ollama_ram_mb()
    stats["swap_mb"] = rb.swap_used_mb() - swap_before
    eval_count = rb.field(final_part, "eval_count", 0) if final_part is not None else 0
    eval_duration = rb.field(final_part, "eval_duration", 0) if final_part is not None else 0
    if eval_count and eval_duration:
        stats["tok_s"] = eval_count / (eval_duration / 1e9)
    render_metrics(slot, stats, "".join(pieces), context_chunks)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_live_qa(pdf_name, method, model, top_k, max_tokens, warm):
    question = st.text_area(
        "Your question",
        value="What are the main ideas of this document?",
        height=90,
    )
    run = st.button("Run offline query", type="primary", disabled=not (pdf_name and model))
    if not run:
        st.caption("Everything runs on this machine through your local Ollama server.")
        return
    if not question.strip():
        st.warning("Type a question first.")
        return

    pdf_path = os.path.join(rb.DOCS_DIR, pdf_name)
    with st.spinner("Reading %s ..." % pdf_name):
        chunks = load_chunks(pdf_path, os.path.getmtime(pdf_path))
    if not chunks:
        st.error("No extractable text in this PDF (it may be a scanned document).")
        return

    top_idx, retrieval_ms = rb.timed_retrieve(method, chunks, question, top_k)
    context_chunks = [chunks[i] for i in top_idx]
    messages = rb.build_messages(context_chunks, question)
    client = ollama.Client()

    if warm:
        with st.spinner("Loading %s into memory (not timed) ..." % model):
            try:
                rb.warm_up(client, model)
            except Exception as exc:
                st.error("Could not load %s: %s" % (model, exc))
                return

    st.subheader("Answer")
    answer_box = st.container()
    st.subheader("Live metrics")
    metrics_slot = st.empty()

    stats = {
        "retrieval_ms": retrieval_ms,
        "ttft_ms": 0.0,
        "tok_s": 0.0,
        "elapsed_s": 0.0,
        "ram_mb": rb.ollama_ram_mb(),
        "swap_mb": 0.0,
    }
    render_metrics(metrics_slot, stats, "", context_chunks)

    try:
        with answer_box:
            st.write_stream(
                token_stream(client, model, messages, max_tokens, stats, context_chunks, metrics_slot)
            )
    except Exception as exc:
        st.error("Generation failed: %s" % exc)
        return

    with st.expander("Retrieved passages (%d chunks via %s)" % (len(context_chunks), method)):
        for i, chunk in enumerate(context_chunks, start=1):
            st.markdown("**[%d]** %s" % (i, chunk))


def tab_results():
    if not os.path.isfile(rb.CSV_PATH):
        st.info("No results yet. Run `python src/run_benchmark.py` (or add `--quick`) from the project root.")
    else:
        df = load_results(rb.CSV_PATH, os.path.getmtime(rb.CSV_PATH))
        st.subheader("Summary (mean per model and method)")
        metric_cols = [
            "retrieval_ms", "ttft_ms", "decode_tok_s", "ollama_ram_mb", "swap_delta_mb", "grounding",
        ]
        present = [c for c in metric_cols if c in df.columns]
        if present and {"model", "method"}.issubset(df.columns):
            summary = df.groupby(["model", "method"], as_index=False)[present].mean().round(3)
            st.dataframe(summary, use_container_width=True, hide_index=True)
        st.subheader("All runs - 02_Benchmark_Results.csv")
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Charts")
    shown = 0
    cols = st.columns(2)
    for filename, caption in CHART_FILES:
        path = os.path.join(rb.CHARTS_DIR, filename)
        if os.path.isfile(path):
            cols[shown % 2].image(path, caption=caption, use_container_width=True)
            shown += 1
    if shown == 0:
        st.info("No charts found in 03_Charts/ yet. The benchmark script creates them.")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main():
    st.title("FrugalRAG")
    st.caption("Offline retrieval-augmented Q&A and benchmarks on small local models.")

    pdfs = list_pdfs(rb.DOCS_DIR)
    models, ollama_error = get_installed_models()

    with st.sidebar:
        st.header("Setup")
        if ollama_error:
            st.error("Ollama is not reachable. Start it with `ollama serve`.\n\n" + ollama_error)
        elif not models:
            st.warning("Ollama is running but has no chat models. Try `ollama pull llama3.2:1b`.")
        else:
            st.success("Ollama connected (%d model(s))" % len(models))

        if pdfs:
            pdf_name = st.selectbox("PDF in sample_docs/", pdfs)
        else:
            pdf_name = None
            st.warning("No PDFs found in sample_docs/.")

        method = st.selectbox("Retrieval method", rb.ALL_METHODS, index=rb.ALL_METHODS.index("hybrid_rrf"))

        model = None
        if models:
            default_index = 0
            for i, name in enumerate(models):
                if name.split(":")[0] in [m.split(":")[0] for m in rb.ALL_MODELS]:
                    default_index = i
                    break
            model = st.selectbox("Ollama model", models, index=default_index)

        top_k = st.slider("Chunks given to the model", 1, 8, 4)
        max_tokens = st.slider("Max answer tokens", 16, 512, rb.FULL_MAX_TOKENS, step=16)
        warm = st.checkbox("Load model first (untimed)", value=True,
                           help="Keeps model loading time out of the TTFT number.")

    tab_qa, tab_bench = st.tabs(["Live Q&A", "Benchmark results"])
    with tab_qa:
        tab_live_qa(pdf_name, method, model, top_k, max_tokens, warm)
    with tab_bench:
        tab_results()


main()
