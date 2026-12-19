#!/usr/bin/env python3
"""FrugalRAG benchmark runner.

Runs every (model x PDF x retrieval method) combination against a local Ollama
server and records:

  * ollama_ram_mb    - resident RAM of all background Ollama processes (psutil)
  * swap_delta_mb    - change in OS swap usage during the generation call
  * retrieval_ms     - index build + query time (median of 3 repeats)
  * ttft_ms          - prefill time-to-first-token (wall clock)
  * decode_tok_s     - decode throughput in tokens per second
  * grounding        - extractive bigram overlap of answer vs retrieved text (0.0-1.0)

Everything is resolved relative to this file, so the whole folder can live on a
USB pen drive:

    <root>/sample_docs/               input PDFs
    <root>/02_Benchmark_Results.csv   results
    <root>/03_Charts/                 1_ram_vs_throughput.png, 2_retrieval_ablation.png

Usage:
    python src/run_benchmark.py            # full run
    python src/run_benchmark.py --quick    # 1 PDF + llama3.2:1b + hybrid_rrf
"""

import argparse
import csv
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import ollama  # noqa: E402
import psutil  # noqa: E402
from pypdf import PdfReader  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths (all relative to this file, never to the current working directory)
# --------------------------------------------------------------------------- #
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
DOCS_DIR = os.path.join(ROOT_DIR, "sample_docs")
CSV_PATH = os.path.join(ROOT_DIR, "02_Benchmark_Results.csv")
CHARTS_DIR = os.path.join(ROOT_DIR, "03_Charts")

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
ALL_METHODS = ["bm25", "tfidf", "hybrid_rrf"]
ALL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b", "phi3.5"]
DEFAULT_QUERY = "Summarize the main purpose, key ideas and important findings of this document."

CHUNK_WORDS = 120
CHUNK_OVERLAP = 30
RRF_K = 60
RETRIEVAL_REPEATS = 3
NUM_CTX = 2048
KEEP_ALIVE = "10m"

QUICK_MAX_TOKENS = 48
QUICK_MAX_PAGES = 15
FULL_MAX_TOKENS = 200

CSV_FIELDS = [
    "timestamp",
    "pdf",
    "model",
    "method",
    "num_chunks",
    "retrieval_ms",
    "ttft_ms",
    "decode_tok_s",
    "output_tokens",
    "ollama_ram_mb",
    "swap_delta_mb",
    "grounding",
    "total_s",
]

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were will with which what who how why when where can do does".split()
)

WORD_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(message):
    print(message, flush=True)


def warn(message):
    print("WARNING: " + message, file=sys.stderr, flush=True)


def field(obj, key, default=None):
    """Read obj[key] from either a dict or an ollama response object."""
    try:
        value = obj[key]
    except (KeyError, TypeError, AttributeError, IndexError):
        return default
    return default if value is None else value


def tokenize(text):
    """Lowercase word tokens without stopwords (used for retrieval only)."""
    return [t for t in WORD_RE.findall(text.lower()) if t not in STOPWORDS]


def bigrams(text):
    """Plain lowercase word bigrams (no stopword removal) for grounding."""
    toks = WORD_RE.findall(text.lower())
    return list(zip(toks, toks[1:]))


# --------------------------------------------------------------------------- #
# PDF loading and chunking
# --------------------------------------------------------------------------- #
def load_pdf_text(path, max_pages=0):
    """Extract text from a PDF. Returns '' if it is unreadable or scanned."""
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return ""
        parts = []
        for page_number, page in enumerate(reader.pages):
            if max_pages and page_number >= max_pages:
                break
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                continue
        return re.sub(r"\s+", " ", " ".join(parts)).strip()
    except Exception as exc:
        warn("could not read %s: %s" % (os.path.basename(path), exc))
        return ""


def chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split text into overlapping word windows, dropping chunks with no tokens."""
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if not window:
            break
        chunk = " ".join(window)
        if tokenize(chunk):
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval: bm25, tfidf, hybrid_rrf
# --------------------------------------------------------------------------- #
def bm25_scores(chunks, query, k1=1.5, b=0.75):
    chunk_tokens = [tokenize(c) for c in chunks]
    n_docs = len(chunk_tokens)
    scores = np.zeros(n_docs, dtype=float)
    if n_docs == 0:
        return scores
    avg_len = (sum(len(t) for t in chunk_tokens) / n_docs) or 1.0
    doc_freq = Counter()
    for toks in chunk_tokens:
        doc_freq.update(set(toks))
    query_terms = set(tokenize(query))
    for i, toks in enumerate(chunk_tokens):
        tf = Counter(toks)
        length = len(toks)
        total = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            total += idf * freq * (k1 + 1.0) / (freq + k1 * (1.0 - b + b * length / avg_len))
        scores[i] = total
    return scores


def tfidf_scores(chunks, query):
    if not chunks:
        return np.zeros(0, dtype=float)
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
    )
    try:
        matrix = vectorizer.fit_transform(chunks)
    except ValueError:  # empty vocabulary
        return np.zeros(len(chunks), dtype=float)
    query_vec = vectorizer.transform([query])
    return np.asarray((matrix @ query_vec.T).todense()).ravel()


def ranking(scores):
    """Chunk indices sorted best-first (stable, so ties keep document order)."""
    return [int(i) for i in np.argsort(-scores, kind="stable")]


def rrf_fuse(rank_lists, k=RRF_K):
    fused = defaultdict(float)
    for ranks in rank_lists:
        for position, idx in enumerate(ranks):
            fused[idx] += 1.0 / (k + position + 1)
    return sorted(fused, key=lambda i: -fused[i])


def retrieve(method, chunks, query, top_k):
    if method == "bm25":
        order = ranking(bm25_scores(chunks, query))
    elif method == "tfidf":
        order = ranking(tfidf_scores(chunks, query))
    elif method == "hybrid_rrf":
        order = rrf_fuse([ranking(bm25_scores(chunks, query)), ranking(tfidf_scores(chunks, query))])
    else:
        raise ValueError("unknown retrieval method: " + method)
    return order[:top_k]


def timed_retrieve(method, chunks, query, top_k):
    """Return (top chunk indices, median retrieval time in ms)."""
    timings = []
    result = []
    for _ in range(RETRIEVAL_REPEATS):
        start = time.perf_counter()
        result = retrieve(method, chunks, query, top_k)
        timings.append((time.perf_counter() - start) * 1000.0)
    return result, statistics.median(timings)


# --------------------------------------------------------------------------- #
# System measurements
# --------------------------------------------------------------------------- #
def ollama_ram_mb():
    """Total resident memory (MB) of every process whose name contains 'ollama'."""
    total = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" not in name:
                continue
            mem = proc.info.get("memory_info")
            if mem is not None:
                total += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total / (1024.0 * 1024.0)


def swap_used_mb():
    return psutil.swap_memory().used / (1024.0 * 1024.0)


def grounding_score(answer, context_chunks):
    """Fraction of answer bigrams that also occur in the retrieved chunks (0.0-1.0)."""
    answer_bigrams = bigrams(answer)
    if not answer_bigrams:
        return 0.0
    context_bigrams = set()
    for chunk in context_chunks:
        context_bigrams.update(bigrams(chunk))
    hits = sum(1 for bg in answer_bigrams if bg in context_bigrams)
    return hits / len(answer_bigrams)


# --------------------------------------------------------------------------- #
# Ollama helpers
# --------------------------------------------------------------------------- #
def installed_models(client):
    response = client.list()
    names = []
    for item in field(response, "models", []):
        name = field(item, "model") or field(item, "name")
        if name:
            names.append(name)
    return names


def resolve_model(wanted, installed):
    """Match 'phi3.5' to 'phi3.5:latest' etc. Returns None if not installed."""
    if wanted in installed:
        return wanted
    if ":" not in wanted:
        for name in installed:
            if name.split(":")[0] == wanted:
                return name
    return None


def warm_up(client, model):
    """Load the model into memory so TTFT measures prefill, not disk loading."""
    client.chat(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        options={"num_predict": 1, "num_ctx": NUM_CTX, "temperature": 0},
        keep_alive=KEEP_ALIVE,
    )


def unload(client, model):
    try:
        client.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass


def build_messages(context_chunks, query):
    context = "\n\n".join("[%d] %s" % (i + 1, c) for i, c in enumerate(context_chunks))
    return [
        {
            "role": "system",
            "content": "Answer using only the provided context. Be concise and factual.",
        },
        {"role": "user", "content": "Context:\n%s\n\nQuestion: %s" % (context, query)},
    ]


def generate(client, model, messages, max_tokens):
    """Stream one answer and return timing, throughput, RAM and swap numbers."""
    swap_before = swap_used_mb()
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
            "num_ctx": NUM_CTX,
        },
        keep_alive=KEEP_ALIVE,
    )
    for part in stream:
        piece = part["message"]["content"]
        if piece:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            n_chunks += 1
            pieces.append(piece)
        if field(part, "done", False):
            final_part = part
    end = time.perf_counter()

    ram_mb = ollama_ram_mb()
    swap_delta = swap_used_mb() - swap_before

    if first_token_time is None:
        raise RuntimeError("model returned no tokens")

    eval_count = field(final_part, "eval_count", 0) if final_part is not None else 0
    eval_duration = field(final_part, "eval_duration", 0) if final_part is not None else 0
    if eval_count and eval_duration:
        tokens_per_sec = eval_count / (eval_duration / 1e9)
        output_tokens = int(eval_count)
    else:
        decode_time = end - first_token_time
        tokens_per_sec = (n_chunks - 1) / decode_time if n_chunks > 1 and decode_time > 0 else 0.0
        output_tokens = n_chunks

    return {
        "answer": "".join(pieces),
        "ttft_ms": (first_token_time - start) * 1000.0,
        "decode_tok_s": tokens_per_sec,
        "output_tokens": output_tokens,
        "ollama_ram_mb": ram_mb,
        "swap_delta_mb": swap_delta,
        "total_s": end - start,
    }


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def chart_ram_vs_throughput(rows, path):
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, model in enumerate(models):
        pts = [r for r in rows if r["model"] == model]
        color = colors[i % len(colors)]
        ax.scatter(
            [r["ollama_ram_mb"] for r in pts],
            [r["decode_tok_s"] for r in pts],
            color=color,
            alpha=0.35,
            s=35,
        )
        mean_ram = statistics.mean(r["ollama_ram_mb"] for r in pts)
        mean_tps = statistics.mean(r["decode_tok_s"] for r in pts)
        ax.scatter(
            [mean_ram], [mean_tps], color=color, marker="*", s=320,
            edgecolors="black", linewidths=0.8, label=model, zorder=3,
        )
        ax.annotate(
            model, (mean_ram, mean_tps), textcoords="offset points",
            xytext=(8, 8), fontsize=9,
        )
    ax.set_xlabel("Background Ollama RAM (MB)")
    ax.set_ylabel("Decode throughput (tokens/sec)")
    ax.set_title("FrugalRAG: RAM footprint vs decode throughput\n(stars = per-model mean)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Model", loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_retrieval_ablation(rows, path):
    methods = [m for m in ALL_METHODS if any(r["method"] == m for r in rows)]
    mean_ms = [statistics.mean(r["retrieval_ms"] for r in rows if r["method"] == m) for m in methods]
    mean_grounding = [statistics.mean(r["grounding"] for r in rows if r["method"] == m) for m in methods]
    colors = plt.cm.Set2(np.linspace(0, 1, 8))[: len(methods)]

    fig, (ax_ms, ax_ground) = plt.subplots(1, 2, figsize=(10, 4.8))

    bars = ax_ms.bar(methods, mean_ms, color=colors, edgecolor="black")
    ax_ms.bar_label(bars, fmt="%.2f", padding=3)
    ax_ms.set_ylabel("Retrieval time (ms, lower is better)")
    ax_ms.set_title("Retrieval latency")
    ax_ms.grid(True, axis="y", alpha=0.3)

    bars = ax_ground.bar(methods, mean_grounding, color=colors, edgecolor="black")
    ax_ground.bar_label(bars, fmt="%.3f", padding=3)
    ax_ground.set_ylim(0.0, 1.05)
    ax_ground.set_ylabel("Bigram grounding (0-1, higher is better)")
    ax_ground.set_title("Answer grounding")
    ax_ground.grid(True, axis="y", alpha=0.3)

    fig.suptitle("FrugalRAG: retrieval ablation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description="FrugalRAG offline Ollama benchmark")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke test: first PDF only, llama3.2:1b, hybrid_rrf, short answer (~10s)",
    )
    parser.add_argument("--docs-dir", default=DOCS_DIR, help="folder with PDFs (default: <root>/sample_docs)")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, help="Ollama models to test")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS, help="retrieval methods")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="question asked about every PDF")
    parser.add_argument("--top-k", type=int, default=4, help="chunks passed to the model")
    parser.add_argument("--max-tokens", type=int, default=None, help="max generated tokens per run")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.quick:
        models = ["llama3.2:1b"]
        methods = ["hybrid_rrf"]
        max_tokens = args.max_tokens or QUICK_MAX_TOKENS
        max_pages = QUICK_MAX_PAGES
    else:
        models = args.models
        methods = args.methods
        max_tokens = args.max_tokens or FULL_MAX_TOKENS
        max_pages = 0
    top_k = max(1, args.top_k)

    docs_dir = os.path.abspath(args.docs_dir)
    if not os.path.isdir(docs_dir):
        warn("docs folder not found: " + docs_dir)
        return 1
    pdf_names = sorted(f for f in os.listdir(docs_dir) if f.lower().endswith(".pdf"))
    if not pdf_names:
        warn("no PDF files found in " + docs_dir)
        return 1
    if args.quick:
        pdf_names = pdf_names[:1]

    client = ollama.Client()
    try:
        installed = installed_models(client)
    except Exception as exc:
        warn("cannot reach the Ollama server (%s). Start it first with `ollama serve`." % exc)
        return 1

    resolved = []
    for wanted in models:
        name = resolve_model(wanted, installed)
        if name is None:
            warn("model '%s' is not installed, skipping (try: ollama pull %s)" % (wanted, wanted))
        else:
            resolved.append((wanted, name))
    if not resolved:
        warn("none of the requested models are installed.")
        return 1

    # Read and chunk each PDF once.
    corpus = {}
    for pdf_name in pdf_names:
        text = load_pdf_text(os.path.join(docs_dir, pdf_name), max_pages)
        chunks = chunk_text(text)
        if not chunks:
            warn("%s has no extractable text (scanned PDF?), skipping" % pdf_name)
            continue
        corpus[pdf_name] = chunks
    if not corpus:
        warn("no readable PDFs to benchmark.")
        return 1

    total_runs = len(resolved) * len(corpus) * len(methods)
    log("FrugalRAG benchmark: %d model(s) x %d PDF(s) x %d method(s) = %d run(s)%s"
        % (len(resolved), len(corpus), len(methods), total_runs, "  [quick mode]" if args.quick else ""))

    rows = []
    run_number = 0
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        csv_file.flush()

        try:
            for wanted, model in resolved:
                try:
                    log("\nLoading %s ..." % wanted)
                    warm_up(client, model)
                except Exception as exc:
                    warn("could not load %s: %s" % (wanted, exc))
                    run_number += len(corpus) * len(methods)
                    continue

                for pdf_name, chunks in corpus.items():
                    for method in methods:
                        run_number += 1
                        log("[%d/%d] %s | %s | %s" % (run_number, total_runs, wanted, pdf_name, method))
                        try:
                            top_idx, retrieval_ms = timed_retrieve(method, chunks, args.query, top_k)
                            context_chunks = [chunks[i] for i in top_idx]
                            result = generate(client, model, build_messages(context_chunks, args.query), max_tokens)
                            row = {
                                "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "pdf": pdf_name,
                                "model": wanted,
                                "method": method,
                                "num_chunks": len(chunks),
                                "retrieval_ms": round(retrieval_ms, 3),
                                "ttft_ms": round(result["ttft_ms"], 2),
                                "decode_tok_s": round(result["decode_tok_s"], 2),
                                "output_tokens": result["output_tokens"],
                                "ollama_ram_mb": round(result["ollama_ram_mb"], 1),
                                "swap_delta_mb": round(result["swap_delta_mb"], 2),
                                "grounding": round(grounding_score(result["answer"], context_chunks), 4),
                                "total_s": round(result["total_s"], 2),
                            }
                        except Exception as exc:
                            warn("run failed: %s" % exc)
                            continue
                        writer.writerow(row)
                        csv_file.flush()
                        rows.append(row)
                        log("    retrieval %.2f ms | TTFT %.0f ms | %.1f tok/s | RAM %.0f MB | swap %+.1f MB | grounding %.3f"
                            % (row["retrieval_ms"], row["ttft_ms"], row["decode_tok_s"],
                               row["ollama_ram_mb"], row["swap_delta_mb"], row["grounding"]))

                unload(client, model)  # free RAM before the next model is measured
        except KeyboardInterrupt:
            warn("interrupted - saving what has been collected so far")
            unload(client, model)

    if not rows:
        warn("no successful runs, so no charts were made.")
        return 1

    os.makedirs(CHARTS_DIR, exist_ok=True)
    chart_ram_vs_throughput(rows, os.path.join(CHARTS_DIR, "1_ram_vs_throughput.png"))
    chart_retrieval_ablation(rows, os.path.join(CHARTS_DIR, "2_retrieval_ablation.png"))

    log("\nDone. %d run(s) recorded." % len(rows))
    log("  CSV:    " + CSV_PATH)
    log("  Charts: " + CHARTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
