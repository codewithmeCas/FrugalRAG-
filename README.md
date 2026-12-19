# FrugalRAG

An offline Python toolkit for benchmarking and demoing retrieval-augmented Q&A on small local models. Everything runs through [Ollama](https://ollama.com) on your own machine, and the whole folder is designed to live on a USB pen drive. No cloud calls, no API keys.

It has two parts:

- **`src/run_benchmark.py`** runs every combination of PDF, retrieval method and model, then writes a CSV and two charts.
- **`src/app.py`** is a Streamlit dashboard for browsing the results and asking live questions about any PDF.

## What it measures

| Metric | How it is measured |
| --- | --- |
| Ollama RAM (MB) | Summed resident memory of every process with "ollama" in its name, via `psutil.process_iter()`, read after generation |
| Swap delta (MB) | Change in OS swap usage (`psutil.swap_memory().used`) across the generation call |
| Retrieval (ms) | Index build plus query time, median of 3 repeats |
| TTFT (ms) | Wall-clock time from sending the prompt to the first streamed token (prefill). The model is loaded beforehand so disk loading is not counted |
| Decode (tokens/s) | Ollama's own `eval_count / eval_duration` from the final stream chunk, with a chunk-count fallback |
| Grounding (0.0-1.0) | Share of the answer's word bigrams that also appear in the retrieved passages (extractive overlap) |

Retrieval methods:

- `bm25`: a built-in BM25 implementation (k1 = 1.5, b = 0.75).
- `tfidf`: scikit-learn TF-IDF with cosine similarity.
- `hybrid_rrf`: reciprocal rank fusion (k = 60) of the BM25 and TF-IDF rankings.

PDFs are split into overlapping 120-word chunks (30-word overlap), and the top 4 chunks are sent to the model. Answers use temperature 0 and a context window of 2048 tokens.

## Folder layout

```
FrugalRAG/
├── README.md
├── requirements.txt
├── .streamlit/config.toml      # turns off Streamlit usage stats (useful offline)
├── sample_docs/                # put your PDFs here
├── src/
│   ├── run_benchmark.py
│   └── app.py
├── 02_Benchmark_Results.csv    # created by the benchmark
└── 03_Charts/                  # created by the benchmark
    ├── 1_ram_vs_throughput.png
    └── 2_retrieval_ablation.png
```

All paths are resolved relative to the script files, so the project works from any drive letter or mount point. Create `sample_docs/` yourself and add at least one text-based PDF. Scanned, image-only PDFs have no extractable text and are skipped.

## Setup

1. Install Python 3.9 or newer and [Ollama](https://ollama.com).
2. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

3. Pull the models used by default (needs internet once):

   ```
   ollama pull llama3.2:1b
   ollama pull qwen2.5:1.5b
   ollama pull phi3.5
   ```

4. Make sure the Ollama server is running (`ollama serve`, or the desktop app).

### Going fully offline on a USB drive

- **Python packages:** while online, run `pip download -r requirements.txt -d wheels/`. Later, install with `pip install --no-index --find-links wheels/ -r requirements.txt`.
- **Models:** Ollama reads its model folder from the `OLLAMA_MODELS` environment variable. Point it at a folder on the drive before starting the server, for example:

  ```
  # macOS / Linux
  OLLAMA_MODELS="$PWD/models" ollama serve

  # Windows (PowerShell)
  $env:OLLAMA_MODELS = "$PWD\models"; ollama serve
  ```

  Pull the models once with that variable set so they are stored on the drive.

## Run the benchmark

From the project root:

```
python src/run_benchmark.py            # full run
python src/run_benchmark.py --quick    # smoke test, about 10 s
```

- **Full run:** all PDFs in `sample_docs/`, methods `bm25`, `tfidf`, `hybrid_rrf`, models `llama3.2:1b`, `qwen2.5:1.5b`, `phi3.5`. Models that are not installed are skipped with a warning.
- **`--quick`:** the first PDF only (first 15 pages), `llama3.2:1b`, `hybrid_rrf`, and a 48-token answer. The exact time depends on your hardware and how fast the model loads.

Optional flags: `--docs-dir`, `--models`, `--methods`, `--query`, `--top-k`, `--max-tokens`. Run `python src/run_benchmark.py --help` for details. Note that `--quick` overrides `--models` and `--methods`.

Each model is unloaded after its runs so the next model's RAM reading starts clean. The CSV is flushed after every run, so partial results survive Ctrl+C or an unplugged drive.

### CSV columns

`timestamp, pdf, model, method, num_chunks, retrieval_ms, ttft_ms, decode_tok_s, output_tokens, ollama_ram_mb, swap_delta_mb, grounding, total_s`

## Run the dashboard

From the project root:

```
streamlit run src/app.py
```

**Live Q&A tab**

1. In the sidebar, pick a PDF from `sample_docs/`, a retrieval method and an installed Ollama model.
2. Type a question and press **Run offline query**.
3. The answer streams in, and underneath it you get live retrieval time, TTFT, decode speed, elapsed time, Ollama RAM, swap change and the grounding score. The retrieved passages are listed below in an expander.

The sidebar also lets you change how many chunks the model sees and the maximum answer length. "Load model first" keeps model loading out of the TTFT number. Turn it off to see the cold-start cost.

**Benchmark results tab**

Shows a per-model, per-method summary table, the full `02_Benchmark_Results.csv`, and the two charts from `03_Charts/`. If the files are missing it tells you to run the benchmark.

## Notes and limitations

- RAM is resident memory (RSS). It can double-count pages shared between Ollama processes and can under-count memory-mapped model weights, so treat it as a good estimate rather than an exact figure.
- Swap delta is system-wide, so other programs running at the same time can affect it. Close heavy apps for cleaner numbers.
- Grounding measures how much of the answer's wording comes from the retrieved text. It does not check factual correctness.
- Small models can echo the context heavily, which pushes grounding up. Compare it together with the answer text.

## Troubleshooting

- **"Cannot reach the Ollama server":** start it with `ollama serve`.
- **Model skipped as not installed:** run `ollama pull <model>` (with `OLLAMA_MODELS` set if you keep models on the drive).
- **"No PDFs found":** add PDFs to `sample_docs/`.
- **Charts missing in the dashboard:** run the benchmark at least once.
