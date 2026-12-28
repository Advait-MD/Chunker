# APEX: local RAG with hybrid retrieval, measured

APEX answers questions over your own documents, with citations, using only models that run on your machine through [Ollama](https://ollama.com/). Every pipeline stage was added one at a time and measured on five public benchmarks and a small custom set. RAPTOR summary trees did not help, so they are switched off.

> **⚠️ Results under re-measurement (28 December 2026).** An indexing bug was found after these numbers were published: the document passages were embedded with an older Ollama version than the benchmark questions, which made vector search look much worse than it is. The retrieval and answer results on this page and in the linked results file are being measured again on a corrected index. **Please don't rely on them until this notice is removed**, including the comparisons between vector search, hybrid search, the reranker and RAPTOR.

> **📊 All results: [docs/RESULTS_UPTO_M5.md](docs/RESULTS_UPTO_M5.md).** Every number on this page comes from that file, which says how each one was measured and which run it came from.

## Results so far (milestones M0–M5)

Measured 28 December 2026 on a laptop, with `qwen2.5:7b` writing the answers.

| Metric | Result |
| --- | --- |
| Recall@5 (936 questions) | Vector only 52.9%, BM25 only 85.0%, **hybrid 85.9%** |
| Recall@5 with the reranker (392-question subset) | Hybrid 82.4% → **90.8%** |
| MRR (936 questions) | Vector only 0.39, BM25 only 0.72, **hybrid 0.73** |
| Corpus | 350 long documents + 9,604 Wikipedia paragraphs = **18,830 chunks** |
| Retrieval time, hybrid | p50 **14 ms**, p95 **30 ms** (query embedding adds about 66 ms at p50) |
| Full answer time, hybrid | p50 **15.7 s**, p95 **25.8 s** |
| Full answer time, hybrid + reranker | p50 **23.2 s**, p95 **49.1 s** |
| Tests | **92 pass**, 76% line coverage of `apex/` |

Recall@5 here is the share of questions with at least one correct chunk in the top 5.

### What helped and what didn't

- **Hybrid search beats vector search by 33 points of Recall@5.** Nearly all of that comes from BM25: hybrid is only 0.9 points ahead of BM25 alone, which is not significant (p = 0.32).
- **The cross-encoder reranker helps retrieval most after BM25**, but it is slow on a CPU: 7.4 s at p50.
- **RAPTOR summary trees lowered recall, so they are off by default.** On 270 questions that need two or more passages, the share of needed passages in the top 5 fell from 63.9% to 58.6%. Answer scores showed no significant gain either. Details: [docs/M4_RAPTOR_REPORT.md](docs/M4_RAPTOR_REPORT.md).
- **The evidence filter and answer check (M5) are mixed.** Automatically scored answers that are right *and* supported rose from 30.5% to 35.2%, while answers that are right slipped from 46.6% to 45.1%.

### Limits

- **Answers are right about half the time.** In a sample of 60 answers, 28 were right and 23 were right and supported by the retrieved text. Those verdicts are an AI reading, not yet a human check: [docs/HANDCHECK_M5_60.csv](docs/HANDCHECK_M5_60.csv).
- **Multi-hop questions are the weak spot.** Hybrid search puts *every* needed passage in the top 5 for only 41.9% of questions.
- **Not built yet:** query routing (M6), multi-hop retrieval (M7), the full system (M8) and conversation memory (M9).

## How it works

```mermaid
flowchart LR
    D["PDF, Markdown,<br/>HTML, text"] --> C["Chunks<br/>(400 tokens, 50 overlap)"]
    C --> V["Vector index<br/>nomic-embed-text + FAISS IVF"]
    C --> B["BM25 index"]
    Q["Question"] --> V & B
    V & B --> F["Weighted fusion<br/>0.3 vector + 0.7 BM25"]
    F --> R["Cross-encoder rerank<br/>top 20 → top 5"]
    R --> E["Evidence filter and<br/>sufficiency check (M5)"]
    E --> G["Answer with citations<br/>qwen2.5:7b"]
    G --> N["Citation check<br/>NLI model (M5)"]
```

| Stage | Code | Config |
| --- | --- | --- |
| Vector-only baseline | `apex/retrieve/dense.py` | `configs/base.yaml` |
| Hybrid search | `apex/retrieve/hybrid.py`, `fusion.py` | `configs/ablations/row2_hybrid.yaml` |
| Hybrid + reranker | `apex/retrieve/rerank.py` | `configs/ablations/row4_rerank.yaml` |
| M5: filter and answer check | `apex/filter/`, `apex/generate/verifier.py` | `configs/ablations/row5e_margin.yaml` |
| RAPTOR tree (off by default) | `apex/index/raptor.py` | `configs/ablations/row3_raptor.yaml` |

If the evidence looks too weak, the M5 setup rewrites the question once, then declines to answer. Every answer also writes a trace with the timing and output of each stage.

## Quick start

You need Python 3.10+ and [Ollama](https://ollama.com/) running.

```powershell
git clone -b advait-feature-1 https://github.com/Advait-MD/Chunker.git
cd Chunker
pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Index your own documents, then ask a question:

```powershell
python -m apex.api.cli ingest path\to\your\documents
python -m apex.api.cli --config configs/ablations/row2_hybrid.yaml query "Your question"
```

To use the reranker or the M5 setup, download their models once and pass that config instead:

```powershell
python scripts/fetch_reranker.py
python scripts/fetch_nli.py
python -m apex.api.cli --config configs/ablations/row5e_margin.yaml query "Your question"
```

There is also an HTTP API with `POST /query` and `GET /health`:

```powershell
python -m uvicorn apex.api.server:app --port 8000
```

## Check the numbers

Recompute the retrieval, latency, RAPTOR and answer-score figures from the runs saved in `results/`. This needs no models:

```powershell
python scripts/results_upto_m5.py
```

Run the tests, which use a fake Ollama:

```powershell
pytest
```

Re-run the benchmarks from scratch:

```powershell
python scripts/fetch_benchmarks.py
python -m apex.eval.suite index qasper musique quality hotpotqa 2wiki
python -m apex.eval.suite run --config configs/ablations/row4_rerank.yaml --split test
```

The benchmarks are QASPER, QuALITY, MuSiQue, HotpotQA and 2WikiMultihopQA. The custom set asks about four commercial books, which are **not included** because they are copyrighted. To re-run it you need your own copies.

## Repository layout

| Path | Contents |
| --- | --- |
| `apex/` | The current system: ingestion, indexes, retrieval, filter, generation, evaluation, API |
| `configs/` | `base.yaml` plus one overlay for each setup that was measured |
| `results/` | Saved per-question results and traces for every run |
| `docs/` | Results, and design notes for each milestone (`M1_NOTES.md` to `M5_NOTES.md`) |
| `tests/` | Unit and integration tests |
| `scripts/` | Model and benchmark downloads, and one-off measurements |

### The earlier prototype

`main.py`, `face.py`, `app.py`, `modules/`, `eval/`, `naive rag/`, `raptor/` and `paper/` belong to the first version of APEX, which was built around RAPTOR-style clustering and `gemma3:1b`. It still has the web chat UI (`python app.py`, then open `http://localhost:7860`) and its settings are in `.env.example`.

Speed and quality claims in that version's reports, including `paper/`, `RESEARCH_ROADMAP.md` and `RESEARCH_PAPER_INFORMATION_CHECKLIST.md`, came from small early tests. They do not describe the current system, and the results above replace them.
