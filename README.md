# APEX: local RAG with hybrid retrieval, measured

APEX answers questions over your own documents, with citations, using only models that run on your machine through [Ollama](https://ollama.com/). Every part was added one at a time and measured on five public benchmarks and a small custom set.

> **📊 Full results: [docs/APEX_OVERALL_RESULTS.md](docs/APEX_OVERALL_RESULTS.md).** There is also [a page for each milestone](docs/README.md).

## Results so far (milestones M0 to M6)

Measured on 1 January 2027 on a laptop, with `qwen2.5:7b` writing the answers. Every setup answered the same 532 test questions.

| | Simple baseline | Hybrid search + reranker | + evidence filter, citation check and router |
| --- | --- | --- | --- |
| Evidence found in the top 5 | 61.5% | **70.5%** | **70.5%** |
| Evidence found in the top 10 | 70.9% | **75.7%** | **75.7%** |
| Statements backed by citations | 80.9% | 78.1% | **97.0%** |
| Answer score (average of 6 datasets) | 47.3 | **48.2** | 45.5 |

| Router | Ask a model every time | APEX |
| --- | --- | --- |
| Right route (1,322 questions) | 66.4% | **88.2%** |
| Routing calls per 1,000 questions | 1,000 | **154** |

### What helped and what didn't

- **The reranker finds more of the right evidence.** This gain is statistically solid.
- **Answers are not more correct than the baseline yet.** The differences in answer score could all be chance.
- **The citation check works**, but the same model does the checking and the scoring, so 97.0% probably flatters it.
- **The evidence filter seems to cost about 2 points** and will be tuned again.
- **The router saves routing calls** without changing the scores. It was weaker on the custom set: 50.0% against 71.9% for the model.
- **RAPTOR summary trees are off.** They showed no gain, but that test used a faulty index and hasn't been repeated.

### Limits

- **Results published before 1 January 2027 are wrong.** An index bug made vector search look much worse than it is, which made APEX's lead look much bigger. [What happened](docs/milestones/M6_ROUTER.md#the-index-bug).
- **Multi-step questions are the weak spot.** On MuSiQue, all the needed evidence reaches the top 5 for only 22 of 90 questions.
- **It is slow on a laptop:** about 14 s for a typical baseline answer and 19 s with the filter and citation check.
- **Not built yet:** multi-step search (M7), the full system (M8) and conversation memory (M9).

## How it works

```mermaid
flowchart LR
    D["PDF, Markdown,<br/>HTML, text"] --> C["Chunks<br/>(400 tokens, 50 overlap)"]
    C --> V["Vector index<br/>nomic-embed-text + FAISS IVF"]
    C --> B["BM25 index"]
    Q["Question"] --> K["Router<br/>rules, similarity, model (M6)"] --> V & B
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
| M6: router | `apex/router/` | `configs/ablations/row6_router.yaml` |
| RAPTOR tree (off by default) | `apex/index/raptor.py` | `configs/ablations/row3_raptor.yaml` |

If the evidence looks too weak, the M5 setup rewrites the question once, then declines to answer. Every answer also writes a trace with the timing and output of each stage.

## Quick start

You need Python 3.10+ and [Ollama](https://ollama.com/) running.

```powershell
git clone https://github.com/Advait-MD/Chunker.git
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

Rebuild the result tables from the runs saved in `results/`. This needs the benchmark files but no models:

```powershell
python scripts/fetch_benchmarks.py
$env:PYTHONPATH = "."; python scripts/rows_table.py --reindexed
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
| `docs/` | [Overall results, a page per milestone and the working notes](docs/README.md) |
| `tests/` | Unit and integration tests |
| `scripts/` | Model and benchmark downloads, and one-off measurements |

### The earlier prototype

`main.py`, `face.py`, `app.py`, `modules/`, `eval/`, `naive rag/`, `raptor/` and `paper/` belong to the first version of APEX, which was built around RAPTOR-style clustering and `gemma3:1b`. It still has the web chat UI (`python app.py`, then open `http://localhost:7860`) and its settings are in `.env.example`.

Speed and quality claims in that version's reports, including `paper/`, `RESEARCH_ROADMAP.md` and `RESEARCH_PAPER_INFORMATION_CHECKLIST.md`, came from small early tests. They do not describe the current system, and the results above replace them.
