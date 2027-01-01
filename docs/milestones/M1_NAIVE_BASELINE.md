# M1: Naive baseline

| | |
| --- | --- |
| **Worked on** | 12 November 2026 |
| **Status** | Done, merged ([PR 3](https://github.com/Advait-MD/Chunker/pull/3)) |
| **Ablation row** | Row 1, the baseline every later row is compared with |
| **Working notes** | [M1_NOTES.md](../M1_NOTES.md); the audit before it is [M0_AUDIT.md](../M0_AUDIT.md) |

## Goal

Build the simplest complete RAG system: split documents into chunks, find the closest chunks with vector search, and have a local model answer with citations. Everything after M1 has to prove itself against this.

## What was built

| Part | Where | What it does |
| --- | --- | --- |
| Model wrapper | `apex/llm/ollama_client.py` | The only place that talks to Ollama. Logs every call and caches replies by content |
| Traces | `apex/trace/tracer.py` | Records each question's route, stages, timings and model calls |
| Ingestion | `apex/ingest/` | Reads PDF, Markdown, HTML and text. Chunks hold up to 400 tokens with about 50 overlap and never cross a page |
| Index | `apex/index/` | `nomic-embed-text` vectors stored in ChromaDB, one record per chunk |
| Retrieval | `apex/retrieve/dense.py` | The 5 closest chunks |
| Generation | `apex/generate/` | `qwen2.5:7b` at temperature 0. Returns the answer, its citations and whether it abstained |
| Access | `apex/api/` | Command line tool and a small HTTP API |

```mermaid
flowchart LR
    D[Documents] --> C[Chunks] --> V[(Vector index)]
    Q[Question] --> V --> T[Top 5 chunks] --> G[qwen2.5:7b] --> A[Answer with citations]
```

## Main decisions

- **Everything runs locally** through Ollama, on a laptop with an Intel Arc integrated GPU and about 15 GB of RAM.
- **The older prototype was not rewritten.** The new system lives in `apex/` and has its own database.
- **The GPU is used through Vulkan.** In the M1 check, typical answer time fell from 207 s on the CPU to 18 s.

## Results

Measured again on 1 January 2027 on the corrected index: 532 test questions, run `results/reidx_row1_test100`.

| Dataset | Score | Evidence found in the top 10 |
| --- | --- | --- |
| HotpotQA | 61.8 | 94.5% |
| 2Wiki | 30.5 | 75.6% |
| MuSiQue | 36.0 | 58.7% |
| QASPER | 47.7 | 83.6% |
| QuALITY | 70.0 | no evidence labels |
| Custom (32 questions) | 38.1 | 42.0% |
| **Average** | **47.3** | **70.9%** |

- Score is token F1; for QuALITY it is multiple-choice accuracy.
- A newly generated answer takes 13.9 s at the median and 26.4 s at the 95th percentile. The target of under 10 s is **not met**.
- In the first 32-question check, all 5 unanswerable questions were refused and no citation pointed to a passage that didn't exist.

## Problems found

- **Ollama crashed on long chunks** because its batch size was too small. Fixed with a larger `num_batch`.
- **Vector search missed exact names and titles** in that first check, for example "Who wrote *The Road to React*?". This led to keyword search in M3.
- **The stored vectors were tied to Ollama 0.13.1.** After a later upgrade they no longer matched the question vectors. This went unnoticed until [M6](M6_ROUTER.md#the-index-bug).

## Limits

- PDF text comes from PyPDF2, and token counts are approximate.
- There is no check of whether the evidence is good enough or whether the citations really support the answer. Those came in M5.

## Run it

```powershell
python -m apex.api.cli ingest path\to\your\documents
python -m apex.api.cli query "Your question"
```
