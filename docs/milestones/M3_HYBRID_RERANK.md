# M3: Hybrid search and reranking

| | |
| --- | --- |
| **Worked on** | 13 November 2026; measured again on 28 December 2026 and 1 January 2027 |
| **Status** | Done, merged ([PR 6](https://github.com/Advait-MD/Chunker/pull/6)) |
| **Ablation rows** | Row 2 (hybrid search) and row 4 (hybrid search + reranker) |
| **Working notes** | [M3_NOTES.md](../M3_NOTES.md). Its dense and hybrid numbers are from the old index |

## Goal

Find better evidence by combining vector search, which matches meaning, with keyword search, which matches exact names and numbers. Then let a stronger model put the best passages first.

## What was built

| Part | Where | Setting |
| --- | --- | --- |
| Keyword search (BM25) | `apex/index/bm25.py` | Over every chunk |
| Fast vector index (FAISS IVF) | `apex/index/ivf.py` | `nprobe` 32 |
| Fusion | `apex/retrieve/fusion.py` | 30% vector, 70% keyword |
| Reranker | `apex/retrieve/rerank.py` | `bge-reranker-v2-m3`, int8, on the CPU |

```mermaid
flowchart LR
    Q[Question] --> V[Vector search<br/>top 50] & B[Keyword search<br/>top 50]
    V & B --> F[Weighted fusion<br/>top 20] --> R[Reranker<br/>top 5] --> G[Answer]
```

## Results on the corrected index

### Finding evidence

Recall@10 on all 936 labelled test questions, no reranker:

| Dataset | Vector only | Keyword only | Hybrid (row 2) |
| --- | --- | --- | --- |
| QASPER | 85.6 | 79.3 | **86.6** |
| MuSiQue | **62.3** | 52.6 | 60.9 |
| HotpotQA | **95.1** | 89.3 | 93.3 |
| 2Wiki | **76.1** | 72.6 | **76.1** |
| Custom | 45.7 | 40.1 | **53.7** |
| **Average** | 73.0 | 66.8 | **74.1** |

With the reranker, on the 392-question subset:

| | Baseline (row 1) | Hybrid (row 2) | Hybrid + reranker (row 4) |
| --- | --- | --- | --- |
| Recall@5 | 61.5 | 61.6 | **70.5** |
| Recall@10 | 70.9 | 73.4 | **75.7** |

The reranker's gain over the baseline is statistically solid: +7.6 points per question at 5 passages (95% interval 4.8 to 10.5) and +4.1 at 10 (1.7 to 6.5).

### Answers

| | Row 1 | Row 2 | Row 4 |
| --- | --- | --- | --- |
| Average score, 532 questions | 47.3 | 45.9 | **48.2** |

- **Row 4 is the best setup so far**, but its lead over the baseline could be chance (+0.8 per question, p = 0.63).
- **Hybrid search alone loses 10 points on QuALITY** (p = 0.01). The reranker wins back 7 of them.

## What changed from the first report

In November, M3 looked like the big win: Recall@10 rose from 42.0 to 68.8, and keyword search seemed to beat vector search by 27 to 53 points on multi-step questions. **Both came from the index bug.** On a correct index, vector search alone is strong, and hybrid search adds about 1 point.

The 30/70 weights were checked again on practice questions. They still have the best average, but anything from 30% to 80% vector weight is within noise.

## Costs

- The reranker takes about 11 s per new question on this CPU.
- At the median, a new answer took 23.2 s with the reranker against 15.7 s without, measured in M3 on the old index.

## Limits

- Recall@10 with the reranker has not been re-run on all 250 test questions per dataset, and neither has the FAISS speed curve.
- Answering two questions at once was tested and rejected: 1.25 times faster, but 6 of 16 answers changed.

## Run it

```powershell
python scripts/fetch_reranker.py
python -m apex.api.cli --config configs/ablations/row4_rerank.yaml query "Your question"
```
