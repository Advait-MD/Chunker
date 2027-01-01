# APEX: overall results, M0 to M6

Measured on 1 January 2027. This is the document to quote from. Older numbers in this repository came from a faulty index and should not be used.

## The short answer

- **APEX finds evidence better than a simple RAG baseline**, and that gain is statistically solid.
- **Its answers are backed by citations far more often**: 97.0% of statements against 80.9%. The same model does the checking and the scoring, so this probably flatters APEX.
- **Its answers are not more correct yet.** The best setup, row 4, averages 48.2 against 47.3 for the baseline, which could be chance.
- **The router picks the right route 88.2% of the time**, against 66.4% for asking a model every time, with 84% fewer routing calls.

## Final scores

The same 532 test questions in every row: 100 from each public dataset and 32 about four books. Answers come from `qwen2.5:7b` running on a laptop.

| Dataset | Row 1: baseline (M1) | Row 2: hybrid search (M3) | Row 4: + reranker (M3) | Row 5: + filter and citation check (M5) | Row 6: + router (M6) |
| --- | --- | --- | --- | --- | --- |
| HotpotQA | 61.8 | 58.4 | **63.1** | 61.3 | 61.3 |
| 2Wiki | 30.5 | 35.3 | 35.9 | **41.5** | **41.5** |
| MuSiQue | **36.0** | 34.0 | 33.8 | 27.5 | 27.5 |
| QASPER | 47.7 | 45.9 | **49.8** | 49.4 | 49.4 |
| QuALITY | **70.0** | 60.0 | 67.0 | 60.0 | 60.0 |
| Custom | 38.1 | **41.7** | 39.5 | 33.1 | 33.1 |
| **Average score** | 47.3 | 45.9 | **48.2** | 45.5 | 45.5 |
| Evidence found, top 5 | 61.5 | 61.6 | **70.5** | **70.5** | **70.5** |
| Evidence found, top 10 | 70.9 | 73.4 | **75.7** | **75.7** | **75.7** |
| Statements backed by citations | 80.9 | 80.8 | 78.1 | **97.0** | **97.0** |
| Faithful to the evidence | 69.6 | 68.6 | 69.8 | **74.6** | **74.6** |
| Tokens in the main answer call | 1,623 | 1,572 | 1,653 | 1,244 | **1,240** |
| Model calls per question | **1.00** | **1.00** | **1.00** | 1.49 | 1.64 |
| Wrong refusals, of 493 | **69** | 74 | **69** | 71 | 72 |
| Unanswerable questions caught, of 39 | 24 | **26** | 22 | 20 | 20 |

- Score is token F1; for QuALITY it is multiple-choice accuracy. Evidence scores leave out QuALITY, which has no evidence labels.
- Rows 3 and 4R, with RAPTOR (M4), have not been re-run on the corrected index, so they are not listed.
- Per-dataset tables: [ROWS_AFTER_M6.md](ROWS_AFTER_M6.md).

## What each milestone changed

| Step | Change in score per question | 95% interval | Verdict |
| --- | --- | --- | --- |
| M3: hybrid search | −2.1 | −5.4 to +1.2 | No proven effect. Loses 10 points on QuALITY |
| M3: reranker on top | **+2.9** | −0.5 to +6.2 | Likely helps answers. Clearly helps retrieval |
| M5: evidence filter | **−2.1** | −4.4 to +0.4 | Likely hurts. To be tuned again |
| M5: citation check | −0.2 | −2.1 to +1.7 | No effect on scores. Raised citation support by 13 to 28 points in M5's practice runs |
| M6: router | 0.0 | 0.0 to 0.0 | Changes cost, not answers, until M7 |
| Everything, row 6 against row 1 | −1.5 | −5.1 to +2.2 | A tie |

## How the milestones work together

```mermaid
flowchart TD
    Q[Question] --> M6{M6: router}
    M6 -- small talk, out of scope --> X[Short reply or refusal]
    M6 -- every other question --> V
    subgraph Search
      V[M1: vector search] --> F[M3: weighted fusion]
      B[M3: keyword search] --> F
      F --> R[M3: reranker, top 5]
    end
    R --> E[M5: evidence filter and sufficiency check]
    E -- too weak: rewrite once --> V
    E -- still too weak --> X
    E --> G[M1: answer with citations]
    G --> C[M5: citation check]
    C -- unsupported: answer again once --> G
    C --> A[Final answer]
    T[M4: RAPTOR tree, off] -.-> V
    H[M7: multi-step search, not built] -.-> M6
    M2[M2: measures every stage] -.- A
```

**M1 supplies the base.** Every later part uses its index, model wrapper and traces. That is also why one fault in M1's stored vectors reached every later result.

**M2 measures all of it.** Each row adds one part and answers the same questions, so a change in score can be traced to that part.

**M3's two halves need each other.** Hybrid search casts a wider net but orders passages less well on long texts. The reranker fixes the order, and it is the reason row 4 recovers most of row 2's QuALITY loss.

**M3's reranker hid the index bug.** It reorders whatever it is given, and keyword search was unaffected by the bug. So rows 4 and 5 barely moved when the index was corrected, while the baseline rose by almost 10 points.

**M5 depends on M3's scores.** The filter and the "is this enough?" check both use the reranker's score as their threshold. Their settings were chosen on the faulty index, so they need tuning again now that the passages and scores have changed.

**M5's two halves pull in different directions.** The filter cuts text and the citation check adds calls, so row 5 sends a shorter main prompt but reads more text in total than row 4 (1,956 tokens against 1,653).

**M4 doesn't fit the five-passage limit.** Its summaries take the places of specific passages that M3 worked to find. It may suit the router's "thematic" route better than every question, but this is untested.

**M6 is ahead of what it controls.** It already recognises multi-step questions, but sends them down the same path as the rest. M7 gives it somewhere different to send them.

## Where points are still being lost

Multi-step questions depend on finding every piece of evidence (row 4):

| Dataset | All evidence in the top 5 | Score when it is | Score when some is missing |
| --- | --- | --- | --- |
| HotpotQA | 82 of 91 | 68.5 | 33.1 |
| 2Wiki | 39 of 89 | 55.5 | 12.5 |
| MuSiQue | 22 of 90 | 67.0 | 20.7 |

This is a pattern, not proof of cause, but it is the gap M7 is designed to close.

## Against the project's targets

| Target | Result | Met? |
| --- | --- | --- |
| Hybrid search finds 5 points more evidence (top 10) | +1.1 alone, +4.8 with the reranker | No, just short |
| RAPTOR helps long documents | No gain on the old index | Needs a re-test |
| Filter raises faithfulness | 69.6 → 74.6 (row 1 → row 5) | Yes, scored by its own model |
| Filter cuts text by 30% | 23% less than the baseline | No |
| Router cuts model calls by 40% | 84% of routing calls, 34% of all calls | Partly |
| Router is at least 95% as accurate as a model | 88.2% against 66.4% | Yes overall, no on the custom set |
| Multi-step search raises scores | Not built (M7) | |
| 95% of single-step answers in under 10 s | 26.4 s for the baseline, all question types | No |

## The index bug

Passages were turned into vectors with Ollama 0.13.1 and benchmark questions with 0.40.16, and the two versions give different vectors for the same text. This weakened vector search in every benchmark run from M2 to M5.

| Average score | Old index | Corrected index |
| --- | --- | --- |
| Row 1, baseline | 37.8 | **47.3** |
| Row 2 | 44.7 | 45.9 |
| Row 4 | 47.0 | 48.2 |
| Row 5 | 45.2 | 45.5 |

The large lead reported earlier was mostly the baseline being held back. How it was found and fixed: [M6](milestones/M6_ROUTER.md#the-index-bug).

## What is safe to claim

**Yes:**
- "Raised evidence recall@5 from 61.5% to 70.5% with hybrid search and a cross-encoder reranker" (average of five datasets, 392 questions).
- "Built a three-step router that reaches 88.2% accuracy on 1,322 questions with 85% fewer model calls for routing."
- "97% of answer statements supported by their citations, as measured by an NLI model." Say that the system uses the same model.

**No:**
- That APEX answers more accurately than the baseline.
- Any number from the old index, including the earlier 33-point retrieval gain.
- That RAPTOR does or doesn't help.

## Limits

- Answers are scored on 100 of the 250 test questions per dataset.
- The custom set has only 32 questions.
- Per-dataset differences are not adjusted for making several comparisons.
- Answer relevance and an independent check of the citations are missing.

## What's left

| Work | Estimate | State |
| --- | --- | --- |
| Tune the M5 filter again | 6–8 h | Next job |
| M7: multi-step search | about 15 h | Needs the owner's go-ahead |
| M8: full system and final report | about 5 h, plus 20 h to re-test RAPTOR | RAPTOR decided when M8 starts |
| M9: conversation memory | not estimated | After M8 |

## Milestone documents

| Milestone | Document |
| --- | --- |
| M0 | [Audit of the earlier prototype](M0_AUDIT.md) |
| M1 | [Naive baseline](milestones/M1_NAIVE_BASELINE.md) |
| M2 | [Evaluation harness](milestones/M2_EVALUATION.md) |
| M3 | [Hybrid search and reranking](milestones/M3_HYBRID_RERANK.md) |
| M4 | [RAPTOR summary trees](milestones/M4_RAPTOR.md) |
| M5 | [Evidence filter and citation check](milestones/M5_FILTER_AND_CITATION_CHECK.md) |
| M6 | [Question router](milestones/M6_ROUTER.md) |

To rebuild the tables from the saved runs, see [Check the numbers](../README.md#check-the-numbers).
