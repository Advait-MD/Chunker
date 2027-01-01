# APEX results up to M5

> **Old numbers.** The results below were measured before the [index bug](milestones/M6_ROUTER.md#the-index-bug) was found, so anything that uses vector or hybrid search is out of date. Current results: [APEX_OVERALL_RESULTS.md](APEX_OVERALL_RESULTS.md). This page is kept as the record of what was done and seen at the time.

Measured 28 December 2026. Covers milestones M0–M5. Routing (M6), multi-hop (M7), the full system (M8) and memory (M9) are not built.

**To check these numbers**, run `python scripts/results_upto_m5.py`. It recomputes sections 1, 2, 4 and 6 and the automatic scores in section 5 from the runs saved in `results/`, without any models.

**Setup:** qwen2.5:7b through Ollama for answers, nomic-embed-text for embeddings, bge-reranker-v2-m3 (int8, on CPU) for reranking. Hybrid means BM25 and vector search combined with weights 0.7 and 0.3.

## Summary

| Metric | Result |
| --- | --- |
| Recall@5 (936 questions) | Vector 52.9%, BM25 85.0%, **hybrid 85.9%** |
| MRR (936 questions) | Vector 0.39, BM25 0.72, **hybrid 0.73** |
| Corpus size | 350 long documents + 9,604 Wikipedia paragraphs = **18,830 chunks** |
| Retrieval time, hybrid | p50 **14 ms**, p95 **30 ms** |
| Full answer time, hybrid | p50 **15.7 s**, p95 **25.8 s** |
| Answers right and supported | **23 of 60 (38%)**; 28 of 60 (47%) right |
| RAPTOR on multi-passage questions | **Lowers recall:** 63.9% → 58.6% |
| LLM calls saved | **No figure: routing is not built** |
| Tests | **92 pass**, 76% line coverage of `apex/` |

## 1. Recall@5

The number of test questions with at least one correct chunk in the top 5. A chunk is correct when it shares at least half of its word 5-grams with a marked passage (measured against the shorter of the two).

| Dataset | Questions | Vector | BM25 | Hybrid |
| --- | --- | --- | --- | --- |
| HotpotQA | 225 | 164 (72.9%) | 217 (96.4%) | 219 (97.3%) |
| 2Wiki | 225 | 54 (24.0%) | 223 (99.1%) | 224 (99.6%) |
| MuSiQue | 225 | 104 (46.2%) | 188 (83.6%) | 183 (81.3%) |
| QASPER | 234 | 169 (72.2%) | 157 (67.1%) | 168 (71.8%) |
| Custom (4 books) | 27 | 4 (14.8%) | 11 (40.7%) | 10 (37.0%) |
| **Total** | **936** | **495 (52.9%)** | **796 (85.0%)** | **804 (85.9%)** |
| 95% interval | | 49.8–56.1% | 82.8–87.3% | 83.8–88.0% |

- **Hybrid against vector only:** +33 points, significant (p < 0.001).
- **Hybrid against BM25 only:** +0.9 points, not significant (p = 0.32). BM25 supplies nearly all of the gain.
- **QuALITY is left out** because it has no marked correct passages.

Stricter views of the same runs:

| Measure | Vector | BM25 | Hybrid |
| --- | --- | --- | --- |
| Questions with **every** needed passage in the top 5 | 214 (22.9%) | 359 (38.4%) | 392 (41.9%) |
| Average share of needed passages in the top 5 | 36.7% | 61.0% | 63.3% |

On the share of needed passages, hybrid's lead over BM25 is small but significant: +2.3 points (95% interval 0.8 to 3.8).

**With the reranker** (392-question subset):

| Setup | Recall@5 | MRR |
| --- | --- | --- |
| Vector only | 198 (50.5%) | 0.37 |
| Hybrid | 323 (82.4%) | 0.71 |
| Hybrid + reranker | **356 (90.8%)** | **0.80** |

## 2. MRR

How high the first correct chunk ranks; 1.0 means always first.

| Dataset | Vector | BM25 | Hybrid |
| --- | --- | --- | --- |
| HotpotQA | 0.54 | 0.88 | 0.89 |
| 2Wiki | 0.18 | 0.95 | 0.94 |
| MuSiQue | 0.34 | 0.73 | 0.71 |
| QASPER | 0.53 | 0.41 | 0.46 |
| Custom (4 books) | 0.11 | 0.22 | 0.25 |
| **All 936 questions** | **0.39** | **0.72** | **0.73** |

## 3. Corpus size

| Corpus | Documents | Chunks | RAPTOR summaries |
| --- | --- | --- | --- |
| Custom | 4 books | 2,646 | 546 |
| QASPER | 239 papers | 4,896 | 1,154 |
| QuALITY | 107 stories and articles | 1,625 | 383 |
| HotpotQA | 2,928 paragraphs | 2,943 | 525 |
| 2Wiki | 2,023 paragraphs | 2,066 | 352 |
| MuSiQue | 4,653 paragraphs | 4,654 | 708 |
| **Total** | **350 long documents + 9,604 paragraphs** | **18,830** | **3,668** |

Each corpus has its own index; a question searches only its own corpus.

## 4. Latency

Pooled over six datasets (532 questions). Answers served from cache are left out of the answer times.

| Setup | Retrieval p50 | Retrieval p95 | Full answer p50 | Full answer p95 |
| --- | --- | --- | --- | --- |
| Hybrid | 14 ms | 30 ms | 15.7 s | 25.8 s |
| Hybrid + reranker | 7.4 s | 27.2 s | 23.2 s | 49.1 s |

- **Generation dominates:** without the reranker, almost all of the answer time is the local LLM.
- **Query embedding is not in the hybrid figures** because embeddings were cached. It adds about 66 ms (p50) or 96 ms (p95).
- **The reranker is the slow part of retrieval:** 7.4 s at p50 and 27.1 s at p95 on this CPU.
- **M5 is not listed:** its reranker results were already cached, so its times are not comparable.

## 5. Answer correctness

60 random M5 answers (10 per dataset, seed 42), read against their sources.

| Dataset | Right | Right and supported | Partly right |
| --- | --- | --- | --- |
| HotpotQA | 10 | 8 | 0 |
| 2Wiki | 4 | 3 | 0 |
| MuSiQue | 1 | 1 | 0 |
| QASPER | 2 | 2 | 3 |
| QuALITY | 5 | 3 | 0 |
| Custom | 6 | 6 | 4 |
| **Total of 60** | **28 (47%)** | **23 (38%)** | **7 (12%)** |
| 95% interval | 35–59% | 27–51% | |

- **The other 25:** 15 were wrong and 10 wrongly said "unanswerable".
- **"Supported"** means the retrieved text backs the answer. One of the 23 is a correct refusal of an unanswerable question.
- **These verdicts are Claude's reading, not a human check.** To quote them as hand-checked, fill in the last two columns of [HANDCHECK_M5_60.csv](HANDCHECK_M5_60.csv). The retrieved text behind each answer is in `results/m5_row5_test100/<dataset>/per_query.jsonl`, under the same `qid`.

Automatic scoring on all 532 questions:

| Setup | Right | Right and supported |
| --- | --- | --- |
| Hybrid + reranker | 248 (46.6%) | 162 (30.5%) |
| M5 (adds evidence filter and answer check) | 240 (45.1%) | 187 (35.2%) |

- **"Supported" here** comes from the same support-checking model that M5 uses itself, so it favours M5.
- **The automatic score is strict on wording:** it marked 8 of the 28 right answers in the sample as wrong, mostly on the custom set.
- **One scoring flaw found:** a QuALITY answer whose option letter and text disagree is scored on the letter. In M5, 4 of the 85 answers that gave a letter disagreed this way, and 2 of those got credit.

## 6. RAPTOR on and off

270 questions that need two or more passages (HotpotQA, 2Wiki, MuSiQue).

| Measure | Off | On | Change (95% interval) |
| --- | --- | --- | --- |
| Share of needed passages in the top 5 | 63.9% | 58.6% | −5.2 points (−7.3 to −3.3) |
| Same, with the reranker | 74.3% | 68.7% | −5.6 points (−7.4 to −3.9) |
| Questions with every passage in the top 5 | 99 | 76 | −23 |
| Same, with the reranker | 134 | 110 | −24 |

- **RAPTOR lowers recall**, so it is off by default from M5 on.
- **Caveat:** only original passages are marked correct, so a RAPTOR summary in the top 5 always counts as a miss.
- **Answer scores** showed no significant gain on any dataset either.

## 7. LLM calls saved

No figure exists, because rule → vector → LLM routing is planned for M6.

| Setup | LLM calls per question |
| --- | --- |
| Every setup before M5 | 1.00 |
| M5 | 1.33–1.72, depending on the dataset |

M5 adds calls because it can check whether the evidence is enough, rewrite the query and regenerate an answer.

## 8. Tests and coverage

| Suite | Passed |
| --- | --- |
| Unit tests (`tests/unit`) | 59 |
| Integration tests (`tests/integration`) | 22 |
| Older evaluation code (`eval/tests`) | 11 |
| **Total** | **92, no failures** |

- **Line coverage of `apex/`:** 76% (2,545 of 3,341 lines), or about 87% without the evaluation scripts.
- **Least covered:** the command line tool, `nli_eval.py` and `retrieval_bench.py` (0%), `suite.py` (13%) and the NLI model wrapper (22%).
- **How it was measured:** with a small line-tracing script, because `pytest-cov` is not installed. Its figures may differ slightly.
- **The tests use a fake Ollama**, so they check the code, not the quality of the model's answers.

## Where the numbers come from

| Setup | Run folder in `results/` |
| --- | --- |
| Vector, BM25 and hybrid, full test split | `m3_retrieval_test` (re-run on 28 December; recall and MRR matched; per-question hits in `per_question_hits.json`) |
| Vector only, with answers | `m2_baseline_naive_test` |
| Hybrid | `m3_row2_hybrid_test100` |
| Hybrid + RAPTOR | `m4_row3_raptor_test100` |
| Hybrid + RAPTOR + reranker | `m4_row4_raptor_rerank_test100` |
| Hybrid + reranker | `m3_row4_rerank_test100` |
| M5 | `m5_row5_test100` |
