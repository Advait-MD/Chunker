# M6 notes: router, and the embedding-version bug found while testing it

> Working notes. Shorter summary: [milestones/M6_ROUTER.md](milestones/M6_ROUTER.md). Overall results: [APEX_OVERALL_RESULTS.md](APEX_OVERALL_RESULTS.md).

Status on 1 Jan 2027: M6 is complete (row 6 filled on the corrected index, cost table below, one rule-promotion pass). Rows 1, 2, 4, 5 and 6 have all been re-run on the corrected index (532 questions each, no generation errors); RAPTOR rows 3 and 4R have not.

## 1. The bug: passages and questions were embedded by different Ollama versions

- All stored passage vectors sampled were written on 12 Nov 2026 by Ollama 0.13.1. The benchmark questions were embedded after the upgrade to 0.40.16.
- For the same text the two versions give different `nomic-embed-text` vectors: median cosine 0.74 on 2Wiki, 0.78 on HotpotQA. It should be 1.0.
- The generate cache key included the Ollama version. The embedding cache key and the index hash did not. M2_NOTES item 6 called the drift "expected to be negligible but not measured". That was wrong.
- The custom set used 0.13.1 vectors on both sides, so it was consistent, but its dense recall also doubles on 0.40.16.
- Found because the router benchmark (fresh embeddings) and the pipeline (cached ones) disagreed on 11 custom questions.

**Affected:** every number from M2 to M6 that uses dense retrieval on the five benchmarks: rows 1, 2, 3, 4, 4R, 5 and 6, the fusion sweep, the IVF curve and the RAPTOR trees. **Not affected:** BM25 alone (identical before and after).

### Retrieval, full test split, Recall@10

| Dataset | Naive, old index | Naive, rebuilt | BM25 | Row 2 hybrid, old index | Row 2 hybrid, rebuilt | RRF, rebuilt |
| --- | --- | --- | --- | --- | --- | --- |
| QASPER | 88.5 | 85.6 | 79.3 | 89.5 | 86.6 | 87.9 |
| MuSiQue | 26.5 | 62.3 | 52.6 | 55.6 | 60.9 | 64.1 |
| HotpotQA | 56.7 | 95.1 | 89.3 | 90.4 | 93.3 | 95.8 |
| 2Wiki | 16.9 | 76.1 | 72.6 | 71.2 | 76.1 | 76.2 |
| custom | 21.6 | 45.7 | 40.1 | 37.0 | 53.7 | 47.5 |
| **Average** | **42.0** | **73.0** | **66.8** | **68.8** | **74.1** | **74.3** |

The gain credited to hybrid retrieval in M3 (+27 points) is about +1 point on a correct index. "BM25 beats dense by 27–53 points on multi-hop" (M3_NOTES) is an artefact of the bug.

### Fix

- The embedding cache key and `leaf_build_hash` include the Ollama version.
- `check_index` re-embeds three stored passages when a retriever is built and raises if cosine < 0.99 (`embedding.check_min_cosine`).
- Two regression tests. The rebuilt index is in `apex_db_v2/`; `apex_db/` is kept unchanged for the old runs.
- Fusion weights were swept again on dev: 0.3 dense / 0.7 BM25 still has the best mean Recall@10 (83.1), but every weight from 0.3 to 0.8 is within noise.

### To re-run on the rebuilt index

Done on 1 Jan 2027: answers for rows 1, 2, 4, 5 and 6 (532 questions each). Still to do: reranked retrieval on all 250 test questions per dataset, the IVF curve, and the RAPTOR trees with rows 3 and 4R (owner decides when M8 starts). Then correct README, RESULTS_UPTO_M5 and the seminar report.

### First answer scores on the rebuilt index (stopped 12:30, 28 Dec)

Row 1: 150 questions (25 per dataset). Row 2: 146 (custom stopped at 21). On the 146 shared questions (token F1; QuALITY multiple-choice accuracy), averaged over datasets: row 1 33.5 -> 37.9, row 2 38.6 -> 37.7. Row 2 minus row 1 per question: +5.0 on the old index (p = 0.09), -0.3 (95% CI -6.7 to +6.0, p = 0.93) on the rebuilt one. Too few questions to settle it.

To resume, start Ollama 0.40.16 and run the same commands with `--limit 100`; finished questions are skipped:

    python -m apex.eval.suite run --split test --limit 100 --run-id reidx_row1_test100 --no-judge
    python -m apex.eval.suite run --config configs/ablations/row2_hybrid.yaml --split test --limit 100 --run-id reidx_row2_test100 --no-judge

The qwen2.5:7b llama-server grew from 6.1 to 13.6 GB private memory in 50 minutes. Long runs need the 1 GB guard that unloads it.

### Session of 1 Jan 2027

- Rows 5 and 6 were re-run in full (532 questions each) on the rebuilt index: `results/reidx_row5_test100` and `results/reidx_row6_test100`, with the NLI pass on both. Log: `logs/m6_final.log`; memory and heat: `logs/guard_0101.csv`. Rows 1, 2 and 4 followed the same day: `results/reidx_row{1,2,4}_test100`, log `logs/reidx_rows.log`.
- The eval process grew from about 7 to 11.4 GB private in 15 minutes, so the 1 GB guard unloaded the 7B model every minute. Fix: a fresh process every 35 questions (`--limit 35/70/100` per dataset). Results are unaffected.
- Reranker and NLI thread layouts (9 tested): same scores (differences up to 2.6e-6), best gain about 1 s per question. Defaults kept.
- Generation speed did not depend on temperature (78-85 C against 86-97 C, 37 calls).
- One row 4 question (`qasper:ee2c2fb01d67...`) first failed with an empty answer: an unfinished Ollama reply (`done: false`) had been cached on 13 Nov 2026 and was replayed. It was the only bad entry among 14,131 cached replies. `OllamaClient.generate` no longer stores or reuses a reply with `done: false` (regression test added), and that question alone was redone; the other 99 rows are unchanged.
- M7 estimate: about 15 h, including about 5 h of dev tuning. M8: about 5 h, plus about 20 h if RAPTOR is re-tested; the owner decides that when M8 starts.

## 2. M6 router

Built: `apex/router/` (transition table, L0 rules, L1 prototypes, L2 model, rule miner), `apex/eval/router_bench.py`, row 6 config, unit and integration tests. All 532 row 5 answers, citations and scores were identical when replayed through the state machine (old index).

**Router benchmark, test split, 1,322 questions** (uses fresh question vectors only, so the index bug does not touch it):

| | Three-tier router | LLM-only routing (qwen2.5:3b) |
| --- | --- | --- |
| Accuracy | 88.2% (86.5–89.9) | 66.4% |
| Accuracy on custom (32) | 50.0% | 71.9% |
| LLM routing calls per 1,000 questions | 154 | 1,000 |
| Latency p50 / p95 | 42 / 786 ms | 703 / 822 ms |

Tiers: L0 11% of questions at 100% accuracy, L1 74% at 95%, L2 15% at 48%.

Limits:

- **Gold labels are by dataset, not by hand,** so L1 partly learns dataset style. With a dataset held out of the prototypes, L1 alone scores 44–100% on dev (QuALITY 44, QASPER 72, MuSiQue 78, HotpotQA 90, 2Wiki 100). Custom, which no prototype saw, shows the same thing on test.
- Spec target "LLM calls down ≥ 40%": routing calls fall 85%. Counting answer calls too, the old-index row 6 used 1.64 calls per question against 2.48 with LLM-only routing, 34% fewer, which misses the target.
- Spec target "accuracy ≥ 95% of the LLM router's": met overall, not on custom.
- L1 wrongly refused 3 of the 532 row 6 questions. Dev with held-out datasets showed the same risk. Not changed after seeing test.
- L2 model: `llama3.2:1b` routed 35.9% of dev correctly, `qwen2.5:3b` 72.6% (with prompt 2).
- CHITCHAT and OUT_OF_SCOPE examples (50 each) were written by the implementation agent, not collected from users.

**Rule miner, one full pass:** of 2 candidates that reached the gate, 1 passed: "contains *where* → MULTI_HOP" (held-out precision 1.00 on 23). It reflects dataset phrasing, so it is saved in `rules/v2.yaml` and not used.

**Row 6 on the old index** gave the same answer as row 5 on 529 of 532 questions; the other 3 were wrong refusals.

### Row 6 on the corrected index (532 test questions)

| Dataset | Score, row 5 old index | Score, row 5 | Score, row 6 | Recall@10, old index | Recall@10 | LLM calls, row 5 | LLM calls, row 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 62.5 | 61.3 | 61.3 | 96.2 | 96.2 | 1.55 | 1.74 |
| 2Wiki | 34.4 | 41.5 | 41.5 | 72.8 | 76.4 | 1.38 | 1.38 |
| MuSiQue | 27.6 | 27.5 | 27.5 | 61.8 | 67.6 | 1.38 | 1.50 |
| QASPER | 48.7 | 49.4 | 49.4 | 87.8 | 87.0 | 1.42 | 1.43 |
| QuALITY | 60.0 | 60.0 | 60.0 | n/a | n/a | 1.72 | 2.10 |
| custom (32) | 38.0 | 33.1 | 33.1 | 47.5 | 51.2 | 1.47 | 1.81 |
| **Average** | **45.2** | **45.5** | **45.5** | **73.2** | **75.7** | **1.49** | **1.66** |

Score is token F1 (QuALITY: multiple-choice accuracy). Recall@10 is the evidence found before packing.

- Row 6 gives the same answer as row 5 on 530 of 532 questions. The other two are HotpotQA questions that L1 wrongly called OUT_OF_SCOPE; row 5 scored 0 on both, so the scores are equal.
- This is expected: MULTI_HOP and THEMATIC still run the single-hop path, so the router can only add cost or refuse until M7.
- Row 5 itself barely moved on the corrected index: +0.9 points per question (95% CI -0.8 to +2.7, p = 0.28). The reranker had hidden most of the bug.
- Unanswerable questions caught fell from 25 to 20 of 39; wrong abstentions fell from 79 to 71 of 493 (72 in row 6).

### Cost table (532 test questions, corrected index)

| | No router (row 5) | LLM-only routing | Three-tier router (row 6) |
| --- | --- | --- | --- |
| Routing calls per 1,000 questions | 0 | 1,000 | 158 |
| LLM calls per question, everything | 1.49 | 2.49 | 1.64 |
| Against LLM-only routing | | | routing calls -84%, all calls -34% |
| Router latency p50 / p95 (1,322-question benchmark) | n/a | 703 / 822 ms | 42 / 786 ms |

LLM calls per question here are averaged over questions; the table above averages over datasets. "LLM-only" is row 5 plus one routing call. Tiers: L0 62 questions, L1 386, L2 84.

### All rows on the corrected index (532 test questions each)

Score: token F1 (QuALITY: multiple-choice accuracy). Full tables: `docs/ROWS_AFTER_M6.md`.

| Dataset | Row 1 naive | Row 2 hybrid | Row 4 + rerank | Row 5 + filter + verifier | Row 6 + router |
| --- | --- | --- | --- | --- | --- |
| HotpotQA | 61.8 | 58.4 | 63.1 | 61.3 | 61.3 |
| 2Wiki | 30.5 | 35.3 | 35.9 | 41.5 | 41.5 |
| MuSiQue | 36.0 | 34.0 | 33.8 | 27.5 | 27.5 |
| QASPER | 47.7 | 45.9 | 49.8 | 49.4 | 49.4 |
| QuALITY | 70.0 | 60.0 | 67.0 | 60.0 | 60.0 |
| custom (32) | 38.1 | 41.7 | 39.5 | 33.1 | 33.1 |
| **Average** | **47.3** | **45.9** | **48.2** | **45.5** | **45.5** |
| Average on the old index | 37.8 | 44.7 | 47.0 | 45.2 | |
| Recall@5 / Recall@10 | 61.5 / 70.9 | 61.6 / 73.4 | 70.5 / 75.7 | 70.5 / 75.7 | 70.5 / 75.7 |
| Generator input tokens | 1,623 | 1,572 | 1,653 | 1,244 | about the same as row 5 |
| Latency p50 / p95, fresh answers (s) | 13.9 / 26.4 | 13.0 / 23.6 | 12.8 / 20.6 (177 fresh, mostly with cached reranks) | 19.3 / 37.6 (147 fresh) | n/a (cached) |

Paired differences per question, 95% bootstrap CI:

| Comparison | Difference | CI | p |
| --- | --- | --- | --- |
| Row 2 vs row 1 | -2.1 | -5.4 to +1.2 | 0.20 |
| Row 4 vs row 1 | +0.8 | -2.4 to +3.9 | 0.63 |
| Row 4 vs row 2 | +2.9 | -0.5 to +6.2 | 0.09 |
| Row 5 vs row 4 | -2.2 | -4.9 to +0.5 | 0.11 |
| Row 5 vs row 1 | -1.5 | -5.1 to +2.2 | 0.42 |

- **No row gives significantly better answers than the naive baseline.** The gain reported up to M5 (37.8 to 44.7 and above) came from the baseline being damaged by the index bug: corrected, it scores 47.3.
- **Retrieval does improve.** Row 4 against row 1, 392 questions with evidence labels: recall@5 +7.6 points (CI +4.8 to +10.5), recall@10 +4.1 (+1.7 to +6.5, p < 0.001). By dataset average recall@10 is +4.8, just under the spec's +5.
- **Row 2 loses 10 points on QuALITY** (p = 0.01). The reranker recovers 7 of them (n.s.). QuALITY has no evidence labels, so the fusion-weight sweep could not see this.
- Per-dataset p-values are not corrected for multiple comparisons.

### Citations and faithfulness on the corrected index (NLI, answered questions, dataset averages)

| | Row 1 | Row 2 | Row 4 | Row 5 | Row 6 |
| --- | --- | --- | --- | --- | --- |
| Faithfulness | 69.6 | 68.6 | 69.8 | 74.6 | 74.6 |
| Citation precision | 63.5 | 63.2 | 67.2 | 70.2 | 70.2 |
| Citation recall | 80.9 | 80.8 | 78.1 | 97.0 | 97.0 |

Row 5 vs row 4: citation recall +18.7 points (CI +15.0 to +22.3, p < 0.001), faithfulness +5.2 (+1.1 to +9.3, p = 0.013), citation precision +2.9 (n.s.). Circular: the verifier uses the same NLI model as the metric.

### What limits the multi-hop questions (row 4)

| Dataset | All gold evidence in the top 5 | F1 when it is | F1 when some is missing |
| --- | --- | --- | --- |
| HotpotQA | 82 of 91 | 68.5 | 33.1 |
| 2Wiki | 39 of 89 | 55.5 | 12.5 |
| MuSiQue | 22 of 90 | 67.0 | 20.7 |

An association, not a proof, but finding the missing evidence is exactly what M7 is meant to do. Questions with evidence labels only.

### Why row 5 is below row 4: the filter, not the verifier

`results/reidx_row5f_filteronly_test100` is row 5 without the citation verifier (`configs/ablations/row5f_filter_only.yaml`, all answers replayed from cache).

| Step | Difference per question | CI | p |
| --- | --- | --- | --- |
| Filter alone (row 5f vs row 4) | -2.1 | -4.4 to +0.4 | 0.10 |
| Adding the verifier (row 5 vs row 5f) | -0.2 | -2.1 to +1.7 | 0.85 |

- The filter helps 2Wiki (+5.6, p = 0.06) and hurts MuSiQue (-6.0, p = 0.03) and QuALITY (-6.0, n.s.).
- It removed a short gold answer from the evidence on 10 of 193 questions where row 4 had it; those fell from 48.3 to 12.2.
- The verifier changed 169 answers: 28 scored better, 19 worse.
- The filter was tuned on the broken index. The owner decided on 1 Jan 2027 that re-tuning it on the dev split is the first job of the next working day, before M7. Do not pick settings from the test numbers above.
