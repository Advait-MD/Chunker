# M2: Evaluation harness

| | |
| --- | --- |
| **Worked on** | 12 November 2026 |
| **Status** | Done, merged ([PR 4](https://github.com/Advait-MD/Chunker/pull/4), landed through [PR 5](https://github.com/Advait-MD/Chunker/pull/5)) |
| **Ablation row** | None of its own. It measures every row |
| **Working notes** | [M2_NOTES.md](../M2_NOTES.md) |

## Goal

Make it possible to say, with numbers and error bars, whether each new part helps.

## What was built

| Part | Where |
| --- | --- |
| Dataset download and fixed question samples | `scripts/fetch_benchmarks.py`, `apex/eval/splits/` |
| Metrics | `apex/eval/metrics.py` |
| Runner: resumable, one saved row per question | `apex/eval/run.py`, `apex/eval/suite.py` |
| Paired comparison of two runs | `python -m apex.eval.suite compare A B` |

### Datasets

| Dataset | What it tests | Questions (practice / test) |
| --- | --- | --- |
| QASPER | Long scientific papers | 50 / 250 |
| QuALITY | Long stories, multiple choice | 50 / 250 |
| MuSiQue | 2 to 4 linked facts | 50 / 250 |
| HotpotQA | 2 linked facts | 50 / 250 |
| 2WikiMultihopQA | 2 linked facts | 50 / 250 |
| Custom | Four books | 0 / 32 |

About 10% of the MuSiQue, HotpotQA and 2Wiki questions had their evidence removed on purpose, to test whether the system admits it can't answer.

### What is measured

- **Retrieval:** Recall@5/10/20, MRR and nDCG@10, matched on the evidence text, so any way of chunking can be scored.
- **Answers:** exact match, token F1, multiple-choice accuracy.
- **Refusals:** wrong refusals, and unanswerable questions caught.
- **Cost:** model calls, tokens and time.
- **Certainty:** 95% bootstrap intervals, and paired tests on the same questions.

## Main decisions

- **Settings are chosen on practice questions only.** Test questions are used once per setup.
- **From M3 on, answers are scored on the first 100 test questions per dataset** plus the 32 custom ones, 532 in total. This was needed to fit the laptop.
- **The AI judge was dropped.** In trials, `gemma3:4b` marked unsupported claims as supported, and its final version left 2 of 8 questions incomplete. M5's citation checker replaced it for faithfulness and citations. Answer relevance is still not measured.

## Results

M2's first baseline is replaced by the corrected one:

| | M2, November (old index) | Corrected, January |
| --- | --- | --- |
| Baseline score, average of 6 datasets, 532 questions | 37.8 | **47.3** |
| Baseline Recall@10, average of 5 datasets, 936 questions | 42.0% | **73.0%** |

The old baseline looked much weaker than it was, which made every later milestone look better than it was. The bug is explained in [M6](M6_ROUTER.md#the-index-bug).

## Problems found

- **Ollama was upgraded from 0.13.1 to 0.40.16 during M2.** The notes called the effect on stored vectors "expected to be negligible", and it was never measured. That assumption was wrong and caused the index bug.
- **A prompt change removed inline citations.** It was caught and fixed before the baseline run.

## Limits

- The custom set has 32 questions; the plan asked for 100 to 200.
- QuALITY has no evidence labels, so retrieval can't be scored there.
- NarrativeQA, which was on the original list, is not included.
