# M6: Question router

| | |
| --- | --- |
| **Worked on** | 28 December 2026 and 1 January 2027, about 4 hours |
| **Status** | Done |
| **Ablation row** | Row 6 (row 5 + router) |
| **Working notes** | [M6_NOTES.md](../M6_NOTES.md); full tables in [ROWS_AFTER_M6.md](../ROWS_AFTER_M6.md) |

## Goal

Decide what kind of question has arrived before doing any work, without asking a language model every time.

## What was built

Three steps, from cheapest to most expensive. Each one passes the question on only if it isn't sure:

| Step | How it decides | Share of questions | Right when used |
| --- | --- | --- | --- |
| L0 rules | Fixed patterns | 11% | 100% |
| L1 similarity | Compares the question with typical examples of each type | 74% | 95% |
| L2 model | Asks `qwen2.5:3b` | 15% | 48% |

Routes: small talk, cached answer, single-step, thematic, multi-step and out of scope.

| Part | Where |
| --- | --- |
| State machine: every allowed step, in one table | `apex/router/dsm.py` |
| Rules, similarity, model | `apex/router/rules.py`, `semantic.py`, `llm_router.py` |
| Rule miner: proposes new rules from past questions | `apex/router/rule_miner.py` |
| Router benchmark | `apex/eval/router_bench.py` |

## Results

| | Ask a model every time | APEX router |
| --- | --- | --- |
| Right route, 1,322 test questions | 66.4% | **88.2%** |
| Right route, custom set (32) | **71.9%** | 50.0% |
| Routing calls per 1,000 questions | 1,000 | **154** |
| Routing time, median | 703 ms | **42 ms** |
| All model calls per question, 532-question run | 2.49 | **1.64** |

- **Target of 40% fewer calls:** met for routing calls (84% fewer in the 532-question run), missed when answer calls are counted too (34% fewer).
- **Answers are unchanged:** 530 of 532 match row 5, and the average score is the same, 45.5. This is expected, because every question still follows the same path until M7 adds multi-step search.
- **The rule miner ran once.** One rule passed its test ("contains *where*" means multi-step), but it reflects how these datasets are worded, so it isn't used.

## The index bug

While testing the router, the same question was sent down different routes in two places. The cause was serious:

- Passages had been turned into vectors on 12 November with Ollama 0.13.1, and benchmark questions with 0.40.16. The two versions give **different vectors for the same text**: median similarity 0.74 to 0.78 instead of 1.0, on the two datasets checked.
- Vector search was therefore badly weakened in every benchmark run from M2 to M5.

**Fixed:**
- Stored vectors are now labelled with the Ollama version.
- The system checks three stored passages at start-up and stops if they don't match.
- The index was rebuilt as `apex_db_v2/`, and rows 1, 2, 4, 5 and 6 were run again.

**Effect:** the baseline rose from 37.8 to 47.3, and APEX's apparent lead disappeared. See [the overall results](../APEX_OVERALL_RESULTS.md).

A smaller fault was fixed on 1 January: one unfinished Ollama reply had been cached and made one row 4 question fail. Unfinished replies are no longer stored, and that question was redone.

## Limits

- **Correct routes are labelled by dataset, not by hand**, so the router partly learns each dataset's style. That probably explains its weaker result on the custom set.
- It wrongly refused 2 real questions out of 532.
- The small talk and out-of-scope examples were written by the AI assistant that built the router, not collected from users.

## Run it

```powershell
ollama pull qwen2.5:3b
python -m apex.api.cli --config configs/ablations/row6_router.yaml query "Your question"
```
