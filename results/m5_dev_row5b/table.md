# Run `m5_dev_row5b`

split **dev** · git `a73be9b792dacf0983167289b5e7c06ff5100fca-dirty` · config `898b9123e5b7` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 50 | 46.0 (32.0–60.0) | 62.8 (50.4–74.4) | 74.0 (62.0–86.0) | 63.1 (50.2–75.0) | 26.5 (19.0–34.8) | — | 0 |
| 2wiki | 50 | 40.0 (28.0–54.0) | 40.9 (28.0–55.8) | 58.0 (44.0–72.0) | 36.5 (23.2–51.1) | 18.1 (11.1–26.2) | — | 0 |
| musique | 50 | 24.0 (12.0–36.0) | 30.5 (19.7–43.0) | 30.0 (18.0–44.0) | 25.0 (14.4–36.8) | 15.9 (8.8–24.0) | — | 0 |
| qasper | 50 | 18.0 (8.0–28.0) | 41.8 (31.9–52.2) | 28.0 (16.0–40.0) | 41.5 (31.2–52.3) | 31.8 (24.3–40.7) | — | 0 |
| quality | 50 | 52.0 (38.0–66.0) | 55.1 (42.7–67.7) | 66.0 (54.0–80.0) | 55.1 (42.7–67.7) | 47.4 (35.8–59.4) | 72.0 (60.0–84.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 45 | 93.3 (87.8–97.8) | 97.8 (94.4–100.0) | 97.8 (94.4–100.0) | 95.4 (89.4–100.0) | 92.9 (87.9–96.8) | 90.7 (81.4–97.7) (43) |
| 2wiki | 45 | 68.3 (61.1–75.6) | 70.0 (62.8–77.2) | 71.1 (63.9–78.3) | 100.0 (100.0–100.0) | 75.7 (70.8–80.7) | 69.2 (53.8–82.1) (39) |
| musique | 45 | 60.9 (53.9–68.1) | 64.8 (57.0–71.9) | 65.9 (58.5–73.0) | 92.6 (84.8–98.5) | 67.9 (61.4–73.8) | 47.7 (34.1–61.4) (44) |
| qasper | 46 | 80.3 (69.0–89.7) | 95.7 (90.2–100.0) | 98.9 (96.7–100.0) | 53.8 (43.4–63.2) | 60.6 (53.1–67.9) | 41.2 (17.6–64.7) (17) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 47.6 (41.9–54.1) | 46 | 65.2 (52.2–78.3) | 69.5 (56.1–82.9) | 85.9 (77.2–94.6) | 946 |
| 2wiki | 58.9 (50.7–68.3) | 33 | 56.1 (42.4–71.2) | 62.1 (41.4–79.3) | 67.7 (56.1–79.3) | 848 |
| musique | 44.7 (38.4–51.3) | 37 | 63.5 (48.6–78.4) | 62.5 (44.6–80.4) | 73.0 (58.1–86.5) | 878 |
| qasper | 19.7 (14.7–24.8) | 45 | 91.1 (82.2–97.8) | 92.9 (84.3–100.0) | 68.3 (55.0–79.5) | 1192 |
| quality | — | 48 | 81.4 (71.4–90.8) | 74.3 (59.5–86.5) | 66.8 (55.0–78.7) | 1827 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 518 → 365 | 4.3 | 0% | 0% | 0% | 57% → 57% | 0% | 0% |
| 2wiki | 777 → 293 | 3.4 | 0% | 0% | 0% | 38% → 38% | 0% | 0% |
| musique | 582 → 359 | 3.7 | 2% | 2% | 2% | 44% → 44% | 0% | 0% |
| qasper | 1298 → 690 | 3.8 | 6% | 6% | 6% | 58% → 58% | 0% | 0% |
| quality | 1926 → 1310 | 4.0 | 4% | 4% | 4% | 39% → 39% | 0% | 0% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 5 | 75% | 60% | 2% | 1.00 | 1019 | 10.2 s | 16.1 s |
| 2wiki | 5 | 24% | 80% | 29% | 1.00 | 924 | 9.6 s | 14.1 s |
| musique | 5 | 31% | 80% | 20% | 1.00 | 950 | 9.1 s | 14.0 s |
| qasper | 2 | 20% | 50% | 8% | 1.00 | 1278 | 14.9 s | 21.3 s |
| quality | 0 | 0% | — | 4% | 1.00 | 1905 | 17.2 s | 26.8 s |

## F1 by hop count

- **musique:** 2-hop 37.9 (n=33), 3-hop 14.4 (n=13), 4-hop 21.4 (n=4)
