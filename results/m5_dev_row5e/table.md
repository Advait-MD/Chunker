# Run `m5_dev_row5e`

split **dev** · git `f76ac237f083d465413db3cfd3ec06edf88382cd-dirty` · config `0a72cf826bf0` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 50 | 50.0 (36.0–64.0) | 63.7 (51.0–75.2) | 72.0 (60.0–82.0) | 61.9 (48.9–74.2) | 28.0 (20.2–37.0) | — | 0 |
| 2wiki | 50 | 42.0 (28.0–56.0) | 44.6 (30.6–59.5) | 58.0 (44.0–72.0) | 40.7 (27.7–55.2) | 19.0 (11.9–27.2) | — | 0 |
| musique | 50 | 24.0 (14.0–36.0) | 29.7 (19.1–42.3) | 28.0 (16.0–42.0) | 26.3 (15.7–38.3) | 13.9 (8.1–21.6) | — | 0 |
| qasper | 50 | 24.0 (12.0–36.0) | 46.4 (36.3–57.0) | 32.0 (18.0–46.0) | 46.2 (35.6–57.0) | 34.2 (26.2–42.3) | — | 0 |
| quality | 50 | 52.0 (38.0–66.0) | 55.0 (42.3–67.9) | 62.0 (48.0–74.0) | 55.0 (42.3–67.9) | 45.8 (34.1–57.2) | 66.0 (52.0–78.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 45 | 93.3 (87.8–97.8) | 97.8 (94.4–100.0) | 97.8 (94.4–100.0) | 95.4 (89.4–100.0) | 92.9 (87.9–96.8) | 90.7 (81.4–97.7) (43) |
| 2wiki | 45 | 68.3 (61.1–75.6) | 70.0 (62.8–77.2) | 71.1 (63.9–78.3) | 100.0 (100.0–100.0) | 75.7 (70.8–80.7) | 69.2 (53.8–82.1) (39) |
| musique | 45 | 60.9 (53.9–68.1) | 64.8 (57.0–71.9) | 65.9 (58.5–73.0) | 92.6 (84.8–98.5) | 67.9 (61.4–73.8) | 47.7 (34.1–61.4) (44) |
| qasper | 46 | 80.3 (69.0–89.7) | 95.7 (90.2–100.0) | 98.9 (96.7–100.0) | 53.8 (43.4–63.2) | 60.6 (53.1–67.9) | 58.8 (35.3–82.4) (17) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 47.6 (41.9–54.1) | 45 | 74.4 (61.1–86.7) | 71.1 (57.8–84.4) | 98.9 (96.7–100.0) | 967 |
| 2wiki | 58.9 (50.7–68.3) | 33 | 67.4 (51.5–82.6) | 66.7 (51.5–81.8) | 95.5 (89.4–100.0) | 867 |
| musique | 43.2 (37.3–49.8) | 36 | 68.1 (52.8–83.3) | 61.1 (44.4–77.8) | 98.6 (95.8–100.0) | 912 |
| qasper | 18.6 (14.9–22.6) | 45 | 95.6 (88.9–100.0) | 95.5 (88.6–100.0) | 97.8 (93.3–100.0) | 1328 |
| quality | — | 48 | 84.6 (74.1–93.8) | 75.6 (62.2–88.9) | 91.0 (83.1–98.3) | 2013 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 518 → 380 | 4.5 | 0% | 0% | 0% | 57% → 65% | 42% | 7% |
| 2wiki | 777 → 305 | 3.5 | 0% | 0% | 0% | 38% → 46% | 67% | 24% |
| musique | 582 → 386 | 4.0 | 2% | 2% | 2% | 44% → 58% | 56% | 3% |
| qasper | 1298 → 817 | 4.7 | 6% | 6% | 6% | 57% → 84% | 42% | 11% |
| quality | 1926 → 1493 | 5.0 | 4% | 4% | 4% | 34% → 53% | 60% | 17% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 5 | 80% | 80% | 2% | 1.38 | 1466 | 16.3 s | 21.6 s |
| 2wiki | 5 | 24% | 80% | 29% | 1.44 | 1353 | 8.5 s | 10.1 s |
| musique | 5 | 21% | 60% | 24% | 1.40 | 1410 | 10.0 s | 19.3 s |
| qasper | 2 | 20% | 50% | 8% | 1.38 | 2012 | 15.5 s | 27.1 s |
| quality | 0 | 0% | — | 4% | 1.58 | 3353 | 21.5 s | 29.4 s |

## F1 by hop count

- **musique:** 2-hop 37.1 (n=33), 3-hop 13.4 (n=13), 4-hop 21.4 (n=4)
