# Run `m5_dev_row5c`

split **dev** · git `a73be9b792dacf0983167289b5e7c06ff5100fca-dirty` · config `e081876d2321` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 50 | 48.0 (34.0–62.0) | 61.7 (49.4–73.1) | 70.0 (56.0–82.0) | 61.9 (48.9–74.2) | 26.0 (18.3–34.5) | — | 0 |
| 2wiki | 50 | 42.0 (28.0–56.0) | 44.6 (30.6–59.5) | 58.0 (44.0–72.0) | 40.7 (27.7–55.2) | 19.0 (11.9–27.2) | — | 0 |
| musique | 50 | 26.0 (14.0–38.0) | 31.7 (20.5–44.8) | 30.0 (18.0–44.0) | 26.3 (15.7–38.3) | 15.9 (8.9–24.1) | — | 0 |
| qasper | 50 | 18.0 (8.0–28.0) | 43.3 (33.5–53.5) | 28.0 (16.0–40.0) | 43.0 (32.7–53.2) | 33.2 (25.4–41.6) | — | 0 |
| quality | 50 | 52.0 (40.0–66.0) | 55.2 (43.1–68.1) | 64.0 (50.0–78.0) | 55.2 (43.1–68.1) | 47.2 (35.0–58.8) | 66.0 (52.0–78.0) | 0 |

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
| hotpotqa | 47.6 (41.9–54.1) | 46 | 75.0 (62.0–87.0) | 71.7 (58.7–84.8) | 98.9 (96.7–100.0) | 946 |
| 2wiki | 58.9 (50.7–68.3) | 33 | 67.4 (51.5–82.6) | 66.7 (51.5–81.8) | 95.5 (89.4–100.0) | 848 |
| musique | 44.7 (38.4–51.3) | 37 | 70.3 (54.1–83.8) | 62.2 (48.6–78.4) | 100.0 (100.0–100.0) | 878 |
| qasper | 19.7 (14.7–24.8) | 45 | 93.3 (84.4–100.0) | 93.0 (83.7–100.0) | 95.6 (88.9–100.0) | 1192 |
| quality | — | 48 | 84.4 (74.0–93.8) | 80.0 (68.8–91.1) | 91.7 (84.4–99.0) | 1827 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 518 → 365 | 4.3 | 0% | 0% | 0% | 57% → 65% | 43% | 9% |
| 2wiki | 777 → 293 | 3.4 | 0% | 0% | 0% | 38% → 46% | 67% | 24% |
| musique | 582 → 359 | 3.7 | 2% | 2% | 2% | 44% → 57% | 59% | 8% |
| qasper | 1298 → 690 | 3.8 | 6% | 6% | 6% | 58% → 82% | 44% | 11% |
| quality | 1926 → 1310 | 4.0 | 4% | 4% | 4% | 39% → 56% | 56% | 21% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hotpotqa | 5 | 75% | 60% | 2% | 1.40 | 1459 | — s | — s |
| 2wiki | 5 | 24% | 80% | 29% | 1.44 | 1334 | — s | — s |
| musique | 5 | 31% | 80% | 20% | 1.44 | 1390 | 0.1 s | 0.1 s |
| qasper | 2 | 20% | 50% | 8% | 1.40 | 1842 | 0.0 s | 0.1 s |
| quality | 0 | 0% | — | 4% | 1.54 | 2988 | 0.1 s | 0.1 s |

## F1 by hop count

- **musique:** 2-hop 40.2 (n=33), 3-hop 13.4 (n=13), 4-hop 21.4 (n=4)
