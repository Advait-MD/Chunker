# Run `reidx_row6_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `0c29938fc7fa` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 100 | 27.0 (18.0–36.0) | 49.4 (41.9–57.5) | 34.0 (25.0–43.0) | 51.5 (44.0–59.4) | 28.9 (24.4–33.6) | — | 0 |
| musique | 100 | 22.0 (14.0–30.0) | 27.5 (19.3–35.7) | 32.0 (23.0–41.0) | 26.1 (17.9–35.1) | 14.0 (9.4–19.0) | — | 0 |
| quality | 100 | 37.0 (27.0–47.0) | 40.8 (31.1–50.3) | 62.0 (53.0–72.0) | 40.8 (31.1–50.3) | 55.3 (47.3–63.0) | 60.0 (51.0–70.0) | 0 |
| hotpotqa | 100 | 45.0 (35.0–56.0) | 61.3 (51.9–70.1) | 67.0 (57.0–77.0) | 62.9 (54.3–70.2) | 20.8 (16.3–25.5) | — | 0 |
| 2wiki | 100 | 37.0 (27.0–47.0) | 41.5 (31.6–51.3) | 47.0 (36.0–57.0) | 36.6 (27.1–46.4) | 18.4 (12.8–24.2) | — | 0 |
| custom | 32 | 9.4 (0.0–21.9) | 33.1 (24.5–43.4) | 12.5 (3.1–25.0) | 28.2 (21.8–35.2) | 46.2 (35.6–56.8) | — | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 95 | 75.4 (66.5–83.8) | 87.0 (79.5–93.0) | 95.3 (90.7–98.8) | 54.9 (47.0–62.7) | 59.2 (51.8–66.3) | 50.0 (36.4–65.9) (44) |
| musique | 90 | 62.3 (57.2–67.8) | 67.6 (62.4–73.2) | 70.7 (65.3–76.3) | 86.8 (80.8–92.3) | 66.1 (61.3–70.9) | 50.0 (39.8–60.2) (88) |
| hotpotqa | 91 | 95.1 (91.8–97.8) | 96.2 (93.4–98.4) | 97.3 (94.5–99.5) | 96.7 (94.0–98.9) | 93.3 (90.3–95.8) | 89.7 (82.1–96.2) (78) |
| 2wiki | 89 | 73.3 (68.0–78.4) | 76.4 (71.3–81.2) | 79.5 (74.4–84.6) | 100.0 (100.0–100.0) | 80.2 (76.7–83.6) | 63.9 (52.8–75.0) (72) |
| custom | 27 | 46.3 (29.6–63.0) | 51.2 (35.8–68.5) | 69.1 (54.3–84.0) | 34.0 (22.2–47.8) | 35.2 (23.3–48.5) | 0.0 (0.0–0.0) (2) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| qasper | 19.2 (16.0–22.2) | 90 | 82.8 (74.4–90.0) | 80.9 (73.0–88.8) | 98.3 (95.6–100.0) | 1388 |
| musique | 42.1 (37.5–47.2) | 69 | 75.6 (65.5–85.0) | 69.6 (58.0–79.7) | 98.8 (96.9–100.0) | 953 |
| quality | — | 97 | 60.8 (51.3–69.6) | 50.0 (40.2–60.9) | 91.0 (85.6–95.6) | 1952 |
| hotpotqa | 46.6 (43.3–50.4) | 91 | 73.6 (63.7–82.4) | 70.3 (60.4–79.1) | 99.5 (98.4–100.0) | 917 |
| 2wiki | 57.5 (51.3–63.6) | 64 | 71.9 (60.9–82.8) | 71.0 (59.7–82.3) | 94.3 (88.8–98.4) | 848 |
| custom | 12.6 (8.9–16.3) | 29 | 82.8 (69.0–93.2) | 79.3 (65.5–93.1) | 100.0 (100.0–100.0) | 1686 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 1251 → 875 | 4.7 | 7% | 7% | 7% | 51% → 72% | 47% | 11% |
| musique | 587 → 391 | 4.2 | 0% | 0% | 0% | 44% → 59% | 55% | 9% |
| quality | 1887 → 1390 | 4.9 | 3% | 3% | 3% | 24% → 35% | 74% | 8% |
| hotpotqa | 534 → 371 | 4.4 | 2% | 2% | 2% | 45% → 62% | 59% | 15% |
| 2wiki | 649 → 313 | 3.7 | 4% | 4% | 4% | 40% → 52% | 59% | 20% |
| custom | 1549 → 1143 | 4.9 | 3% | 3% | 3% | 57% → 77% | 52% | 10% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 4 | 0% | 0% | 10% | 1.43 | 2197 | 0.0 s | 0.1 s |
| musique | 10 | 13% | 40% | 30% | 1.50 | 1483 | — s | — s |
| quality | 0 | 0% | — | 3% | 2.10 | 3764 | 0.1 s | 0.1 s |
| hotpotqa | 9 | 44% | 44% | 5% | 1.74 | 1676 | 0.0 s | 0.0 s |
| 2wiki | 11 | 25% | 82% | 30% | 1.38 | 1310 | 0.0 s | 0.0 s |
| custom | 5 | 100% | 60% | 0% | 1.81 | 2843 | 0.0 s | 0.0 s |

## F1 by hop count

- **musique:** 2-hop 32.2 (n=56), 3-hop 33.2 (n=26), 4-hop 4.6 (n=18)
- **custom:** 1-hop 42.0 (n=21), 2-hop 15.7 (n=9), 3-hop 19.1 (n=2)
