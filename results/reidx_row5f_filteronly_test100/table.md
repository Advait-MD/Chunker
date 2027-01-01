# Run `reidx_row5f_filteronly_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `4d525446177d` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 100 | 27.0 (18.0–36.0) | 47.5 (39.9–55.6) | 38.0 (28.0–47.0) | 49.5 (41.9–57.0) | 28.5 (24.1–33.1) | — | 0 |
| musique | 100 | 23.0 (15.0–32.0) | 27.8 (19.8–36.4) | 32.0 (23.0–42.0) | 26.5 (18.6–35.9) | 13.7 (9.2–18.7) | — | 0 |
| quality | 100 | 42.0 (32.0–52.0) | 46.8 (37.1–56.1) | 61.0 (52.0–71.0) | 46.8 (37.1–56.1) | 54.1 (45.9–61.9) | 61.0 (52.0–71.0) | 0 |
| hotpotqa | 100 | 47.0 (36.0–57.0) | 62.0 (53.1–71.0) | 66.0 (57.0–75.0) | 63.7 (54.5–71.7) | 21.5 (17.1–26.2) | — | 0 |
| 2wiki | 100 | 38.0 (29.0–48.0) | 41.5 (31.8–52.1) | 47.0 (36.0–57.0) | 36.5 (27.4–46.1) | 18.0 (12.5–23.7) | — | 0 |
| custom | 32 | 12.5 (3.1–25.0) | 36.3 (27.3–45.7) | 15.6 (3.1–28.1) | 28.2 (21.9–35.0) | 44.8 (34.3–55.5) | — | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 95 | 75.4 (66.5–83.8) | 87.0 (79.5–93.0) | 95.3 (90.7–98.8) | 54.9 (47.0–62.7) | 59.2 (51.8–66.3) | 50.0 (36.4–65.9) (44) |
| musique | 90 | 62.3 (57.2–67.8) | 67.6 (62.4–73.2) | 70.7 (65.3–76.3) | 86.8 (80.8–92.3) | 66.1 (61.3–70.9) | 50.0 (39.8–60.2) (88) |
| hotpotqa | 91 | 95.1 (91.8–97.8) | 96.2 (93.4–98.4) | 97.3 (94.5–99.5) | 96.7 (94.0–98.9) | 93.3 (90.3–95.8) | 91.0 (84.6–97.4) (78) |
| 2wiki | 89 | 73.3 (68.0–78.4) | 76.4 (71.3–81.2) | 79.5 (74.4–84.6) | 100.0 (100.0–100.0) | 80.2 (76.7–83.6) | 63.9 (52.8–75.0) (72) |
| custom | 27 | 46.3 (29.6–63.0) | 51.2 (35.8–68.5) | 69.1 (54.3–84.0) | 34.0 (22.2–47.8) | 35.2 (23.3–48.5) | 0.0 (0.0–0.0) (2) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| qasper | 19.2 (16.0–22.2) | 0 | — | — | — | 1388 |
| musique | 42.1 (37.5–47.2) | 0 | — | — | — | 953 |
| quality | — | 0 | — | — | — | 1952 |
| hotpotqa | 46.2 (42.6–50.1) | 0 | — | — | — | 938 |
| 2wiki | 57.5 (51.3–63.6) | 0 | — | — | — | 848 |
| custom | 12.6 (8.9–16.3) | 0 | — | — | — | 1686 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 1251 → 875 | 4.7 | 7% | 7% | 7% | — → — | — | — |
| musique | 587 → 391 | 4.2 | 0% | 0% | 0% | — → — | — | — |
| quality | 1887 → 1390 | 4.9 | 3% | 3% | 3% | — → — | — | — |
| hotpotqa | 532 → 373 | 4.5 | 2% | 2% | 2% | — → — | — | — |
| 2wiki | 649 → 313 | 3.7 | 4% | 4% | 4% | — → — | — | — |
| custom | 1549 → 1143 | 4.9 | 3% | 3% | 3% | — → — | — | — |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 4 | 0% | 0% | 10% | 1.00 | 1479 | 0.1 s | 0.2 s |
| musique | 10 | 13% | 40% | 30% | 1.00 | 1026 | — s | — s |
| quality | 0 | 0% | — | 3% | 1.00 | 2025 | 0.2 s | 0.3 s |
| hotpotqa | 9 | 50% | 44% | 4% | 1.00 | 1013 | 0.1 s | 0.1 s |
| 2wiki | 11 | 25% | 82% | 30% | 1.00 | 928 | 0.2 s | 0.2 s |
| custom | 5 | 100% | 60% | 0% | 1.00 | 1780 | 0.3 s | 0.3 s |

## F1 by hop count

- **musique:** 2-hop 30.4 (n=56), 3-hop 36.1 (n=26), 4-hop 7.9 (n=18)
- **custom:** 1-hop 46.6 (n=21), 2-hop 16.9 (n=9), 3-hop 15.2 (n=2)
