# Run `m6_row6_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `6613490255ea` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 100 | 26.0 (17.0–35.0) | 48.7 (41.5–56.6) | 33.0 (24.0–42.0) | 50.8 (43.2–58.3) | 28.8 (24.3–33.5) | — | 0 |
| musique | 100 | 22.0 (14.0–31.0) | 27.6 (19.5–36.3) | 30.0 (21.0–40.0) | 22.9 (15.5–31.1) | 15.4 (9.9–21.4) | — | 0 |
| quality | 100 | 37.0 (27.0–47.0) | 40.8 (31.1–50.3) | 62.0 (53.0–72.0) | 40.8 (31.1–50.3) | 55.3 (47.3–63.0) | 60.0 (51.0–70.0) | 0 |
| hotpotqa | 100 | 47.0 (37.0–57.0) | 62.5 (53.7–71.0) | 68.0 (58.0–77.0) | 63.2 (54.5–70.5) | 21.9 (17.3–26.7) | — | 0 |
| 2wiki | 100 | 31.0 (21.0–40.0) | 34.4 (25.0–43.9) | 42.0 (32.0–52.0) | 29.6 (20.6–39.4) | 16.2 (11.0–21.9) | — | 0 |
| custom | 32 | 15.6 (3.1–28.1) | 36.6 (26.5–47.2) | 21.9 (6.2–37.5) | 24.9 (19.8–30.1) | 48.5 (37.7–59.2) | — | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 95 | 76.3 (67.9–84.7) | 87.8 (80.9–93.7) | 95.8 (91.8–99.1) | 55.1 (47.3–62.7) | 59.4 (52.0–66.4) | 50.0 (36.4–65.9) (44) |
| musique | 90 | 57.1 (52.5–62.1) | 61.8 (57.0–67.2) | 64.1 (58.9–69.6) | 86.5 (80.3–92.2) | 62.5 (57.9–66.9) | 45.5 (35.2–55.7) (88) |
| hotpotqa | 91 | 95.1 (91.8–97.8) | 96.2 (93.4–98.4) | 96.7 (94.0–98.9) | 96.7 (94.0–98.9) | 93.3 (90.3–95.9) | 88.5 (82.1–94.9) (78) |
| 2wiki | 89 | 70.5 (65.2–76.1) | 72.8 (67.4–77.8) | 74.2 (69.1–79.5) | 98.9 (95.5–100.0) | 77.2 (73.3–81.1) | 59.7 (47.2–70.8) (72) |
| custom | 27 | 40.7 (25.9–57.4) | 47.5 (32.1–64.2) | 56.2 (40.7–72.8) | 32.6 (20.2–46.3) | 33.4 (21.8–46.3) | 0.0 (0.0–0.0) (2) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| qasper | 19.2 (16.0–22.2) | 90 | 82.8 (74.4–90.0) | 80.9 (73.0–88.8) | 98.3 (95.6–100.0) | 1383 |
| musique | 40.4 (36.2–44.9) | 63 | 71.4 (58.7–82.5) | 69.4 (58.1–80.6) | 98.4 (95.2–100.0) | 937 |
| quality | — | 97 | 60.8 (51.3–69.6) | 50.0 (40.2–60.9) | 91.0 (85.6–95.6) | 1952 |
| hotpotqa | 46.8 (43.4–50.8) | 90 | 72.2 (63.3–81.1) | 70.0 (61.1–78.9) | 99.4 (98.3–100.0) | 914 |
| 2wiki | 54.5 (48.6–60.9) | 61 | 69.3 (57.8–80.3) | 65.5 (53.4–77.6) | 91.5 (85.2–97.3) | 867 |
| custom | 9.2 (4.6–13.8) | 25 | 85.3 (72.7–96.0) | 80.0 (64.0–96.0) | 98.0 (94.0–100.0) | 1245 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 1247 → 870 | 4.7 | 7% | 7% | 7% | 50% → 72% | 48% | 11% |
| musique | 590 → 383 | 4.1 | 0% | 0% | 0% | 52% → 62% | 52% | 10% |
| quality | 1887 → 1390 | 4.9 | 3% | 3% | 3% | 24% → 35% | 74% | 8% |
| hotpotqa | 543 → 370 | 4.4 | 2% | 2% | 2% | 44% → 62% | 61% | 16% |
| 2wiki | 724 → 327 | 3.8 | 4% | 4% | 4% | 37% → 47% | 62% | 20% |
| custom | 1587 → 790 | 5.0 | 3% | 3% | 3% | 52% → 67% | 48% | 12% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 4 | 0% | 0% | 10% | 1.44 | 2197 | 0.1 s | 0.1 s |
| musique | 10 | 19% | 70% | 33% | 1.45 | 1435 | — s | — s |
| quality | 0 | 0% | — | 3% | 2.10 | 3764 | 0.1 s | 0.2 s |
| hotpotqa | 9 | 50% | 56% | 5% | 1.75 | 1688 | 0.0 s | 0.0 s |
| 2wiki | 11 | 21% | 73% | 35% | 1.38 | 1349 | 0.0 s | 0.0 s |
| custom | 5 | 71% | 100% | 7% | 1.84 | 2165 | 0.0 s | 0.1 s |

## F1 by hop count

- **musique:** 2-hop 31.0 (n=56), 3-hop 29.4 (n=26), 4-hop 14.4 (n=18)
- **custom:** 1-hop 45.7 (n=21), 2-hop 19.1 (n=9), 3-hop 19.9 (n=2)
