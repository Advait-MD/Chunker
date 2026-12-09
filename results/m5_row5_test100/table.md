# Run `m5_row5_test100`

split **test** · git `a5e2c5be54ddb8d58c6b594c70152b3e3d6c1303-dirty` · config `0a72cf826bf0` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 100 | 31.0 (21.0–40.0) | 34.4 (25.0–43.9) | 42.0 (32.0–52.0) | 29.6 (20.6–39.4) | 16.2 (11.0–21.9) | — | 0 |
| custom | 32 | 15.6 (3.1–28.1) | 38.0 (28.4–48.2) | 21.9 (6.2–37.5) | 26.5 (21.5–31.3) | 49.8 (39.4–60.2) | — | 0 |
| hotpotqa | 100 | 47.0 (37.0–57.0) | 62.5 (53.7–71.0) | 68.0 (58.0–77.0) | 63.2 (54.5–70.5) | 21.9 (17.3–26.7) | — | 0 |
| musique | 100 | 22.0 (14.0–31.0) | 27.6 (19.5–36.3) | 30.0 (21.0–40.0) | 22.9 (15.5–31.1) | 15.4 (9.9–21.4) | — | 0 |
| qasper | 100 | 26.0 (17.0–35.0) | 48.7 (41.5–56.6) | 33.0 (24.0–42.0) | 50.8 (43.2–58.3) | 28.8 (24.3–33.5) | — | 0 |
| quality | 100 | 37.0 (27.0–47.0) | 40.8 (31.1–50.3) | 62.0 (53.0–72.0) | 40.8 (31.1–50.3) | 55.3 (47.3–63.0) | 60.0 (51.0–70.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 89 | 70.5 (65.2–76.1) | 72.8 (67.4–77.8) | 74.2 (69.1–79.5) | 98.9 (95.5–100.0) | 77.2 (73.3–81.1) | 59.7 (47.2–70.8) (72) |
| custom | 27 | 40.7 (25.9–57.4) | 47.5 (32.1–64.2) | 56.2 (40.7–72.8) | 32.6 (20.2–46.3) | 33.4 (21.8–46.3) | 0.0 (0.0–0.0) (2) |
| hotpotqa | 91 | 95.1 (91.8–97.8) | 96.2 (93.4–98.4) | 96.7 (94.0–98.9) | 96.7 (94.0–98.9) | 93.3 (90.3–95.9) | 89.7 (83.3–96.2) (78) |
| musique | 90 | 57.1 (52.5–62.1) | 61.8 (57.0–67.2) | 64.1 (58.9–69.6) | 86.5 (80.3–92.2) | 62.5 (57.9–66.9) | 45.5 (35.2–55.7) (88) |
| qasper | 95 | 76.3 (67.9–84.7) | 87.8 (80.9–93.7) | 95.8 (91.8–99.1) | 55.1 (47.3–62.7) | 59.4 (52.0–66.4) | 50.0 (36.4–65.9) (44) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 54.5 (48.6–60.9) | 61 | 69.3 (57.8–80.3) | 65.5 (53.4–77.6) | 91.5 (85.2–97.3) | 867 |
| custom | 8.9 (5.2–13.3) | 26 | 85.9 (73.7–96.2) | 76.9 (57.7–92.3) | 98.1 (94.2–100.0) | 1274 |
| hotpotqa | 46.5 (42.9–50.3) | 91 | 72.5 (63.7–81.3) | 70.3 (60.4–80.2) | 99.5 (98.4–100.0) | 935 |
| musique | 40.4 (36.2–44.9) | 63 | 71.4 (58.7–82.5) | 69.4 (58.1–80.6) | 98.4 (95.2–100.0) | 937 |
| qasper | 19.2 (16.0–22.2) | 90 | 82.8 (74.4–90.0) | 80.9 (73.0–88.8) | 98.3 (95.6–100.0) | 1383 |
| quality | — | 97 | 60.8 (51.3–69.6) | 50.0 (40.2–60.9) | 91.0 (85.6–95.6) | 1952 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 724 → 327 | 3.8 | 4% | 4% | 4% | 37% → 47% | 62% | 20% |
| custom | 1576 → 780 | 5.0 | 3% | 3% | 3% | 51% → 66% | 50% | 12% |
| hotpotqa | 541 → 372 | 4.4 | 2% | 2% | 2% | 44% → 62% | 62% | 15% |
| musique | 590 → 383 | 4.1 | 0% | 0% | 0% | 52% → 62% | 52% | 10% |
| qasper | 1247 → 870 | 4.7 | 7% | 7% | 7% | 50% → 72% | 48% | 11% |
| quality | 1887 → 1390 | 4.9 | 3% | 3% | 3% | 24% → 35% | 74% | 8% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 11 | 21% | 73% | 35% | 1.38 | 1349 | 14.5 s | 31.9 s |
| custom | 5 | 83% | 100% | 4% | 1.41 | 2009 | 19.9 s | 40.2 s |
| hotpotqa | 9 | 56% | 56% | 4% | 1.56 | 1625 | 16.4 s | 24.0 s |
| musique | 10 | 19% | 70% | 33% | 1.33 | 1382 | 12.5 s | 23.9 s |
| qasper | 4 | 0% | 0% | 10% | 1.43 | 2193 | 20.6 s | 41.0 s |
| quality | 0 | 0% | — | 3% | 1.72 | 3600 | 29.7 s | 39.7 s |

## F1 by hop count

- **custom:** 1-hop 47.8 (n=21), 2-hop 19.1 (n=9), 3-hop 19.9 (n=2)
- **musique:** 2-hop 31.0 (n=56), 3-hop 29.4 (n=26), 4-hop 14.4 (n=18)
