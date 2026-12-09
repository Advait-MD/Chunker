# Run `m5_dev_row5a`

split **dev** · git `c24a41af9b721d15eec27c9da51b220ae4701cc4-dirty` · config `f55bada0c039` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 50 | 42.0 (30.0–56.0) | 43.5 (30.6–58.0) | 56.0 (42.0–70.0) | 39.4 (26.7–54.3) | 17.6 (10.7–25.6) | — | 0 |
| hotpotqa | 50 | 52.0 (38.0–66.0) | 67.4 (55.4–77.7) | 74.0 (62.0–86.0) | 63.8 (50.6–76.4) | 29.2 (21.6–37.7) | — | 0 |
| musique | 50 | 28.0 (16.0–40.0) | 34.8 (22.6–47.2) | 36.0 (24.0–50.0) | 27.5 (16.5–40.3) | 18.7 (10.7–28.5) | — | 0 |
| qasper | 50 | 24.0 (12.0–36.0) | 47.7 (37.1–57.3) | 34.0 (22.0–48.0) | 47.6 (37.3–58.4) | 33.1 (25.3–41.8) | — | 0 |
| quality | 50 | 54.0 (40.0–68.0) | 58.3 (45.5–70.9) | 68.0 (54.0–80.0) | 58.3 (45.5–70.9) | 47.4 (36.1–58.7) | 66.0 (52.0–78.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 45 | 68.3 (61.1–75.6) | 70.0 (62.8–77.2) | 71.1 (63.9–78.3) | 100.0 (100.0–100.0) | 75.7 (70.8–80.7) | 66.7 (51.3–79.5) (39) |
| hotpotqa | 45 | 93.3 (87.8–97.8) | 97.8 (94.4–100.0) | 97.8 (94.4–100.0) | 95.4 (89.4–100.0) | 92.9 (87.9–96.8) | 90.7 (81.4–97.7) (43) |
| musique | 45 | 60.9 (53.9–68.1) | 64.8 (57.0–71.9) | 65.9 (58.5–73.0) | 92.6 (84.8–98.5) | 67.9 (61.4–73.8) | 45.5 (29.5–59.1) (44) |
| qasper | 46 | 80.3 (69.0–89.7) | 95.7 (90.2–100.0) | 98.9 (96.7–100.0) | 53.8 (43.4–63.2) | 60.6 (53.1–67.9) | 41.2 (17.6–64.7) (17) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 58.9 (50.7–68.3) | 31 | 53.8 (37.6–71.0) | 57.1 (39.3–75.0) | 75.3 (62.4–86.6) | 800 |
| hotpotqa | 48.0 (42.6–54.5) | 42 | 67.9 (54.8–82.1) | 71.2 (57.5–85.0) | 91.7 (84.5–97.6) | 881 |
| musique | 44.7 (38.4–51.3) | 30 | 58.3 (41.6–75.0) | 45.8 (25.0–66.7) | 78.3 (63.3–91.7) | 823 |
| qasper | 18.8 (14.2–23.8) | 45 | 94.4 (87.8–98.9) | 95.8 (88.9–100.0) | 74.4 (62.2–86.7) | 1194 |
| quality | — | 48 | 75.7 (63.2–86.1) | 61.8 (47.4–77.6) | 69.3 (56.9–80.7) | 1852 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 777 → 255 | 3.4 | 0% | 0% | 0% | 37% → 37% | 0% | 0% |
| hotpotqa | 518 → 311 | 4.3 | 0% | 0% | 0% | 63% → 63% | 0% | 0% |
| musique | 582 → 312 | 3.7 | 2% | 2% | 2% | 35% → 35% | 0% | 0% |
| qasper | 1298 → 692 | 3.8 | 6% | 6% | 6% | 65% → 65% | 0% | 0% |
| quality | 1926 → 1340 | 4.0 | 4% | 4% | 4% | 34% → 34% | 0% | 0% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 5 | 21% | 80% | 33% | 1.00 | 876 | 11.4 s | 16.4 s |
| hotpotqa | 5 | 62% | 100% | 7% | 1.00 | 953 | 11.7 s | 17.3 s |
| musique | 5 | 25% | 100% | 33% | 1.00 | 893 | 10.8 s | 19.6 s |
| qasper | 2 | 20% | 50% | 8% | 1.00 | 1281 | 17.1 s | 28.5 s |
| quality | 0 | 0% | — | 4% | 1.00 | 1933 | 22.0 s | 34.8 s |

## F1 by hop count

- **musique:** 2-hop 42.9 (n=33), 3-hop 10.5 (n=13), 4-hop 46.4 (n=4)
