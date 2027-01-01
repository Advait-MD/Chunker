# Run `reidx_row2_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `c83783168ae1` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 100 | 33.0 (23.0–42.0) | 35.3 (25.9–44.5) | 41.0 (31.0–51.0) | 32.9 (23.2–42.3) | 14.2 (9.6–19.5) | — | 0 |
| custom | 32 | 15.6 (3.1–28.1) | 41.7 (32.2–51.2) | 15.6 (3.1–28.1) | 30.9 (24.7–37.1) | 51.4 (41.5–60.7) | — | 0 |
| hotpotqa | 100 | 45.0 (35.0–55.0) | 58.4 (49.6–66.9) | 60.0 (51.0–69.0) | 57.6 (48.9–66.0) | 21.8 (17.2–27.3) | — | 0 |
| musique | 100 | 28.0 (19.0–38.0) | 34.0 (25.4–43.0) | 36.0 (26.0–45.0) | 27.8 (19.9–36.8) | 18.7 (12.9–24.9) | — | 0 |
| qasper | 100 | 26.0 (18.0–34.0) | 45.9 (38.4–53.6) | 33.0 (24.0–42.0) | 47.8 (40.6–55.9) | 24.8 (20.5–29.6) | — | 0 |
| quality | 100 | 42.0 (33.0–51.0) | 47.1 (38.4–55.8) | 64.0 (55.0–74.0) | 47.1 (38.4–55.8) | 55.3 (48.1–63.5) | 60.0 (51.0–70.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 89 | 71.3 (66.0–76.4) | 77.0 (72.2–82.0) | 79.5 (74.4–84.6) | 97.1 (93.8–99.4) | 77.3 (73.7–80.8) | 65.3 (54.2–76.4) (72) |
| custom | 27 | 35.2 (20.4–51.9) | 53.7 (37.0–70.4) | 69.1 (54.3–84.0) | 25.5 (15.5–37.8) | 30.5 (19.7–43.1) | 0.0 (0.0–0.0) (2) |
| hotpotqa | 91 | 85.7 (80.8–90.7) | 93.4 (90.1–96.7) | 97.3 (94.5–99.5) | 93.9 (90.0–97.3) | 85.8 (82.4–89.1) | 80.8 (70.5–88.5) (78) |
| musique | 90 | 51.2 (46.4–56.8) | 59.9 (54.8–65.6) | 70.7 (65.3–76.3) | 77.3 (70.5–84.2) | 56.9 (52.1–62.0) | 45.5 (35.2–55.7) (88) |
| qasper | 95 | 64.5 (54.7–73.7) | 83.1 (75.3–90.2) | 95.3 (90.7–98.8) | 43.3 (36.2–50.9) | 49.5 (42.7–56.0) | 40.9 (27.3–54.5) (44) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 35.5 (33.0–37.8) | 65 | 70.5 (60.8–80.0) | 67.2 (55.7–78.7) | 78.8 (71.0–85.5) | 1139 |
| custom | 9.6 (5.9–13.3) | 27 | 74.7 (58.3–88.9) | 65.6 (45.4–82.3) | 84.3 (73.2–94.0) | 2057 |
| hotpotqa | 34.3 (32.3–36.3) | 87 | 67.0 (57.7–76.2) | 67.3 (58.0–77.2) | 86.0 (79.7–92.0) | 1118 |
| musique | 26.4 (24.0–29.1) | 61 | 64.8 (52.5–77.0) | 57.0 (43.8–70.2) | 89.3 (82.2–95.4) | 1135 |
| qasper | 15.8 (13.3–18.3) | 93 | 82.0 (75.1–88.5) | 77.8 (69.5–86.0) | 81.6 (75.1–87.6) | 1807 |
| quality | — | 99 | 52.6 (44.0–61.7) | 44.1 (32.4–57.4) | 64.8 (55.4–73.7) | 2508 |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 11 | 17% | 55% | 33% | 1.00 | 1216 | 11.7 s | 17.9 s |
| custom | 5 | 100% | 100% | 0% | 1.00 | 2147 | 18.9 s | 32.3 s |
| hotpotqa | 9 | 46% | 67% | 8% | 1.00 | 1190 | 10.9 s | 15.1 s |
| musique | 10 | 23% | 90% | 33% | 1.00 | 1208 | 11.1 s | 17.9 s |
| qasper | 4 | 0% | 0% | 7% | 1.00 | 1891 | 16.9 s | 24.6 s |
| quality | 0 | 0% | — | 1% | 1.00 | 2578 | 21.0 s | 27.9 s |

## F1 by hop count

- **custom:** 1-hop 54.0 (n=21), 2-hop 18.6 (n=9), 3-hop 17.0 (n=2)
- **musique:** 2-hop 41.7 (n=56), 3-hop 28.0 (n=26), 4-hop 18.9 (n=18)
