# Run `reidx_row4_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `792a6804f91c` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 100 | 34.0 (24.0–44.0) | 35.9 (26.0–45.9) | 42.0 (32.0–53.0) | 31.3 (21.6–40.4) | 15.6 (10.4–21.2) | — | 0 |
| custom | 32 | 15.6 (3.1–28.1) | 39.5 (29.6–49.7) | 18.8 (6.2–31.2) | 28.3 (22.8–34.3) | 52.3 (41.0–62.7) | — | 0 |
| hotpotqa | 100 | 48.0 (37.0–58.0) | 63.1 (54.0–71.2) | 63.0 (54.0–72.0) | 65.0 (56.3–72.9) | 20.3 (16.0–24.9) | — | 0 |
| musique | 100 | 26.0 (18.0–35.0) | 33.8 (25.3–42.2) | 38.0 (29.0–47.0) | 32.0 (23.5–41.9) | 14.1 (9.9–18.9) | — | 0 |
| qasper | 100 | 28.0 (20.0–37.0) | 49.8 (42.0–58.2) | 41.0 (31.0–51.0) | 51.9 (43.9–59.4) | 29.2 (24.8–33.9) | — | 0 |
| quality | 100 | 42.0 (33.0–51.0) | 46.2 (37.0–55.4) | 67.0 (58.0–76.0) | 46.2 (37.0–55.4) | 59.2 (51.0–67.0) | 67.0 (57.0–76.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 89 | 73.3 (68.0–78.4) | 76.4 (71.3–81.2) | 79.5 (74.4–84.6) | 100.0 (100.0–100.0) | 80.2 (76.7–83.6) | 66.7 (55.6–77.8) (72) |
| custom | 27 | 46.3 (29.6–63.0) | 51.2 (35.8–68.5) | 69.1 (54.3–84.0) | 34.0 (22.2–47.8) | 35.2 (23.3–48.5) | 0.0 (0.0–0.0) (2) |
| hotpotqa | 91 | 95.1 (91.8–97.8) | 96.2 (93.4–98.4) | 97.3 (94.5–99.5) | 96.7 (94.0–98.9) | 93.3 (90.3–95.8) | 92.3 (85.9–97.4) (78) |
| musique | 90 | 62.3 (57.2–67.8) | 67.6 (62.4–73.2) | 70.7 (65.3–76.3) | 86.8 (80.8–92.3) | 66.1 (61.3–70.9) | 56.8 (46.6–67.0) (88) |
| qasper | 95 | 75.4 (67.0–83.7) | 87.0 (80.0–93.3) | 95.3 (90.9–98.8) | 54.9 (47.3–62.2) | 59.2 (52.3–66.0) | 52.3 (38.6–68.2) (44) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 37.1 (34.4–40.0) | 61 | 66.3 (55.7–76.2) | 64.6 (52.7–76.2) | 78.1 (70.1–85.1) | 1333 |
| custom | 12.6 (8.9–16.3) | 27 | 81.0 (68.2–91.9) | 75.3 (58.7–89.3) | 70.6 (55.7–83.9) | 2169 |
| hotpotqa | 38.0 (36.7–39.1) | 90 | 67.2 (58.3–76.1) | 67.3 (57.1–77.4) | 84.1 (77.8–90.2) | 1161 |
| musique | 32.2 (29.8–34.9) | 67 | 68.9 (58.5–79.1) | 61.4 (50.8–72.5) | 90.0 (82.8–95.5) | 1205 |
| qasper | 17.9 (15.6–20.2) | 96 | 82.6 (74.9–89.0) | 78.5 (69.8–86.7) | 75.6 (68.7–82.9) | 1897 |
| quality | — | 100 | 52.5 (43.2–61.8) | 56.0 (44.0–68.0) | 70.2 (61.8–78.3) | 2507 |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 11 | 21% | 73% | 35% | 1.00 | 1413 | 13.1 s | 18.7 s |
| custom | 5 | 100% | 100% | 0% | 1.00 | 2270 | 19.2 s | 27.2 s |
| hotpotqa | 9 | 40% | 44% | 7% | 1.00 | 1235 | 10.7 s | 13.7 s |
| musique | 10 | 15% | 50% | 31% | 1.00 | 1280 | 11.5 s | 17.4 s |
| qasper | 4 | 0% | 0% | 4% | 1.00 | 1985 | 20.0 s | 25.3 s |
| quality | 0 | — | — | 0% | 1.00 | 2573 | — s | — s |

## F1 by hop count

- **custom:** 1-hop 50.7 (n=21), 2-hop 18.5 (n=9), 3-hop 16.0 (n=2)
- **musique:** 2-hop 35.6 (n=56), 3-hop 42.5 (n=26), 4-hop 15.9 (n=18)
