# Run `reidx_row1_test100`

split **test** · git `f31abb05d75594f6b40dbd0e6b738e65fef9bfbf-dirty` · config `41a583115f2f` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 100 | 27.0 (19.0–36.0) | 30.5 (22.2–39.2) | 40.0 (30.0–50.0) | 25.2 (16.7–35.1) | 16.1 (10.8–21.3) | — | 0 |
| custom | 32 | 15.6 (3.1–28.1) | 38.1 (27.4–48.2) | 15.6 (3.1–28.1) | 26.6 (20.8–32.5) | 48.0 (37.3–58.0) | — | 0 |
| hotpotqa | 100 | 48.0 (38.0–58.0) | 61.8 (52.9–70.4) | 61.0 (51.0–70.0) | 61.4 (52.4–69.7) | 22.3 (17.8–27.6) | — | 0 |
| musique | 100 | 30.0 (21.0–39.0) | 36.0 (27.7–44.9) | 38.0 (28.0–48.0) | 34.5 (26.0–43.6) | 15.1 (10.9–20.3) | — | 0 |
| qasper | 100 | 28.0 (19.0–37.0) | 47.7 (39.9–55.9) | 33.0 (24.0–42.0) | 49.6 (42.1–57.4) | 27.6 (23.1–32.7) | — | 0 |
| quality | 100 | 46.0 (36.0–55.0) | 49.1 (39.5–58.3) | 71.0 (62.0–80.0) | 49.1 (39.5–58.3) | 58.6 (51.0–66.1) | 70.0 (61.0–79.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 89 | 73.0 (67.7–78.4) | 75.6 (70.2–80.9) | 77.8 (72.5–82.9) | 98.9 (96.6–100.0) | 78.3 (74.4–82.2) | 70.8 (59.7–80.6) (72) |
| custom | 27 | 29.0 (16.0–43.8) | 42.0 (26.5–58.6) | 43.8 (29.0–61.7) | 22.5 (11.5–34.6) | 25.2 (14.8–36.4) | 0.0 (0.0–0.0) (2) |
| hotpotqa | 91 | 90.7 (86.3–94.5) | 94.5 (91.2–97.8) | 96.2 (93.4–98.4) | 93.2 (89.1–96.7) | 89.1 (85.6–92.3) | 88.5 (80.8–94.9) (78) |
| musique | 90 | 50.6 (44.7–57.6) | 58.7 (52.3–66.1) | 67.5 (61.6–73.8) | 70.8 (63.8–78.6) | 53.5 (47.8–59.8) | 52.3 (42.0–63.6) (88) |
| qasper | 95 | 64.4 (55.2–73.9) | 83.6 (75.9–90.0) | 97.2 (93.7–99.7) | 52.5 (44.7–60.4) | 55.3 (48.2–62.6) | 45.5 (31.8–59.1) (44) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 36.0 (33.5–38.4) | 61 | 74.2 (64.1–83.7) | 69.1 (56.4–80.0) | 73.5 (64.6–81.8) | 1377 |
| custom | 8.9 (5.2–13.3) | 26 | 75.8 (58.5–90.4) | 54.8 (35.6–73.1) | 86.8 (78.4–94.8) | 1919 |
| hotpotqa | 36.3 (34.5–37.8) | 86 | 64.1 (54.1–74.4) | 65.0 (53.8–76.2) | 85.7 (78.9–91.3) | 1174 |
| musique | 25.3 (22.4–28.4) | 71 | 67.3 (56.8–78.2) | 63.6 (51.5–75.0) | 87.9 (80.6–94.4) | 1255 |
| qasper | 16.4 (13.7–19.2) | 95 | 86.8 (80.9–92.3) | 81.8 (73.5–89.4) | 82.8 (75.8–89.5) | 1700 |
| quality | — | 100 | 49.6 (40.3–58.6) | 46.7 (34.7–58.7) | 68.8 (60.4–76.8) | 2512 |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2wiki | 11 | 21% | 73% | 35% | 1.00 | 1454 | 13.1 s | 18.9 s |
| custom | 5 | 83% | 100% | 4% | 1.00 | 2009 | 17.8 s | 32.7 s |
| hotpotqa | 9 | 43% | 67% | 9% | 1.00 | 1244 | 11.0 s | 14.2 s |
| musique | 10 | 17% | 50% | 27% | 1.00 | 1329 | 11.8 s | 19.5 s |
| qasper | 4 | 0% | 0% | 5% | 1.00 | 1784 | 16.2 s | 23.9 s |
| quality | 0 | — | — | 0% | 1.00 | 2585 | 21.5 s | 35.2 s |

## F1 by hop count

- **custom:** 1-hop 47.9 (n=21), 2-hop 20.2 (n=9), 3-hop 16.1 (n=2)
- **musique:** 2-hop 41.1 (n=56), 3-hop 37.5 (n=26), 4-hop 18.1 (n=18)
