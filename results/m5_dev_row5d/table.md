# Run `m5_dev_row5d`

split **dev** · git `a73be9b792dacf0983167289b5e7c06ff5100fca-dirty` · config `9ec41548685e` · generator `qwen2.5:7b` · Ollama 0.40.16 (vulkan)

Scores are % with 95% bootstrap CIs. Answer metrics cover all questions, with an abstention scored as the answer "Unanswerable". Retrieval metrics cover answerable questions with gold evidence.

## Answers

EM and F1 use the `short_answer` field; *F1 long* scores the full cited answer (as in M1).

| Dataset | n | EM | F1 | Acc (gold in answer) | F1 answerable | F1 long | MC acc | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 50 | 20.0 (10.0–30.0) | 44.8 (34.9–55.1) | 28.0 (16.0–40.0) | 44.6 (33.9–55.8) | 34.4 (26.0–43.3) | — | 0 |
| quality | 50 | 50.0 (36.0–64.0) | 54.3 (41.1–67.8) | 64.0 (50.0–78.0) | 54.3 (41.1–67.8) | 48.0 (36.6–59.7) | 66.0 (52.0–78.0) | 0 |

## Retrieval

Recall/MRR/nDCG: the top 20 from the run's retriever, scored against gold evidence passages. *Answer in context*: a short gold answer occurs in the evidence actually packed into the prompt (deterministic context recall).

| Dataset | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Answer in context (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 46 | 80.3 (69.0–89.7) | 95.7 (90.2–100.0) | 98.9 (96.7–100.0) | 53.8 (43.4–63.2) | 60.6 (53.1–67.9) | 41.2 (17.6–64.7) (17) |

## Evidence and citations (M5, NLI)

*Context precision*: share of the passages given to the generator that cover a gold evidence passage. NLI columns (answered questions only, local DeBERTa-v3 NLI): *faithfulness* = share of answer sentences entailed by some evidence passage; *citation precision* = share of cited sentences entailed by their cited passages; *citation recall* = share of sentences with a valid citation. *Gen. input tokens*: the answer call's prompt.

| Dataset | Context precision | NLI n | Faithfulness | Citation precision | Citation recall | Gen. input tokens/q |
| --- | --- | --- | --- | --- | --- | --- |
| qasper | 22.5 (17.8–27.2) | 46 | 93.5 (84.8–100.0) | 89.1 (80.4–97.8) | 100.0 (100.0–100.0) | 1524 |
| quality | — | 48 | 77.5 (64.6–87.9) | 72.3 (59.6–85.1) | 94.6 (88.3–100.0) | 2058 |

## Evidence filter and verifier (M5)

| Dataset | Tokens in → out | Passages out | Insufficient (1st check) | Rewritten | Abstained by sufficiency | Verifier: supported sentences 1st → final | Regenerated | Removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 1298 → 999 | 3.8 | 6% | 6% | 6% | 48% → 85% | 43% | 7% |
| quality | 1926 → 1551 | 4.0 | 4% | 4% | 4% | 33% → 49% | 62% | 15% |

## Abstention and cost

| Dataset | Unanswerable | Abstain precision | Abstain recall | False-abstain rate | LLM calls/q | Tokens/q | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | 2 | 25% | 50% | 6% | 1.40 | 2357 | 17.7 s | 29.2 s |
| quality | 0 | 0% | — | 4% | 1.60 | 3456 | 20.4 s | 30.8 s |
