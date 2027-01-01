# Retrieval-only comparison (test split)

Answerable questions with gold evidence. % with 95% bootstrap CIs; latency is the retriever alone (query embedding cached), including the reranker when enabled.

| Dataset | Variant | Retriever | n | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| custom | naive | `dense_hnsw` | 27 | 32.7 (18.5–48.8) | 45.7 (30.2–63.0) | 47.5 (32.7–65.4) | 23.7 (12.7–35.9) | 27.0 (16.2–38.6) | 36.2 | 37.9 |
| custom | bm25 | `bm25` | 27 | 31.5 (16.7–48.1) | 40.1 (24.1–56.8) | 58.6 (42.0–73.5) | 22.4 (12.2–34.7) | 24.8 (13.2–37.7) | 4.0 | 6.6 |
| custom | dense_ivf | `dense_ivf` | 27 | 32.7 (18.5–48.8) | 45.7 (30.2–63.0) | 47.5 (32.7–65.4) | 23.7 (12.7–35.9) | 27.0 (16.2–38.6) | 1.0 | 2.1 |
| custom | rrf | `bm25+dense_ivf|rrf` | 27 | 37.0 (22.2–51.9) | 47.5 (30.9–64.8) | 67.9 (52.5–82.7) | 26.9 (16.0–39.0) | 29.4 (18.1–41.1) | 5.6 | 9.1 |
| custom | row2 | `bm25+dense_ivf|weighted` | 27 | 35.2 (20.4–51.9) | 53.7 (37.0–70.4) | 69.1 (54.3–84.0) | 25.5 (15.5–37.8) | 30.5 (19.7–43.1) | 6.4 | 9.0 |
