# `m5_dev_row5d` vs baseline `m5_dev_row5c`

Paired over shared questions: mean difference (A − B, in points for scores) with a 95% bootstrap CI, a two-sided paired-bootstrap p and a Wilcoxon signed-rank p.

| Dataset | Metric | n | A | B | Δ (95% CI) | p (bootstrap) | p (Wilcoxon) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | f1 | 50 | 44.8 | 43.3 | +1.6 (-2.2, +6.0) | 0.460 | 0.433 |
| qasper | answer_in_context | 17 | 41.2 | 41.2 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | em | 50 | 20.0 | 18.0 | +2.0 (+0.0, +6.0) | 0.728 | 0.317 |
| qasper | acc | 50 | 28.0 | 28.0 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | recall@10 | 46 | 95.7 | 95.7 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | ndcg@10 | 46 | 60.6 | 60.6 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | prompt_tokens | 50 | 2233.9 | 1729.7 | +504.2 (+258.6, +748.5) | 0.000 | 0.000 |
| qasper | context_precision | 46 | 22.5 | 19.7 | +2.8 (+0.4, +5.9) | 0.012 | 0.034 |
| qasper | nli_faithfulness | 45 | 95.6 | 93.3 | +2.2 (-4.4, +11.1) | 0.777 | 0.564 |
| qasper | nli_citation_precision | 43 | 90.7 | 93.0 | -2.3 (-11.6, +7.0) | 0.839 | 0.655 |
| qasper | nli_citation_recall | 45 | 100.0 | 95.6 | +4.4 (+0.0, +11.1) | 0.256 | 0.157 |
| qasper | generator_prompt_tokens | 50 | 1524.0 | 1192.3 | +331.8 (+267.3, +397.7) | 0.000 | 0.000 |
| quality | f1 | 50 | 54.3 | 55.2 | -0.9 (-9.5, +7.5) | 0.849 | 0.887 |
| quality | em | 50 | 50.0 | 52.0 | -2.0 (-12.0, +6.0) | 0.823 | 0.655 |
| quality | acc | 50 | 64.0 | 64.0 | +0.0 (-8.0, +8.0) | 1.000 | 1.000 |
| quality | mc_acc | 50 | 66.0 | 66.0 | +0.0 (-10.0, +10.0) | 1.000 | 1.000 |
| quality | prompt_tokens | 50 | 3338.3 | 2874.5 | +463.8 (+220.2, +714.8) | 0.000 | 0.000 |
| quality | nli_faithfulness | 48 | 77.5 | 84.4 | -6.9 (-18.0, +4.2) | 0.225 | 0.236 |
| quality | nli_citation_precision | 45 | 73.3 | 80.0 | -6.7 (-20.0, +6.7) | 0.394 | 0.317 |
| quality | nli_citation_recall | 48 | 94.6 | 91.7 | +3.0 (-3.1, +9.4) | 0.333 | 0.343 |
| quality | generator_prompt_tokens | 50 | 2057.9 | 1826.9 | +231.0 (+148.8, +323.4) | 0.000 | 0.000 |
