# `m5_dev_row5d` vs baseline `m5_dev_row4`

Paired over shared questions: mean difference (A − B, in points for scores) with a 95% bootstrap CI, a two-sided paired-bootstrap p and a Wilcoxon signed-rank p.

| Dataset | Metric | n | A | B | Δ (95% CI) | p (bootstrap) | p (Wilcoxon) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qasper | f1 | 50 | 44.8 | 51.6 | -6.8 (-14.5, -0.2) | 0.041 | 0.196 |
| qasper | answer_in_context | 17 | 41.2 | 58.8 | -17.6 (-35.3, +0.0) | 0.071 | 0.083 |
| qasper | em | 50 | 20.0 | 24.0 | -4.0 (-12.0, +4.0) | 0.451 | 0.317 |
| qasper | acc | 50 | 28.0 | 36.0 | -8.0 (-18.0, +0.0) | 0.123 | 0.102 |
| qasper | recall@10 | 46 | 95.7 | 95.7 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | ndcg@10 | 46 | 60.6 | 60.6 | +0.0 (+0.0, +0.0) | 1.000 | 1.000 |
| qasper | prompt_tokens | 50 | 2233.9 | 1963.1 | +270.8 (-52.6, +607.8) | 0.109 | 0.226 |
| qasper | context_precision | 46 | 22.5 | 22.2 | +0.3 (-2.7, +3.1) | 0.808 | 0.584 |
| qasper | nli_faithfulness | 46 | 93.5 | 91.3 | +2.2 (-4.3, +8.7) | 0.643 | 0.577 |
| qasper | nli_citation_precision | 33 | 90.9 | 90.9 | +0.0 (-9.1, +9.1) | 1.000 | 1.000 |
| qasper | nli_citation_recall | 46 | 100.0 | 60.9 | +39.1 (+26.8, +52.2) | 0.000 | 0.000 |
| qasper | generator_prompt_tokens | 50 | 1524.0 | 1963.1 | -439.1 (-608.9, -291.9) | 0.000 | 0.000 |
| quality | f1 | 50 | 54.3 | 56.4 | -2.1 (-12.1, +8.3) | 0.676 | 0.754 |
| quality | em | 50 | 50.0 | 52.0 | -2.0 (-12.0, +8.0) | 0.852 | 0.705 |
| quality | acc | 50 | 64.0 | 70.0 | -6.0 (-16.0, +4.0) | 0.330 | 0.257 |
| quality | mc_acc | 50 | 66.0 | 72.0 | -6.0 (-18.0, +6.0) | 0.446 | 0.366 |
| quality | prompt_tokens | 50 | 3338.3 | 2514.4 | +823.9 (+426.1, +1210.4) | 0.000 | 0.000 |
| quality | nli_faithfulness | 48 | 77.5 | 75.0 | +2.5 (-4.2, +9.4) | 0.479 | 0.414 |
| quality | nli_citation_precision | 33 | 69.7 | 63.6 | +6.1 (-6.1, +18.2) | 0.427 | 0.317 |
| quality | nli_citation_recall | 48 | 94.6 | 61.3 | +33.3 (+20.0, +47.0) | 0.000 | 0.000 |
| quality | generator_prompt_tokens | 50 | 2057.9 | 2514.4 | -456.5 (-653.3, -279.9) | 0.000 | 0.000 |
