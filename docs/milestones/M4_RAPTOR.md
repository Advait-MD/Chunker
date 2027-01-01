# M4: RAPTOR summary trees

| | |
| --- | --- |
| **Worked on** | 13 to 18 November 2026 |
| **Status** | Done, merged ([PR 7](https://github.com/Advait-MD/Chunker/pull/7)). **Switched off by default** since 17 November |
| **Ablation rows** | Row 3 (row 2 + tree) and row 4R (row 3 + reranker) |
| **Working notes** | [M4_NOTES.md](../M4_NOTES.md) and the full [RAPTOR report](../M4_RAPTOR_REPORT.md) |

> **These results are from the old index.** RAPTOR has not been tested again since the index bug was found, so "it doesn't help" is unproven either way. Whether to re-test it (about 20 hours) will be decided when M8 starts.

## Goal

Answer questions about a whole document or theme, which no single chunk covers. RAPTOR groups related chunks, summarises each group, then groups and summarises the summaries, which builds a tree.

## What was built

| Part | Where |
| --- | --- |
| Tree builder: UMAP, Gaussian mixture clustering, summaries | `apex/index/raptor.py` |
| Summary prompt | `apex/generate/prompts/raptor_summary.txt` |
| Two ways to search the tree: all levels together, or top down | `apex/retrieve/` |

| | |
| --- | --- |
| Chunks covered | 18,830 |
| Summaries written | 3,668, up to 4 levels |
| Summary model | `qwen2.5:3b` |
| Build time | About 14.2 hours |

## Results (old index, 532 test questions)

| | Without tree | With tree |
| --- | --- | --- |
| Change in F1 without the reranker, by dataset | | −5.4 to +2.4, none significant |
| Change in F1 with the reranker, by dataset | | −3.3 to +2.1, none significant |
| QuALITY accuracy with the reranker | **67** | 57 |
| Needed passages in the top 5, 270 multi-step questions | **63.9%** | 58.6% |

- Searching all levels together beat searching top down on all four datasets with evidence labels.
- Three random seeds were tried on practice questions. None beat the version without a tree. QuALITY moved by up to 10 points between seeds, so the size of its test drop is uncertain.

## Why it didn't help

1. **Summaries crowd out detail.** They took 27% to 61% of the five passages the model reads, depending on the dataset, while most questions need one specific fact.
2. **The small model made mistakes**, such as mixing up family relations. Summaries from the 7B model fixed those errors and won back the QASPER loss, but only tied with having no tree.
3. **Summaries have no page number**, so their citations are less precise.

Points 1 and 3 come from the design rather than the index, so they would still apply in a re-test.

## Limits

- Retrieval scores count every summary as a miss, because only original passages are labelled. Answer scores are the fairer comparison.
- The seed check covered practice documents only.

## Turn it on

```powershell
python -m apex.eval.suite tree qasper
python -m apex.eval.suite run --config configs/ablations/row3_raptor.yaml --datasets qasper --split dev
```
