# APEX documents

**Start here: [Overall results, M0 to M6](APEX_OVERALL_RESULTS.md).** It has the final scores and explains how the milestones work together.

| Milestone | Summary | Detailed working notes |
| --- | --- | --- |
| M0: audit of the prototype | | [M0_AUDIT.md](M0_AUDIT.md) |
| M1: naive baseline | [Summary](milestones/M1_NAIVE_BASELINE.md) | [M1_NOTES.md](M1_NOTES.md) |
| M2: evaluation harness | [Summary](milestones/M2_EVALUATION.md) | [M2_NOTES.md](M2_NOTES.md) |
| M3: hybrid search and reranking | [Summary](milestones/M3_HYBRID_RERANK.md) | [M3_NOTES.md](M3_NOTES.md) |
| M4: RAPTOR summary trees | [Summary](milestones/M4_RAPTOR.md) | [M4_NOTES.md](M4_NOTES.md), [RAPTOR report](M4_RAPTOR_REPORT.md) |
| M5: evidence filter and citation check | [Summary](milestones/M5_FILTER_AND_CITATION_CHECK.md) | [M5_NOTES.md](M5_NOTES.md) |
| M6: question router | [Summary](milestones/M6_ROUTER.md) | [M6_NOTES.md](M6_NOTES.md) |
| M7 to M9 | Not built yet | |

The summaries use the corrected results. The working notes for M2 to M5 keep the numbers seen at the time, which came from a faulty index.

| Tables | |
| --- | --- |
| [ROWS_AFTER_M6.md](ROWS_AFTER_M6.md) | Every metric by dataset, corrected index. **Current** |
| [ROWS_AFTER_M5.md](ROWS_AFTER_M5.md), [RESULTS_UPTO_M5.md](RESULTS_UPTO_M5.md) | Old index, kept for the record |
| [HANDCHECK_M5_60.csv](HANDCHECK_M5_60.csv) | 60 answers from the old M5 run, read by an AI and awaiting a human check |

**About the custom set:** its questions are about four copyrighted books, so the saved results leave out the retrieved passages. Scores, answers and passage ids are still there. Rows without passages are marked `evidence_text_omitted`.
