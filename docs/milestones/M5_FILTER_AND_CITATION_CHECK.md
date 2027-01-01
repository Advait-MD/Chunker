# M5: Evidence filter and citation check

| | |
| --- | --- |
| **Worked on** | 22 November and 9 December 2026; measured again on 1 January 2027 |
| **Status** | Done, merged ([PR 8](https://github.com/Advait-MD/Chunker/pull/8)). **The filter will be tuned again before M7** |
| **Ablation row** | Row 5 (row 4 + filter + citation check) |
| **Working notes** | [M5_NOTES.md](../M5_NOTES.md). Its numbers are from the old index |

## Goal

Give the model less irrelevant text, refuse when the evidence is too weak, and check that every sentence of the answer is backed by what it cites.

## What was built

| Part | Where | What it does |
| --- | --- | --- |
| Evidence filter | `apex/filter/evidence.py` | Drops weak and duplicate passages, and trims sentences unrelated to the question |
| Sufficiency check | `apex/filter/sufficiency.py` | If the best passage scores too low, rewrites the question once and searches again, then refuses |
| Support model | `apex/filter/nli.py` | DeBERTa model that judges whether a passage supports a sentence |
| Citation check | `apex/generate/verifier.py` | Checks each sentence against its citations. If one fails, asks for a better answer once, then removes what is still unsupported |

```mermaid
flowchart LR
    R[Reranked top 5] --> F[Filter] --> S{Enough<br/>evidence?}
    S -- no --> W[Rewrite once] --> R
    S -- still no --> X[Refuse]
    S -- yes --> G[Answer] --> C{Every sentence<br/>supported?}
    C -- no --> G2[Answer again,<br/>once] --> C
    C -- yes --> A[Done]
```

## Results on the corrected index (532 test questions)

| | Row 4 (before M5) | Row 5 (with M5) | Real difference? |
| --- | --- | --- | --- |
| Average score | **48.2** | 45.5 | Not proven (p = 0.11) |
| Answer statements backed by citations | 78.1 | **97.0** | Yes (p < 0.001) |
| Answers faithful to the evidence | 69.8 | **74.6** | Yes (p = 0.01) |
| Passages sent to the model that hold real evidence | 27.6 | **35.5** | Yes on the three multi-step sets |
| Text in the main answer call, tokens | 1,653 | **1,244** | 25% less |
| Model calls per question | **1.00** | 1.49 | |
| Time for a new answer, median | **12.8 s** | 19.3 s | Row 4's reranker scores were mostly cached |

**The citation scores flatter M5**, because the same support model does both the checking and the scoring.

### Where the lost points come from

Row 5 was replayed without the citation check (`results/reidx_row5f_filteronly_test100`):

| Part | Change per question | 95% interval |
| --- | --- | --- |
| Evidence filter | **−2.1** | −4.4 to +0.4 |
| Citation check | −0.2 | −2.1 to +1.7 |

- The filter is the likely cause. It seems to help 2Wiki (+5.6) and hurt MuSiQue (−6.0) and QuALITY (−6.0).
- On 10 of 193 questions it removed a passage or sentence containing the correct short answer.

## Why the filter needs tuning again

Its thresholds were chosen using passages from the faulty index. The plan, agreed on 1 January 2027 as the first job of the next working day:

1. Score row 4 and three filter settings on the 250 practice questions.
2. Run the best one once on the test questions.
3. If none matches row 4, turn the filter off and build M7 on row 4.

## Limits

- The planned 30% cut in text is **not met** overall (23% less than the baseline, 25% less than row 4). Only 2Wiki reaches it, at 36%.
- Extra calls from the citation check mean row 5 reads more text in total than row 4.
- The check for passages that contradict each other is built but was never evaluated.
- An independent judge should confirm the citation gains.

## Run it

```powershell
python scripts/fetch_reranker.py
python scripts/fetch_nli.py
python -m apex.api.cli --config configs/ablations/row5e_margin.yaml query "Your question"
```
