# M5 — Evidence filter and citation verifier

Spec §2.6 (evidence filtering before generation) and the citation verifier of §2.7; ablation row 5 = row 4 (M3: hybrid weighted fusion 0.3/0.7 + cross-encoder rerank, no tree) + filter + verifier. Built 22 Nov and 9 Dec 2026 on the laptop (Intel Arc iGPU, Ollama 0.40.16 on Vulkan), branched from `m4-raptor` (RAPTOR stays off, owner 17 Nov).

**Headline: (test results pending, see the end).** On dev the filter cuts the tokens sent to the generator by 18–46% and lifts context precision 10–23 points on the multi-hop sets; the verifier in regenerate mode lifts NLI citation recall 13–28 points on every dataset; F1 does not move significantly except on QASPER, where a fixed relevance threshold cost 7–10 points until it was given a relative margin (row 5e).

## What was built

- `apex/filter/evidence.py`: `EvidenceFilter`, the stages in spec order, each switchable in `filter:`:
  1. relevance threshold on the reranker logit (`rel_threshold`), with an optional margin under the query's best hit (`rel_margin`), always keeping `min_keep` = 2;
  2. dedup by exact 5-word-shingle Jaccard > 0.8, a leaf beating a summary;
  3. sentence pruning on nomic-embed-text query–sentence cosine (`prune.threshold`, `prune.neighbors`, `prune.keep_lead`); a passage with no passing sentence keeps its best one; one-sentence passages are untouched;
  4. optional NLI contradiction flag over passage pairs (`conflicts`, off by default);
  5. pack to the generator budget and number the citations.
- `apex/filter/sufficiency.py`: the sufficiency check and the one-shot query rewrite. Bands on the best reranker logit decide `sufficient` / `insufficient`; between them `ambiguous` is either `sufficient` or an LLM check. On insufficient: rewrite once, retrieve again, score the new hits against the original question, merge, re-filter, re-check; still insufficient → ABSTAIN.
- `apex/filter/nli.py`: the NLI scorer (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli at a pinned revision, MIT, fp32 on CPU, SQLite cache). `scripts/fetch_nli.py` downloads it.
- `apex/generate/verifier.py`: per-sentence citation check. Each answer sentence must be entailed (p ≥ 0.5) by one of its cited passages or by the cited passages joined. Actions: `flag`, `remove` (drop unsupported sentences, never all of them), `regenerate` (one regeneration with the unsupported sentences named, kept only if its supported share is at least as high; then removal).
- Pipeline states FILTERING and VERIFYING; traces carry the filter stats, sufficiency verdicts, rewritten query, conflicts and the verification report.
- Eval: context precision (share of passages given to the generator that contain gold evidence); `suite nli <run>` post-pass for NLI faithfulness, citation precision and citation recall; generator input tokens (`generator_prompt_tokens`, the first answer call only); filter and verifier tables in `table.md`.
- `build_reranker` now shares one reranker per process (an eval run had loaded one per dataset; the process reached 7.7 GB).
- Configs: `configs/ablations/row5_filter.yaml` (5a), `row5b_filter.yaml`, `row5c_regenerate.yaml`, `row5d_noprune.yaml`, `row5e_margin.yaml`.
- Scripts: `scripts/m5_dev_scores.py`, `m5_threshold_probe.py`, `m5_prune_probe.py`.
- Tests: `tests/unit/test_filter.py`, `tests/integration/test_filter_pipeline.py`.

## Deviations and [PROPOSED] choices to flag

- **[PROPOSED] NLI model:** DeBERTa-v3-base-mnli-fever-anli (369 MB). int8 dynamic quantization broke it (≈80% "neutral"), so it runs fp32, ≈0.4 s per pair.
- **[PROPOSED] Sufficiency from reranker scores, not an NLI or trained classifier.** The spec asks for "NLI or cheap classifier first". The best cross-encoder logit is free (already computed) and separated the groups on dev better than a single NLI premise could hold five passages. The LLM check for the ambiguous band is implemented but the dev-tuned setting does not use it.
- **Exact shingle Jaccard instead of MinHash.** The pool is 5 passages, so exact Jaccard is cheap; no cosine dedup.
- **No LLM-judge fallback in the verifier.** The spec says "NLI first and an LLM judge as fallback"; only NLI is implemented.
- **Contradiction flag built and unit-tested but not evaluated** (off in every row).
- **Circularity:** the verifier and the NLI faithfulness / citation metrics use the same NLI model. Gains in those metrics from regeneration partly measure the system learning to satisfy its own checker. A different judge (the M2 LLM judge, or a second NLI model) should confirm them.
- **Per-dataset score scales:** reranker logits run much lower on QASPER (median best logit for answerable questions with gold in the pool 0.19) than on 2Wiki (7.1), HotpotQA (6.6) or MuSiQue (3.5). One absolute threshold cannot fit all; hence `rel_margin`.

## Dev tuning (50 questions per dataset, 17 unanswerable)

### Probes on row 4's reranked dev pools (`results/m5_threshold_probe`, `results/m5_prune_probe_v2`)

- Relevance threshold, top 5: θ_rel −6 keeps 93% of tokens and 99% of gold passages; −4 keeps 77% and 96% (QASPER only 82%); −3 keeps 67% and 93%.
- Sufficiency: a band at −2 flags 47% of unanswerable but also 5% of answerable questions (QASPER 20%); at −5, 12% and 0%. The dev setting uses −5 (conservative).
- Sentence pruning: the first probe scored only whether the short answer string survived, which overstated retention (a comparison question's answer is an entity name that survives while the compared fact is cut). The v2 probe also scores HotpotQA and 2Wiki gold supporting sentences: θ 0.55 with no neighbours keeps 91% / 84% of them; θ 0.60 with one neighbour and the lead sentence keeps 95% / 94%.
- Relative margin (on row 4 pools): "≥ −4 or within 5 of the best" keeps 96% of QASPER gold passages (82% before) and on the multi-hop sets keeps 98–100% of gold while still dropping 16–41% of non-gold passages.

### Rows on dev

| Row | Setting |
| --- | --- |
| 5a | θ_rel −4, prune 0.55 / 0 neighbours, verifier flag |
| 5b | 5a with prune 0.60 / 1 neighbour / lead sentence |
| 5c | 5b with verifier regenerate |
| 5d | 5c with pruning off (QASPER, QuALITY only) |
| 5e | 5c with `rel_margin` 5 |

F1 (QuALITY: multiple-choice accuracy):

| Dataset | Row 4 | 5a | 5b | 5c | 5d | 5e |
| --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 67.1 | 67.4 | 62.8 | 61.7 | — | 63.7 |
| 2Wiki | 39.5 | 43.5 | 40.9 | 44.6 | — | 44.6 |
| MuSiQue | 28.1 | 34.8 | 30.5 | 31.7 | — | 29.7 |
| QASPER | 51.6 | 47.7 | 41.8 (p = 0.005) | 43.3 | 44.8 (p = 0.04) | 46.4 (p = 0.13) |
| QuALITY (MC) | 72 | 66 | 72 | 66 | 66 | 66 |

Findings:

- **Cost.** Generator input falls 23–46% under 5a and 18–43% under the gentler 5b/5c (HotpotQA is the one set under the spec's 30%).
- **Context precision** rises 10.7 (HotpotQA), 22.9 (2Wiki) and 14.0 (MuSiQue) points, all p < 0.001; QASPER −2 to −3 (n.s.).
- **Verifier, regenerate vs flag (5c vs 5b).** NLI citation recall +13.0 (HotpotQA), +27.8 (2Wiki), +27.0 (MuSiQue), +27.2 (QASPER), +24.8 (QuALITY), all p ≤ 0.001; faithfulness +2 to +11 (significant on HotpotQA and MuSiQue). F1 unchanged. 40–54% of answers are regenerated and most regenerations are kept; 1.4–1.5 LLM calls per question. 5–14 answers per dataset remain wholly unsupported and are kept flagged (the verifier never deletes the whole answer). Read with the circularity caveat above.
- **QASPER.** Pruning is not the cause of its F1 loss: with pruning off (5d) F1 is still −6.8 vs row 4. In 6 of the 8 QASPER questions that lose F1 under 5d, the absolute −4 threshold dropped 2–3 of the 5 passages, including the ones row 4 answered from. Hence 5e.
- **Row 5e (chosen for test).** The margin moves QASPER from −9.8 (5b) / −6.8 (5d) to −5.2 vs row 4 (p = 0.13); the multi-hop sets are as in 5c. Against row 4: context precision +10 to +23 on the multi-hop sets (p < 0.001), QASPER −3.6 (p = 0.001); NLI citation recall +12 to +36 on every set (p ≤ 0.003); faithfulness +15.6 on HotpotQA (p < 0.001), +2 to +10 elsewhere (n.s.); generator input −16% (HotpotQA), −41% (2Wiki), −24% (MuSiQue), −32% (QASPER), −20% (QuALITY); 1.4–1.6 LLM calls per question. QuALITY multiple-choice accuracy stays at 66 vs 72 (p = 0.45) in every setting except 5b.
- **Abstention.** Recall on unanswerable questions rises (HotpotQA and MuSiQue 40% → 100% under 5a) but so do false abstentions (MuSiQue 27% → 33%, HotpotQA 2% → 7%); most come from the generator refusing on thinner evidence, not from the sufficiency check (which abstains on 0–6%). n = 17 unanswerable on dev: these numbers are noisy.

## Results: test (first 100 questions per dataset plus custom 32)

TBD.

## Engineering notes

- int8 NLI is unusable (above); fp32 NLI plus the reranker plus the eval peak at ≈5.6 GB in the eval process after the shared-reranker fix.
- At 09:52 on 9 Dec the Ollama llama-server process held 13.7 GB private while only qwen2.5:7b (5.1 GB) was loaded; unloading and reloading brought it back to 5.6 GB. Not yet explained.
