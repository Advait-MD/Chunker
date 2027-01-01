# M5 — Evidence filter and citation verifier

> **Old numbers.** The results below were measured before the [index bug](milestones/M6_ROUTER.md#the-index-bug) was found, so anything that uses vector or hybrid search is out of date. Current results: [APEX_OVERALL_RESULTS.md](APEX_OVERALL_RESULTS.md). This page is kept as the record of what was done and seen at the time.

Spec §2.6 (evidence filtering before generation) and the citation verifier of §2.7; ablation row 5 = row 4 (M3: hybrid weighted fusion 0.3/0.7 + cross-encoder rerank, no tree) + filter + verifier. Built 22 Nov and 9 Dec 2026 on the laptop (Intel Arc iGPU, Ollama 0.40.16 on Vulkan), branched from `m4-raptor` (RAPTOR stays off, owner 17 Nov).

**Headline.** On test (100 questions per dataset, custom 32) the filter + verifier (row 5e) leaves answer quality statistically unchanged against M3 row 4 (F1 −3.5 to +2.1, no p < 0.05; QuALITY multiple-choice 60 vs 67, p = 0.16), cuts the generator's input by 20–42%, raises context precision by 8–19 points on the multi-hop sets (p < 0.001) and NLI citation recall by 8–23 points on every dataset (p ≤ 0.003). The spec's ≥ 30% token cut is met on 2Wiki and custom only, total LLM input per question goes *up* on HotpotQA, QASPER and QuALITY because of the regeneration calls, and the citation gains are measured with the same NLI model the verifier uses (circular, see deviations). The sufficiency check adds false abstentions on QASPER (+6) and QuALITY (+3) and catches no extra unanswerable question.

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

Row 5 = row 5e (`configs/ablations/row5e_margin.yaml`), run `results/m5_row5_test100`, against M3 row 4 (`results/m3_row4_rerank_test100`); paired deltas in `results/m5_row5_test100/compare_vs_row4.md`. Context precision for both runs was computed afterwards from the saved evidence with the eval's own `context_precision` (row 4 predates it). QuALITY was finished on 9 Dec in fresh processes of ≈30 questions (engineering notes).

| Dataset | n | F1 row 5 / row 4 | Δ (95% CI), p | Generator input tokens | All LLM input tokens | LLM calls/q | Abstained (unanswerable caught) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2Wiki | 100 | 34.4 / 32.2 | +2.1 (−2.8, +7.4), 0.41 | 1,421 → 867 (−39%) | 1,421 → 1,242 (−13%) | 1.38 | 41 → 39 (8 → 8 of 11) |
| custom | 32 | 38.0 / 39.4 | −1.5 (−6.7, +2.2), 0.60 | 2,195 → 1,274 (−42%) | 2,195 → 1,873 (−15%) | 1.41 | 5 → 6 (5 → 5 of 5) |
| HotpotQA | 100 | 62.5 / 65.9 | −3.5 (−8.6, +1.4), 0.17 | 1,173 → 935 (−20%) | 1,173 → 1,511 (+29%) | 1.56 | 9 → 9 (5 → 5 of 9) |
| MuSiQue | 100 | 27.6 / 27.4 | +0.2 (−5.3, +5.7), 0.94 | 1,207 → 937 (−22%) | 1,207 → 1,280 (+6%) | 1.33 | 43 → 37 (5 → 7 of 10) |
| QASPER | 100 | 48.7 / 50.0 | −1.3 (−5.6, +2.9), 0.58 | 1,894 → 1,383 (−27%) | 1,894 → 2,070 (+9%) | 1.43 | 4 → 10 (0 → 0 of 4) |
| QuALITY | 100 | MC 60 / 67 | −7.0 (−16, +2), 0.16 | 2,507 → 1,952 (−22%) | 2,507 → 3,480 (+39%) | 1.72 | 0 → 3 (all answerable) |

Evidence and citation metrics (row 5 / row 4, Δ with 95% CI and paired-bootstrap p; NLI metrics over answered questions):

| Dataset | Context precision | NLI faithfulness | NLI citation precision | NLI citation recall |
| --- | --- | --- | --- | --- |
| 2Wiki | 54.5 / 35.7, +18.7 (+14.0, +23.7), < 0.001 | 69.6 / 62.8, +6.8, 0.23 | 70.0 / 63.0, +7.0, 0.30 | 92.6 / 76.5, +16.1 (+6.3, +25.9), 0.002 |
| custom | 8.9 / 11.1, −2.2, 0.18 | 85.9 / 80.5, +5.4, 0.47 | 76.0 / 77.7, −1.7, 0.93 | 98.1 / 74.9, +23.2 (+10.9, +36.5), < 0.001 |
| HotpotQA | 46.5 / 38.0, +8.4 (+5.1, +12.1), < 0.001 | 72.2 / 66.7, +5.6, 0.26 | 70.6 / 65.9, +4.7, 0.40 | 99.4 / 84.6, +14.8 (+9.3, +20.9), < 0.001 |
| MuSiQue | 40.4 / 29.8, +10.6 (+7.4, +13.8), < 0.001 | 73.1 / 64.7, +8.3, 0.25 | 70.8 / 62.5, +8.3, 0.21 | 98.1 / 89.9, +8.1 (+2.2, +15.6), 0.003 |
| QASPER | 19.2 / 18.1, +1.1, 0.24 | 82.8 / 83.5, −0.7, 0.86 | 82.3 / 79.6, +2.6, 0.56 | 98.3 / 76.9, +21.4 (+14.6, +28.8), < 0.001 |
| QuALITY | — (no gold passages) | 60.8 / 53.1, +7.6 (−0.9, +16.2), 0.08 | 53.6 / 58.0, −4.3, 0.56 | 91.0 / 69.8, +21.2 (+11.2, +31.4), < 0.001 |

- **Answer quality:** no significant F1 change on any dataset. The QASPER loss seen on dev before the margin (−9.8) shrinks to −1.3 on test. QuALITY multiple-choice is 7 points lower (60 vs 67, p = 0.16), the same direction as on dev (66 vs 72): a consistent but not significant loss on long narrative documents, where pruning removes context the question needs indirectly. QASPER "acc" (gold alias in the answer) is −7 (p = 0.002), driven by the extra abstentions below.
- **Cost:** the generator's own input falls 20–42%, so the spec's ≥ 30% cut is met on 2Wiki and custom only (HotpotQA, MuSiQue, QASPER and QuALITY are at 20–27%). Counting every LLM call (regeneration and query rewrite), input per question is lower only on 2Wiki (−13%) and custom (−15%) and higher elsewhere (+6% to +39%): the verifier's regenerate action costs more tokens than the filter saves. In flag mode (row 5b, one call per question) the full saving would stand, but citation recall would lose the 13–28 points regeneration adds (dev, 5c vs 5b).
- **Evidence:** context precision rises 8–19 points on the three multi-hop sets (p < 0.001) and is flat on QASPER and custom. Answer-in-context (a short gold answer appears in the evidence) falls 2–5 points on the four sets where it is defined for more than 2 questions (significant on MuSiQue only, −4.5, p = 0.04), most likely because pruning or the threshold occasionally drops the sentence holding the answer.
- **Citations:** NLI citation recall rises 8–23 points on every dataset (p ≤ 0.003); faithfulness rises 5–8 points on five datasets (not significant on test, unlike HotpotQA on dev) and citation precision moves −4 to +8 (n.s.). The verifier and the metric use the same NLI model, so these gains overstate what an independent judge would see.
- **Abstention:** QASPER abstains on 6 more answerable questions than row 4 (10 vs 4) and catches none of its 4 unanswerable ones; QuALITY abstains on 3 answerable questions (row 4: 0). All 9 are sufficiency-check abstentions: the best reranker logit was −5.0 to −7.3, just under the −5 band tuned on dev (where it flagged 0% of answerable questions). Row 4 scored F1 > 0 on 4 of the 6 QASPER ones (≈2 F1 points). The rewrite-and-retry rarely helps: across 15 test retries the rewrite brought in 1–5 new passages, but in 13 none outscored the original best against the question. QASPER and QuALITY logits sit low, and yes/no or inference questions about a long document score low against any single passage. The band was not retuned on test. Per-corpus calibration of the band (or a relative test against the corpus's own score distribution) is the fix to try later.
- MuSiQue catches 2 more unanswerable questions (7 vs 5 of 10) and abstains less overall (37 vs 43): the thinner, cleaner evidence makes the generator refuse less often on answerable questions.

## Engineering notes

- int8 NLI is unusable (above); fp32 NLI plus the reranker plus the eval peak at ≈5.6 GB in the eval process after the shared-reranker fix.
- At 09:52 on 9 Dec the Ollama llama-server process held 13.7 GB private while only qwen2.5:7b (5.1 GB) was loaded; unloading and reloading brought it back to 5.6 GB. Not yet explained.
- Eval process memory (probe `scripts/m5_mem_probe.py`, `results/m5_memprobe`): the "private bytes" figure overstates RAM use. Importing faiss-cpu 1.13.2 alone commits 2.7 GB of which ≈24 MB is resident; the process reaches ≈3.6 GB private before any model is loaded. The reranker's first call adds ≈2.6 GB, the NLI model ≈0.9 GB; after that private bytes grow ≈10–40 MB per question, slowing over time (allocator growth from variable-length CPU batches, not a Python-level leak). The low-RAM episodes on 9 Dec (469 MB and 779 MB free) were the reranker, NLI and Ollama together (llama-server 5.3–7.3 GB). Workaround used: QuALITY finished in fresh processes of ≈30 questions.
