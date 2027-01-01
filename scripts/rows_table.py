"""Cross-row comparison of the ablation rows on test (first 100 questions per dataset, custom 32).

Reads the saved per-query results only (no LLM, no retrieval); context precision is recomputed from the
saved evidence with the eval's own function, so every row gets it. Writes docs/ROWS_AFTER_M5.md.
Run: PYTHONPATH=. python scripts/rows_table.py          (rows 1-5)
     PYTHONPATH=. python scripts/rows_table.py --reindexed  (rows 1, 2, 4, 5, 6 on the corrected index apex_db_v2,
                                                             writes docs/ROWS_AFTER_M6.md)
The runs without --reindexed used the index with mixed embedding versions (docs/M6_NOTES.md section 1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from apex.config import load_config
from apex.eval import datasets as D
from apex.eval import metrics as M
from apex.eval.run import context_precision

ROWS = [  # (label, run dir, what it is)
    ("1", "m2_baseline_naive_test", "naive dense (M2)"),
    ("2", "m3_row2_hybrid_test100", "hybrid BM25 + FAISS, weighted fusion (M3)"),
    ("3", "m4_row3_raptor_test100", "row 2 + RAPTOR tree (M4, off by default)"),
    ("4R", "m4_row4_raptor_rerank_test100", "row 3 + rerank (M4, off by default)"),
    ("4", "m3_row4_rerank_test100", "row 2 + cross-encoder rerank (M3; base of row 5)"),
    ("5", "m5_row5_test100", "row 4 + evidence filter + NLI verifier (M5, config 5e)"),
]
V2 = "--reindexed" in sys.argv
if V2:
    ROWS = [
        ("1", "reidx_row1_test100", "naive dense"),
        ("2", "reidx_row2_test100", "hybrid BM25 + FAISS, weighted fusion"),
        ("4", "reidx_row4_test100", "row 2 + cross-encoder rerank (base of row 5)"),
        ("5", "reidx_row5_test100", "row 4 + evidence filter + NLI verifier (config 5e)"),
        ("6", "reidx_row6_test100", "row 5 + three-tier router"),
    ]
RUN1, RUN4 = (next(r for lab, r, _ in ROWS if lab == x) for x in ("1", "4"))
DATASETS = ["hotpotqa", "2wiki", "musique", "qasper", "quality", "custom"]
NAMES = {"hotpotqa": "HotpotQA", "2wiki": "2Wiki", "musique": "MuSiQue", "qasper": "QASPER",
         "quality": "QuALITY", "custom": "custom"}
RES = Path("results")
cfg = load_config("configs/ablations/row5e_margin.yaml")


def load(run, ds):
    p = RES / run / ds / "per_query.jsonl"
    if not p.exists():  # published copy of the custom set: same rows without the book passages
        p = p.with_name("per_query_no_text.jsonl")
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8")}


data = {r: {ds: load(r, ds) for ds in DATASETS} for _, r, _ in ROWS}
shared = {ds: sorted(set.intersection(*(set(data[r][ds]) for _, r, _ in ROWS))) for ds in DATASETS}
items = {ds: {it.qid: it for it in D.load_split(ds, "test", cfg)} for ds in DATASETS}
for _, r, _ in ROWS:  # context precision for every row from the saved evidence
    for ds in DATASETS:
        for q in shared[ds]:
            row, it = data[r][ds][q], items[ds].get(q)
            if row.get("evidence_text_omitted"):
                continue  # keep the saved context precision
            row["scores"]["context_precision"] = (context_precision([e["text"] for e in row["evidence"]],
                                                                    it.evidence_sets, cfg) if it else None)

GET = {
    "main": lambda r, ds: r["scores"].get("mc_acc") if ds == "quality" else r["scores"]["f1"],
    "recall@10": lambda r, ds: (r.get("retrieval") or {}).get("recall@10"),
    "ctxprec": lambda r, ds: r["scores"].get("context_precision"),
    "aic": lambda r, ds: r["scores"].get("answer_in_context"),
    "nli_faith": lambda r, ds: (r.get("nli") or {}).get("faithfulness"),
    "nli_crec": lambda r, ds: (r.get("nli") or {}).get("citation_recall"),
    "gen_tokens": lambda r, ds: r["cost"].get("generator_prompt_tokens", r["cost"]["prompt_tokens"]),
    "all_tokens": lambda r, ds: r["cost"]["prompt_tokens"],
    "calls": lambda r, ds: r["cost"]["llm_calls"],
}


def vals(run, ds, key):
    return {q: GET[key](data[run][ds][q], ds) for q in shared[ds]}


def mean(run, ds, key, scale=100.0):
    v = [x for x in vals(run, ds, key).values() if x is not None]
    return scale * sum(v) / len(v) if v else None


def sig(run_a, run_b, ds, key):
    a, b = vals(run_a, ds, key), vals(run_b, ds, key)
    pairs = [(a[q], b[q]) for q in shared[ds] if a[q] is not None and b[q] is not None]
    if len(pairs) < 2 or run_a == run_b:
        return None
    return M.paired_test([p[0] for p in pairs], [p[1] for p in pairs])


def cell(run, ds, key, scale=100.0, digits=1, marks=True):
    m = mean(run, ds, key, scale)
    if m is None:
        return "—"
    s = f"{m:,.{digits}f}"
    if marks:
        t1, t4 = sig(run, RUN1, ds, key), sig(run, RUN4, ds, key)
        if t1 and t1["p_bootstrap"] < 0.05:
            s += "↑" if t1["mean_diff"] > 0 else "↓"
        if t4 and t4["p_bootstrap"] < 0.05:
            s += "▲" if t4["mean_diff"] > 0 else "▼"
    return s


def table(title, key, scale=100.0, digits=1, marks=True, datasets=DATASETS, note=""):
    hdr = "| Dataset | n | " + " | ".join(f"Row {lab}" for lab, _, _ in ROWS) + " |"
    out = [f"### {title}", "", note, "", hdr, "|" + " --- |" * (len(ROWS) + 2)] if note else \
          [f"### {title}", "", hdr, "|" + " --- |" * (len(ROWS) + 2)]
    for ds in datasets:
        out.append(f"| {NAMES[ds]} | {len(shared[ds])} | "
                   + " | ".join(cell(r, ds, key, scale, digits, marks) for _, r, _ in ROWS) + " |")
    if scale == 100.0 and key in ("main", "recall@10", "ctxprec"):  # macro average over the datasets that have it
        avgs = []
        for _, r, _ in ROWS:
            ms = [mean(r, ds, key) for ds in datasets]
            ms = [m for m in ms if m is not None]
            avgs.append(f"**{sum(ms) / len(ms):.1f}**" if ms else "—")
        out.append(f"| **Macro avg** | | " + " | ".join(avgs) + " |")
    return "\n".join(out) + "\n"


def abst_table():
    out = ["### Abstentions", "",
           "Answerable questions abstained on (false abstentions) / unanswerable questions caught.", "",
           "| Dataset | Unanswerable | " + " | ".join(f"Row {lab}" for lab, _, _ in ROWS) + " |",
           "|" + " --- |" * (len(ROWS) + 2)]
    for ds in DATASETS:
        n_un = sum(not data[ROWS[0][1]][ds][q]["answerable"] for q in shared[ds])
        cells = []
        for _, r, _ in ROWS:
            rows = [data[r][ds][q] for q in shared[ds]]
            fa = sum(x["abstained"] and x["answerable"] for x in rows)
            ca = sum(x["abstained"] and not x["answerable"] for x in rows)
            cells.append(f"{fa} / {ca}")
        out.append(f"| {NAMES[ds]} | {n_un} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


SUMMARY_OLD = [
    "- **Best answer quality is still row 4** (hybrid + rerank, macro 47.0). Row 5 (45.2) is not significantly different "
    "from row 4 on any dataset; it is significantly above the naive row 1 on HotpotQA, 2Wiki and MuSiQue (row 4: HotpotQA and MuSiQue).",
    "- **The big quality jump is M3** (row 1 → row 2: macro 37.8 → 44.7; retrieval recall@10 42.5 → 68.0); the reranker "
    "adds +2.3 macro F1 and +5.2 recall@10. RAPTOR (rows 3, 4R) adds nothing and costs QuALITY 10 points with the reranker.",
    "- **What M5 adds is cleaner evidence and better-grounded citations, not better answers:** context precision 26.5 → "
    "33.9 macro (significant on the three multi-hop sets), generator input −20% to −42% on every dataset, NLI "
    "citation recall +8 to +25 (circular: same NLI model). The price is 1.3–1.7 LLM calls per question (total input "
    "up on 4 of 6 datasets), a 7-point (n.s.) QuALITY drop and more false abstentions on QASPER (4 → 10).",
    "- **Abstention behaviour improved most from row 1 to row 2:** the naive row refuses 36–57 answerable multi-hop "
    "questions per 100; rows 4 and 5 refuse 4 (HotpotQA) and 30–38 (2Wiki, MuSiQue).",
]
SUMMARY_V2 = [
    "- **No row answers significantly better than the naive baseline.** Averages: row 1 47.3, row 2 45.9, row 4 48.2, "
    "rows 5 and 6 45.5. The large gain reported up to M5 came from a baseline damaged by the index bug.",
    "- **Retrieval improves with the reranker:** recall@10 70.9 → 75.7 (row 1 → row 4), significant over all questions.",
    "- **Row 5 loses about 2 points to row 4, nearly all from the evidence filter** (`docs/M6_NOTES.md`); the filter was "
    "tuned on the broken index.",
    "- **Row 6 matches row 5** on 530 of 532 answers; the router changes cost, not answers, until M7.",
]
parts = [
    "# Ablation rows on test after " + ("M6, corrected index" if V2 else "M5"),
    "",
    "Generated by `scripts/rows_table.py` from the saved per-query results (no new runs). Test split, the first 100 "
    "questions per dataset (custom: all 32), the same questions in every row; generator qwen2.5:7b, top-5 packed "
    "passages, seed 42, in every row.",
    "",
    "| Row | Run | What it is |", "| --- | --- | --- |",
    *[f"| {lab} | `results/{r}` | {desc} |" for lab, r, desc in ROWS],
    "",
    ("Rows 3 and 4R (RAPTOR) have not been re-run on the corrected index; the chain is 1 → 2 → 4 → 5 → 6" if V2 else
     "Rows 3 and 4R carry the RAPTOR tree, which is off by default since 17 Nov (no gain); the cumulative chain the "
     "project builds on is 1 → 2 → 4 → 5") + ". Marks: ↑/↓ significantly above/below row 1 (naive), ▲/▼ significantly "
    "above/below row 4 (paired bootstrap, p < 0.05). Scores in points; on the token tables an up-arrow means *more* "
    "tokens. NLI metrics are over answered questions" + ("." if V2 else " and exist only for rows 4 and 5 (the NLI pass "
    "was added in M5)."),
    "",
    "## Summary",
    "",
    *(SUMMARY_V2 if V2 else SUMMARY_OLD),
    "",
    table("Answer quality: token F1 (QuALITY: multiple-choice accuracy)", "main"),
    table("Retrieval: evidence recall@10 (before packing)", "recall@10",
          datasets=[d for d in DATASETS if d != "quality"]),
    table("Context precision: share of packed passages that contain gold evidence", "ctxprec",
          datasets=[d for d in DATASETS if d != "quality"]),
    table("Answer in context: a short gold answer appears in the packed evidence", "aic",
          datasets=[d for d in DATASETS if d not in ("quality", "custom")]),  # custom: only 2 short golds
    table("Generator input tokens per question (the answer call only)", "gen_tokens", scale=1.0, digits=0),
    table("All LLM input tokens per question (every call: answer, regeneration, query rewrite)", "all_tokens",
          scale=1.0, digits=0),
    table("LLM calls per question", "calls", scale=1.0, digits=2, marks=False),
    table("NLI faithfulness (same NLI model as the row 5 verifier)", "nli_faith", marks=False),
    table("NLI citation recall (same NLI model as the row 5 verifier)", "nli_crec", marks=False),
    abst_table(),
]
Path("docs/ROWS_AFTER_M6.md" if V2 else "docs/ROWS_AFTER_M5.md").write_text("\n".join(parts), encoding="utf-8")
print("\n".join(parts))
