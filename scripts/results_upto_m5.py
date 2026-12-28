"""Recompute the figures in docs/RESULTS_UPTO_M5.md from the runs saved in results/.

    python scripts/results_upto_m5.py              # from saved files; no models needed
    python scripts/results_upto_m5.py --retrieve   # first re-run retrieval on the full test split
                                                   # (needs the benchmark indexes and Ollama for uncached embeddings)

Recall@5 here is the share of questions with at least one gold passage in the top 5. The `recall@5` field
saved by the eval harness is different: the share of each question's gold passages found in the top 5.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
HITS = RES / "m3_retrieval_test" / "per_question_hits.json"
VARIANTS = {"naive": "vector", "bm25": "BM25", "row2": "hybrid"}
GOLD_SETS = ["hotpotqa", "2wiki", "musique", "qasper", "custom"]   # QuALITY has no gold passages
ALL_SETS = ["hotpotqa", "2wiki", "musique", "qasper", "quality", "custom"]
MULTI = ["hotpotqa", "2wiki", "musique"]
RUNS = {"vector": "m2_baseline_naive_test", "hybrid": "m3_row2_hybrid_test100", "hybrid+raptor": "m4_row3_raptor_test100",
        "hybrid+raptor+rerank": "m4_row4_raptor_rerank_test100", "hybrid+rerank": "m3_row4_rerank_test100",
        "m5": "m5_row5_test100"}


def boot(x, n=5000, seed=42):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return 100 * np.quantile(b, 0.025), 100 * np.quantile(b, 0.975)


def load(run, ds):
    with open(RES / RUNS[run] / ds / "per_query.jsonl", encoding="utf-8") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def retrieve():
    from apex.eval import datasets as D, metrics as M
    from apex.eval.retrieval_bench import _bench_cfg
    from apex.eval.run import retrieval_scores
    from apex.pipeline import Components, build_retriever

    saved = json.loads((RES / "m3_retrieval_test" / "retrieval.json").read_text(encoding="utf-8"))
    out = {}
    for ds in GOLD_SETS:
        out[ds] = {}
        for v in VARIANTS:
            cfg = _bench_cfg(None, saved["variants"][v], ds)
            ret = build_retriever(Components(cfg))
            e = cfg["eval"]["evidence_match"]
            rows = []
            for it in D.load_split(ds, "test", cfg):
                if not (it.answerable and it.evidence_sets):
                    continue
                texts = [h.node.text for h in ret.retrieve(it.prompt(), k=20, source=it.scope)]
                sc = retrieval_scores(texts, it.evidence_sets, cfg)
                hit = any(any(M.evidence_hits(texts[:5], g, n=int(e["shingle"]), min_overlap=float(e["min_overlap"])))
                          for g in it.evidence_sets)
                rows.append({"qid": it.qid, "hit5": bool(hit), "r5": sc["recall@5"], "mrr": sc["mrr"]})
            out[ds][v] = rows
            print(f"retrieved {ds} {v}: {len(rows)} questions", flush=True)
    write_hits(out)


def write_hits(out):
    HITS.write_text(json.dumps(out, separators=(",", ":")).replace("},{", "},\n{") + "\n", encoding="utf-8")


def recall():
    H = json.loads(HITS.read_text(encoding="utf-8"))
    print("== Recall@5 and MRR, full test split")
    pooled = {v: [r for ds in GOLD_SETS for r in H[ds][v]] for v in VARIANTS}
    for ds in GOLD_SETS:
        print(f"{ds:9s} n={len(H[ds]['row2']):3d} " + "  ".join(
            f"{name} {sum(r['hit5'] for r in H[ds][v])} (MRR {np.mean([r['mrr'] for r in H[ds][v]]):.2f})"
            for v, name in VARIANTS.items()))
    for v, name in VARIANTS.items():
        p = pooled[v]
        h = [r["hit5"] for r in p]
        lo, hi = boot(h)
        print(f"ALL {name:7s} {sum(h)}/{len(h)} = {100*np.mean(h):.1f}% [{lo:.1f}, {hi:.1f}]  MRR {np.mean([r['mrr'] for r in p]):.2f}"
              f"  every passage {sum(r['r5'] >= .999 for r in p)}  share of passages {100*np.mean([r['r5'] for r in p]):.1f}%")
    for v in ("naive", "bm25"):
        lost = sum(a["hit5"] and not b["hit5"] for a, b in zip(pooled[v], pooled["row2"]))
        won = sum(b["hit5"] and not a["hit5"] for a, b in zip(pooled[v], pooled["row2"]))
        m = lost + won
        p = min(1.0, 2 * sum(comb(m, i) for i in range(min(lost, won) + 1)) / 2 ** m)
        print(f"hybrid vs {VARIANTS[v]}: +{won} -{lost} questions, exact McNemar p = {p:.2g}")
    d = [b["r5"] - a["r5"] for a, b in zip(pooled["bm25"], pooled["row2"])]
    lo, hi = boot(d)
    print(f"hybrid vs BM25, share of passages: {100*np.mean(d):+.1f} points [{lo:.1f}, {hi:.1f}]")

    print("\n== With the reranker, 392-question subset")
    ref = {ds: load("hybrid+rerank", ds) for ds in GOLD_SETS}
    for run in ("vector", "hybrid", "hybrid+rerank"):
        x = []
        for ds in GOLD_SETS:
            rows = load(run, ds)
            x += [rows[q]["retrieval"] for q, r in ref[ds].items() if r["answerable"] and r.get("retrieval")]
        hit = [r["recall@5"] > 0 for r in x]
        print(f"{run:14s} {sum(hit)}/{len(hit)} = {100*np.mean(hit):.1f}%  MRR {np.mean([r['mrr'] for r in x]):.2f}")


def raptor():
    print("\n== RAPTOR off -> on, questions that need two or more passages")
    for off, on in (("hybrid", "hybrid+raptor"), ("hybrid+rerank", "hybrid+raptor+rerank")):
        a, b = [], []
        for ds in MULTI:
            A, B = load(off, ds), load(on, ds)
            for q, r in A.items():
                if r.get("retrieval") and B.get(q, {}).get("retrieval"):
                    a.append(r["retrieval"]["recall@5"])
                    b.append(B[q]["retrieval"]["recall@5"])
        d = np.array(b) - np.array(a)
        lo, hi = boot(d, 10000)
        print(f"{off}: n={len(a)}  {100*np.mean(a):.1f}% -> {100*np.mean(b):.1f}%  ({100*d.mean():.1f} [{lo:.1f}, {hi:.1f}])"
              f"  every passage {sum(x >= .999 for x in a)} -> {sum(x >= .999 for x in b)}")


def latency():
    print("\n== Latency p50 / p95 (seconds), six datasets pooled")
    for run in ("hybrid", "hybrid+rerank"):
        ret, tot = [], []
        for ds in ALL_SETS:
            for r in load(run, ds).values():
                s = json.loads((RES / RUNS[run] / "traces" / f"{r['trace_id']}.json").read_text(encoding="utf-8"))["stages"]["retrieve"]
                k = s.get("rerank") or {}
                if not k or k["n_computed"] == k["n"]:            # skip reranker cache hits
                    ret.append(s["latency_ms"] / 1000)
                if not r["cost"].get("gen_cache_hit"):            # skip cached answers
                    tot.append(r["cost"]["total_ms"] / 1000)
        print(f"{run:14s} retrieval {np.percentile(ret, 50):.3f} / {np.percentile(ret, 95):.3f}"
              f"   full answer {np.percentile(tot, 50):.1f} / {np.percentile(tot, 95):.1f}")


def answers():
    print("\n== Automatic answer scores, 532 questions")
    for run in ("hybrid+rerank", "m5"):
        right = both = n = 0
        for ds in ALL_SETS:
            for r in load(run, ds).values():
                ok = (r["scores"].get("mc_acc", r["scores"].get("acc", 0)) or 0) >= 1
                sup = r["abstained"] or ((r.get("nli") or {}).get("faithfulness") or 0) >= 0.999
                n, right, both = n + 1, right + ok, both + (ok and sup)
        print(f"{run:14s} right {right}/{n} = {100*right/n:.1f}%   right and supported {both}/{n} = {100*both/n:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieve", action="store_true", help="re-run retrieval before computing")
    if ap.parse_args().retrieve:
        retrieve()
    recall(); raptor(); latency(); answers()
