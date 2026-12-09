"""M5 test: context precision for row 5e and M3 row 4 (offline, the eval's own function), plus generator tokens, LLM calls and abstentions. Run: PYTHONPATH=. python scripts/m5_test_context_precision.py"""
import json, sys, random
from pathlib import Path
from apex.config import load_config
from apex.eval import datasets as D
from apex.eval.run import context_precision
cfg = load_config("configs/ablations/row5e_margin.yaml")
A, B = Path("results/m5_row5_test100"), Path("results/m3_row4_rerank_test100")
def rows(p): return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8")}
def boot(d, n=10000, seed=0):
    r = random.Random(seed); m = sum(d)/len(d); bs = sorted(sum(r.choice(d) for _ in d)/len(d) for _ in range(n))
    lo, hi = bs[int(.025*n)], bs[int(.975*n)]; c = [x - m for x in d]
    p = sum(abs(sum(r.choice(c) for _ in c)/len(c)) >= abs(m) for _ in range(2000))/2000
    return m, lo, hi, p
for ds in ["2wiki", "custom", "hotpotqa", "musique", "qasper", "quality"]:
    ra, rb = rows(A/ds/"per_query.jsonl"), rows(B/ds/"per_query.jsonl")
    items = {it.qid: it for it in D.load_split(ds, "test", cfg)}
    diffs, ca, cb = [], [], []
    for q in ra:
        it = items.get(q)
        if it is None or q not in rb: continue
        a = context_precision([e["text"] for e in ra[q]["evidence"]], it.evidence_sets, cfg)
        b = context_precision([e["text"] for e in rb[q]["evidence"]], it.evidence_sets, cfg)
        if a is None or b is None: continue
        ca.append(a); cb.append(b); diffs.append(100*(a-b))
    gen = [r["cost"].get("generator_prompt_tokens", 0) for r in ra.values()]
    g4 = [r["cost"]["prompt_tokens"] for r in rb.values()]
    calls = sum(r["cost"]["llm_calls"] for r in ra.values())/len(ra)
    ab = lambda R: (sum(r["abstained"] for r in R.values()), sum(r["abstained"] and not r["answerable"] for r in R.values()), sum(not r["answerable"] for r in R.values()))
    s = f"{ds}: n={len(ra)} gen tokens {sum(g4)/len(g4):.0f} -> {sum(gen)/len(gen):.0f} ({100*(sum(gen)/sum(g4)-1):+.0f}%) calls/q {calls:.2f} abstain row4 {ab(rb)} row5 {ab(ra)}"
    if diffs:
        m, lo, hi, p = boot(diffs)
        s += f" | ctx prec n={len(diffs)} {100*sum(ca)/len(ca):.1f} vs {100*sum(cb)/len(cb):.1f} d {m:+.1f} ({lo:+.1f},{hi:+.1f}) p={p:.3f}"
    print(s, flush=True)
