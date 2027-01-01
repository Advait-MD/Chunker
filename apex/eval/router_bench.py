"""M6 router benchmark: build the labelled pool, log L2 decisions, tune L1, run the promotion loop, score each tier.

  python -m apex.eval.router_bench pool                         labelled questions that are in no eval split
  python -m apex.eval.router_bench l2 --split pool|dev|test     ask the L2 model about every question (LLM-only routing)
  python -m apex.eval.router_bench prototypes                   v1: one centroid per intent
  python -m apex.eval.router_bench mine                         rules/v2.yaml and prototypes/v2.json from the log
  python -m apex.eval.router_bench tune --config C              sweep tau and margin on dev
  python -m apex.eval.router_bench score --config C --split S   accuracy, coverage, calls avoided, latency

Gold intents. MuSiQue, HotpotQA, 2Wiki and the custom `mh` questions are MULTI_HOP; QASPER, QuALITY and the other
custom questions are SINGLE_HOP: labels by dataset, not by hand. CHITCHAT and OUT_OF_SCOPE come from
apex/router/data/handwritten.json. No set labels THEMATIC, and with the tree off it runs the same path as
SINGLE_HOP, so the two count as one route here ("LOOKUP" in the reports).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from apex.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from apex.eval import datasets as D  # noqa: E402
from apex.eval import metrics as M  # noqa: E402

OUT = REPO_ROOT / "results" / "m6_router"
HAND = REPO_ROOT / "apex" / "router" / "data" / "handwritten.json"
BENCH = ["qasper", "quality", "musique", "hotpotqa", "2wiki"]
N_POOL = {"qasper": 150, "quality": 150, "musique": 100, "hotpotqa": 100, "2wiki": 100}


def merged(intent: str) -> str:
    return "LOOKUP" if intent in ("SINGLE_HOP", "THEMATIC") else intent


def gold_intent(it: D.EvalItem) -> str:
    if it.dataset == "custom":
        return "MULTI_HOP" if it.meta.get("kind") == "mh" else "SINGLE_HOP"
    return "MULTI_HOP" if it.dataset in D.POOLED else "SINGLE_HOP"


def _hand(split: str) -> List[Dict[str, Any]]:
    d = json.loads(HAND.read_text(encoding="utf-8"))
    return [{"qid": x["qid"], "dataset": "handwritten", "question": x["question"], "gold": x["intent"]}
            for x in d["items"] if x["split"] == split]


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_pool(cfg) -> List[Dict[str, Any]]:
    """Questions from the raw benchmark files that are in neither dev nor test (same article or paper excluded too)."""
    rows = _hand("train")
    for name in BENCH:
        sp = D.read_splits(name)
        used = set(sp["dev"]) | set(sp["test"])
        groups, _, _ = D.LOADERS[name](D._data_dir(cfg))
        items = [it for g in groups.values() for it in g]
        scopes = {it.scope for it in items if it.qid in used and it.scope}
        used_q = {it.question.lower() for it in items if it.qid in used}
        free = [it for it in items if it.qid not in used and it.scope not in scopes and it.question.lower() not in used_q]
        if len(free) < N_POOL[name]:   # few untouched documents left: allow new questions about used ones
            free = [it for it in items if it.qid not in used and it.question.lower() not in used_q]
        free = list({it.question.lower(): it for it in free}.values())
        pick = random.Random(42).sample(free, min(N_POOL[name], len(free)))
        rows += [{"qid": it.qid, "dataset": name, "question": it.question, "gold": gold_intent(it)} for it in pick]
        print(f"{name}: {len(pick)} of {len(free)} free questions")
    return rows


def questions(split: str, cfg, limit=None) -> List[Dict[str, Any]]:
    if split == "pool":
        return _read(OUT / "pool.jsonl")
    rows = _hand(split)
    for name in BENCH + (["custom"] if split == "test" else []):
        rows += [{"qid": it.qid, "dataset": name, "question": it.question, "gold": gold_intent(it)}
                 for it in D.load_split(name, split, cfg)[:limit]]
    return rows


def ask_l2(split: str, cfg, client, model=None, tag="") -> None:
    from apex.config import deep_merge
    from apex.router.llm_router import LLMRouter
    llm = LLMRouter(deep_merge(cfg, {"router": {"l2": {"model": model}}}) if model else cfg, client)
    rows = questions(split, cfg)
    path = OUT / f"l2_{split}{'_' + tag if tag else ''}.jsonl"
    done = {r["qid"]: r for r in _read(path)} if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if r["qid"] in done:
                continue
            c = llm.classify(r["question"])
            f.write(json.dumps({**r, "l2": c["intent"], "latency_ms": round(c["latency_ms"], 1), "cache_hit": c["cache_hit"]},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {split} {i}/{len(rows)}  {time.time() - t0:.0f}s")
    rs = _read(path)
    print(f"{split}: {len(rs)} questions, L2 accuracy {100 * np.mean([merged(r['l2'] or '') == merged(r['gold']) for r in rs]):.1f}%")
    for g in sorted({merged(r["gold"]) for r in rs}):
        print("  gold", g, dict(Counter(merged(r["l2"] or "none") for r in rs if merged(r["gold"]) == g)))


def embed(rows, comps) -> np.ndarray:
    return np.stack([comps.embedder.embed_query(r["question"], caller="router.l1") for r in rows])


def centroids(rows, vecs):
    from apex.router.semantic import unit
    g = np.array([r["gold"] for r in rows])
    names = sorted(set(g))
    return names, unit(np.stack([vecs[g == n].mean(0) for n in names]))


def build_prototypes(cfg, comps) -> None:
    from apex.router.semantic import Prototypes
    rows = _read(OUT / "pool.jsonl")
    names, v = centroids(rows, embed(rows, comps))
    p = Prototypes(names, v, {"version": 1, "embedder": cfg["models"]["embedder"], "source": "gold-labelled pool, one centroid per intent",
                              "n": dict(Counter(r["gold"] for r in rows))})
    p.save(REPO_ROOT / "apex/router/prototypes/v1.json")
    print("v1", p.meta)


def mine(cfg, comps) -> None:
    import yaml
    from apex.router.rule_miner import cluster_prototypes, mine_rules
    from apex.router.semantic import Prototypes
    rows = [r for r in _read(OUT / "l2_pool.jsonl") if r["l2"]]
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["gold"])].append(r)
    mine_, held = [], []
    for k in sorted(by):
        g = by[k][:]
        random.Random(42).shuffle(g)
        mine_ += g[: len(g) // 2]
        held += g[len(g) // 2:]
    intents = ["CHITCHAT", "SINGLE_HOP", "THEMATIC", "MULTI_HOP", "OUT_OF_SCOPE"]
    seeds = yaml.safe_load((REPO_ROOT / "apex/router/rules/v1.yaml").read_text(encoding="utf-8"))["rules"]
    rep = {"n_mine": len(mine_), "n_held_out": len(held), "by_label": {}}
    for label in ("l2", "gold"):
        res = mine_rules(mine_, held, intents, label=label)
        rep["by_label"][label] = {"reached_gate": len(res["candidates"]), "passed": sum(c["passed"] for c in res["candidates"]),
                                  "shipped": res["shipped"], "failed_examples": [c for c in res["candidates"] if not c["passed"]][:15]}
        print(f"labels from {label}: {len(res['candidates'])} candidates reached the gate, "
              f"{rep['by_label'][label]['passed']} passed, {len(res['shipped'])} kept")
        for s in res["shipped"]:
            print(f"   {s['intent']:12s} {s['term']!r} held-out precision {s['held_out']['precision']:.2f} on {s['held_out']['support']}")
        if label == "l2" or res["shipped"]:
            rules = seeds + [{"id": f"mined_{label}_{i:02d}", "intent": s["intent"], "pattern": s["pattern"], "source": f"mined from {label} labels",
                              "held_out_precision": round(s["held_out"]["precision"], 3), "held_out_support": s["held_out"]["support"]}
                             for i, s in enumerate(res["shipped"])]
            name = {"l2": "v2", "gold": "v2_gold"}[label]
            (REPO_ROOT / f"apex/router/rules/{name}.yaml").write_text(
                f"# Written by `python -m apex.eval.router_bench mine`: the v1 seeds plus rules mined from {label} labels.\n"
                + yaml.safe_dump({"version": name.lstrip("v"), "rules": rules}, sort_keys=False, allow_unicode=True, width=200), encoding="utf-8")
    vecs = embed(rows, comps)
    cl = cluster_prototypes(vecs, [r["gold"] for r in rows])
    names, cv = centroids(rows, vecs)
    allp = list(zip(names, cv)) + cl["prototypes"]
    Prototypes([a for a, _ in allp], np.stack([b for _, b in allp]),
               {"version": 2, "embedder": cfg["models"]["embedder"], "source": "v1 centroids plus HDBSCAN cluster centroids"}).save(
        REPO_ROOT / "apex/router/prototypes/v2.json")
    rep["clusters"], rep["noise"] = cl["clusters"], cl["noise"]
    print("clusters", len(cl["clusters"]), "kept", len(cl["prototypes"]), "noise", cl["noise"], "of", len(rows))
    (OUT / "mining.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")


def tune(cfg, comps) -> None:
    """Dev only. For each prototype file: L1 coverage and accuracy on the questions L0 leaves over."""
    from apex.router.rules import RuleTable
    from apex.router.semantic import Prototypes
    rows = questions("dev", cfg)
    vecs, out = embed(rows, comps), []
    for rv in ("v1", "v2", "v2_gold"):
        p = REPO_ROOT / f"apex/router/rules/{rv}.yaml"
        if not p.exists():
            continue
        rt = RuleTable.load(str(p))
        h = [rt.match(r["question"]) for r in rows]
        n = sum(x is not None for x in h)
        ok = sum(x is not None and merged(x["intent"]) == merged(r["gold"]) for x, r in zip(h, rows))
        print(f"L0 {rv}: covers {n}/{len(rows)}, right {ok}")
        out.append({"rules": rv, "covered": n, "right": ok, "n": len(rows)})
    rt = RuleTable.load(cfg["router"]["rules"])
    left = [i for i, r in enumerate(rows) if rt.match(r["question"]) is None]
    for pv in ("v1", "v2"):
        pr = Prototypes.load(f"apex/router/prototypes/{pv}.json")
        for tau in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
            for mg in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1):
                d = [(pr.decide(vecs[i], tau, mg)["intent"], rows[i]["gold"]) for i in left]
                c = [(a, b) for a, b in d if a]
                acc = np.mean([merged(a) == merged(b) for a, b in c]) if c else None
                out.append({"prototypes": pv, "tau": tau, "margin": mg, "covered": len(c), "of": len(left),
                            "accuracy": None if acc is None else round(float(acc), 4)})
    sweep = [o for o in out if o.get("accuracy") is not None]
    for floor in (0.98, 0.95, 0.9):
        good = sorted((o for o in sweep if o["accuracy"] >= floor), key=lambda o: (-o["covered"], -o["accuracy"]))[:3]
        print(f"best coverage with accuracy >= {floor}:", *good, sep="\n   ")
    print("spec defaults:", [o for o in sweep if o["tau"] == 0.8 and o["margin"] == 0.05] or "cover nothing")
    (OUT / "tune_dev.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def score(cfg, comps, split: str, name: str) -> Dict[str, Any]:
    """Run the full router on each question; compare with LLM-only routing (l2_<split>.jsonl)."""
    from apex.router.router import Router
    rows = questions(split, cfg)
    l2 = {r["qid"]: r for r in _read(OUT / f"l2_{split}.jsonl")}
    miss = [r["qid"] for r in rows if r["qid"] not in l2]
    if miss:
        raise SystemExit(f"{len(miss)} questions have no L2 decision: run `l2 --split {split}` first")
    cfg["router"]["log_path"] = None
    from apex.config import deep_merge
    from apex.index.embedder import Embedder
    from apex.llm import OllamaClient
    # Embeddings skip the response cache, so L1 is charged its real time; run this with the GPU otherwise idle.
    router = Router(cfg, comps.client, Embedder(cfg, OllamaClient(deep_merge(cfg, {"llm": {"cache_enabled": False}}))))
    router.route("warm up the embedding model")
    recs = []
    for r in rows:
        d = router.route(r["question"])
        x = l2[r["qid"]]
        ms = d.latency_ms
        if d.tier == "L2":      # the call is served from cache here: charge what it cost when it really ran
            ms += x["latency_ms"]
        recs.append({**r, "route": d.route, "tier": d.tier, "ms": round(ms, 2), "l2": x["l2"], "l2_ms": x["latency_ms"],
                     "right": merged(d.route) == merged(r["gold"]), "l2_right": merged(x["l2"] or "") == merged(r["gold"])})
    _write(OUT / f"score_{name}_{split}.jsonl", recs)

    def summary(rs):
        n = len(rs)
        tiers = {t: [r for r in rs if r["tier"] == t] for t in ("L0", "L1", "L2", "fallback")}
        fresh = [r["l2_ms"] for r in rs if not l2[r["qid"]]["cache_hit"]]
        return {"n": n, "accuracy": np.mean([r["right"] for r in rs]), "llm_only_accuracy": np.mean([r["l2_right"] for r in rs]),
                "tiers": {t: {"share": len(v) / n, "accuracy": np.mean([r["right"] for r in v]) if v else None} for t, v in tiers.items()},
                "llm_calls_avoided_per_1000": 1000 * (n - len(tiers["L2"])) / n,
                "router_ms": {"p50": M.percentile([r["ms"] for r in rs], 50), "p95": M.percentile([r["ms"] for r in rs], 95)},
                "llm_only_ms": {"p50": M.percentile(fresh, 50), "p95": M.percentile(fresh, 95)} if fresh else None,
                "wrongly_refused": sum(r["route"] in ("CHITCHAT", "OUT_OF_SCOPE") and r["gold"] not in ("CHITCHAT", "OUT_OF_SCOPE") for r in rs),
                "ci": M.bootstrap_ci([float(r["right"]) for r in rs], n=1000, ci=0.95, seed=42)}
    rep = {"config": name, "split": split, "all": summary(recs),
           "benchmarks": summary([r for r in recs if r["dataset"] != "handwritten"]),
           "by_dataset": {d: summary([r for r in recs if r["dataset"] == d]) for d in dict.fromkeys(r["dataset"] for r in recs)}}
    (OUT / f"score_{name}_{split}.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    for k, s in [("all", rep["all"]), ("benchmarks", rep["benchmarks"])] + list(rep["by_dataset"].items()):
        t = s["tiers"]
        print(f"{k:12s} n={s['n']:4d} acc {100*s['accuracy']:.1f} (LLM-only {100*s['llm_only_accuracy']:.1f})  "
              + "  ".join(f"{x} {100*t[x]['share']:.0f}%" + (f"@{100*t[x]['accuracy']:.0f}" if t[x]["accuracy"] is not None else "") for x in t)
              + f"  avoided/1000 {s['llm_calls_avoided_per_1000']:.0f}  refused {s['wrongly_refused']}"
              + f"  ms {s['router_ms']['p50']:.1f}/{s['router_ms']['p95']:.0f}")
    print("LLM-only ms", rep["all"]["llm_only_ms"], "CI", rep["all"]["ci"])
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="apex.eval.router_bench")
    ap.add_argument("cmd", choices=["pool", "l2", "prototypes", "mine", "tune", "score"])
    ap.add_argument("--config"); ap.add_argument("--split", default="dev", choices=["pool", "dev", "test"])
    ap.add_argument("--model"); ap.add_argument("--tag", default="", help="suffix for a side experiment's l2 file"); ap.add_argument("--name", default="row6")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "pool":
        _write(OUT / "pool.jsonl", build_pool(cfg))
        return
    from apex.pipeline import Components
    comps = Components(cfg)
    if a.cmd == "l2":
        ask_l2(a.split, cfg, comps.client, a.model, a.tag)
    elif a.cmd == "prototypes":
        build_prototypes(cfg, comps)
    elif a.cmd == "mine":
        mine(cfg, comps)
    elif a.cmd == "tune":
        tune(cfg, comps)
    elif a.cmd == "score":
        score(cfg, comps, a.split, a.name)


if __name__ == "__main__":
    main()
