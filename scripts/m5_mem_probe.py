"""M5 memory probe: replay test questions through the row 5 pipeline and record the process's private memory
after each question and after each stage, to find what makes the eval process grow (it reached 10.6 GB on
QuALITY on 9 Dec). LLM and NLI calls of already-run questions come from the caches.
Writes results/m5_memprobe/<dataset>.jsonl."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import psutil

from apex.config import load_config
from apex.eval import datasets as D
from apex.pipeline import PIPELINES, Components


def mb():
    return psutil.Process().memory_info().private / 2**20 if hasattr(psutil.Process().memory_info(), "private") \
        else psutil.Process().memory_info().rss / 2**20


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablations/row5e_margin.yaml")
    ap.add_argument("--dataset", default="quality")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default="results/m5_memprobe")
    a = ap.parse_args()
    cfg = load_config(a.config, overrides={**D.bench_overrides(a.dataset), "trace": {"enabled": False}})
    m0 = mb()
    comps = Components(cfg)
    pipe = PIPELINES[cfg.get("pipeline", "naive")](comps)
    print(f"start {m0:.0f} MB, after components {mb():.0f} MB", flush=True)

    # wrap stages to record memory deltas
    deltas = {}
    def wrap(obj, name, label):
        fn = getattr(obj, name)
        def w(*args, **kw):
            before = mb()
            r = fn(*args, **kw)
            deltas.setdefault(label, []).append(mb() - before)
            return r
        setattr(obj, name, w)
    if pipe.filter is not None:
        wrap(pipe.filter, "run", "filter")
        wrap(comps.embedder, "embed_documents", "embed_documents")
    if getattr(pipe, "verifier", None) is not None:
        wrap(pipe.verifier, "verify", "verify")
    rr = getattr(pipe.retriever, "reranker", None)
    if rr is not None:
        wrap(rr, "score", "rerank")
    wrap(pipe.retriever, "retrieve", "retrieve")

    items = D.load_split(a.dataset, a.split, cfg)[:a.n]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.dataset}.jsonl", "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            deltas.clear()
            t0 = time.perf_counter()
            pipe.answer(it.question, source=it.scope, save_trace=False)
            pipe.retrieve_ranked(it.question, k=20, source=it.scope)  # as run.py does for retrieval metrics
            gc.collect()
            row = {"i": i, "qid": it.qid, "mb": round(mb()), "s": round(time.perf_counter() - t0, 1),
                   "deltas": {k: round(sum(v)) for k, v in deltas.items()}}
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
