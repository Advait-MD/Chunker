"""Rule promotion loop (spec §2.5): turn logged L2 decisions into L0 rules and fresh L1 prototypes.

  1. class-based TF-IDF finds the terms that set each intent apart;
  2. mutual information between term presence and intent keeps the informative ones;
  3. HDBSCAN on the query embeddings finds question clusters, whose centroids become L1 prototypes;
  4. a rule ships only if, on a held-out slice, its precision and support pass the gate.

Mining labels come from the L2 log. The gate scores rules against gold intents where they are known, so a
habit of the small model can't promote itself.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

import numpy as np

from apex.router.rules import normalize_query


def term_pattern(term: str) -> str:
    return r"\b" + r"\W+".join(re.escape(w) for w in term.split()) + r"\b"


def candidate_terms(texts: Sequence[str], labels: Sequence[str], intent: str, min_df: int = 10,
                    top: int = 80) -> List[Dict[str, Any]]:
    """n-grams (1-3 words) that rank high for `intent` by both c-TF-IDF and mutual information."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_selection import mutual_info_classif

    y = np.array([l == intent for l in labels])
    if not y.any() or y.all():
        return []
    vec = CountVectorizer(ngram_range=(1, 3), min_df=min(min_df, max(2, int(y.sum()) // 2)), binary=True, token_pattern=r"\b\w+\b")
    try:
        X = vec.fit_transform([normalize_query(t) for t in texts])
    except ValueError:      # no term is frequent enough
        return []
    terms = vec.get_feature_names_out()
    tf_in, tf_all = np.asarray(X[y].sum(0)).ravel(), np.asarray(X.sum(0)).ravel()
    avg = tf_all.sum() / 2  # mean words per class, two classes: intent and rest
    ctfidf = tf_in / max(1, tf_in.sum()) * np.log(1 + avg / tf_all)
    mi = mutual_info_classif(X, y, discrete_features=True)
    positive = tf_in / y.sum() > (tf_all - tf_in) / max(1, (~y).sum())
    a = set(np.argsort(-ctfidf)[:top]); b = set(np.argsort(-mi)[:top])
    keep = [i for i in a & b if positive[i]]
    return sorted(({"term": terms[i], "ctfidf": float(ctfidf[i]), "mi": float(mi[i])} for i in keep),
                  key=lambda d: (-d["mi"], d["term"]))


def score_pattern(pattern: str, texts: Sequence[str], labels: Sequence[str], intent: str) -> Dict[str, float]:
    hit = [l == intent for t, l in zip(texts, labels) if re.search(pattern, normalize_query(t))]
    return {"support": len(hit), "precision": sum(hit) / len(hit) if hit else 0.0}


def mine_rules(mine: List[Dict[str, Any]], held: List[Dict[str, Any]], intents: Sequence[str], min_precision: float = 0.95,
               min_support: int = 20, label: str = "l2") -> Dict[str, Any]:
    """Rows need `question`, `gold` and the mining label. Returns shipped rules and every candidate that reached the gate."""
    mt, ml = [r["question"] for r in mine], [r[label] for r in mine]
    ht, hg = [r["question"] for r in held], [r["gold"] for r in held]
    shipped, tried = [], []
    for intent in intents:
        terms = [c["term"] for c in candidate_terms(mt, ml, intent)]
        pats = {t: term_pattern(t) for t in terms}
        top = terms[:20]        # ordered pairs of strong terms reach phrasing that no single n-gram covers
        pats.update({f"{a} … {b}": term_pattern(a) + ".*" + term_pattern(b) for a in top for b in top
                     if not set(a.split()) & set(b.split())})
        ok = []
        for name, p in pats.items():
            m = score_pattern(p, mt, ml, intent)
            if m["precision"] < min_precision or m["support"] < min_support:
                continue
            h = score_pattern(p, ht, hg, intent)
            passed = h["precision"] >= min_precision and h["support"] >= min_support
            rec = {"intent": intent, "term": name, "pattern": p, "mine": m, "held_out": h, "passed": passed}
            tried.append(rec)
            if passed:
                ok.append(rec)
        covered: set = set()    # greedy: add a rule only if it catches held-out questions no earlier rule catches
        ok.sort(key=lambda r: (-r["held_out"]["support"], -r["held_out"]["precision"], r["term"]))
        for r in ok:
            hits = {i for i, t in enumerate(ht) if re.search(r["pattern"], normalize_query(t))}
            if len(hits - covered) >= 5:
                covered |= hits
                shipped.append(r)
    return {"shipped": shipped, "candidates": tried}


def cluster_prototypes(vectors: np.ndarray, labels: Sequence[str], min_cluster_size: int = 8,
                       min_purity: float = 0.8) -> Dict[str, Any]:
    """HDBSCAN over query embeddings; each cluster that is mostly one intent becomes a prototype."""
    from sklearn.cluster import HDBSCAN

    lab = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(np.asarray(vectors, dtype=np.float64))
    labels = np.array(labels)
    protos, info = [], []
    for c in sorted(set(lab) - {-1}):
        idx = np.where(lab == c)[0]
        vals, n = np.unique(labels[idx], return_counts=True)
        top, purity = str(vals[n.argmax()]), float(n.max() / len(idx))
        info.append({"cluster": int(c), "size": len(idx), "intent": top, "purity": round(purity, 3), "kept": purity >= min_purity})
        if purity >= min_purity:
            protos.append((top, vectors[idx][labels[idx] == top].mean(0)))
    return {"prototypes": protos, "clusters": info, "noise": int((lab == -1).sum())}
