"""L1 routing: cosine similarity between the query embedding and intent prototype vectors.

An intent may have several prototypes (one centroid, or one per question cluster); its similarity is the
best of them. L1 answers only if the top intent reaches `tau` and beats the second intent by `margin`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

from apex.config import resolve_path


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Prototypes:
    def __init__(self, intents: List[str], vectors: np.ndarray, meta: Optional[Dict[str, Any]] = None):
        self.intents, self.vectors, self.meta = list(intents), unit(np.asarray(vectors, dtype=np.float32)), meta or {}

    @classmethod
    def load(cls, path: str, embedder: Optional[str] = None) -> "Prototypes":
        d = json.loads(resolve_path(path).read_text(encoding="utf-8"))
        if embedder and d["meta"].get("embedder") != embedder:
            raise ValueError(f"{path} was built with {d['meta'].get('embedder')}, not {embedder}")
        return cls([p["intent"] for p in d["prototypes"]], np.array([p["vector"] for p in d["prototypes"]]), d["meta"])

    def save(self, path) -> None:
        protos = [{"intent": i, "vector": [round(float(x), 5) for x in v]} for i, v in zip(self.intents, self.vectors)]
        resolve_path(str(path)).write_text(json.dumps({"meta": self.meta, "prototypes": protos}), encoding="utf-8")

    def rank(self, vec: np.ndarray) -> List[tuple]:
        """[(intent, similarity)] best first, one entry per intent."""
        best: Dict[str, float] = {}
        for i, s in zip(self.intents, self.vectors @ vec):
            best[i] = max(best.get(i, -1.0), float(s))
        return sorted(best.items(), key=lambda x: (-x[1], x[0]))

    def decide(self, vec: np.ndarray, tau: float, margin: float) -> Dict[str, Any]:
        r = self.rank(vec)
        gap = r[0][1] - r[1][1] if len(r) > 1 else 1.0
        ok = r[0][1] >= tau and gap >= margin
        return {"intent": r[0][0] if ok else None, "top": r[0][0], "similarity": round(r[0][1], 4), "margin": round(gap, 4)}
