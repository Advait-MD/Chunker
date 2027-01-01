"""The three routing tiers, cheapest first: L0 rules → L1 prototypes → L2 model (spec §2.5)."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from apex.config import resolve_path
from apex.router.llm_router import LLMRouter
from apex.router.rules import RuleTable
from apex.router.semantic import Prototypes


def router_text(query: str) -> str:
    """The question alone. Multiple-choice options are dropped, so the router can't recognise a benchmark by its format."""
    return query.split("\n\nOptions:\n", 1)[0].strip()


@dataclass
class Decision:
    route: str
    tier: str                       # L0 | L1 | L2 | fallback
    latency_ms: float = 0.0
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Router:
    def __init__(self, cfg: Dict[str, Any], client, embedder):
        r = cfg["router"]
        self.cfg, self.embedder = r, embedder
        self.rules = RuleTable.load(r["rules"]) if r["l0"]["enabled"] else None
        self.protos = Prototypes.load(r["prototypes"], cfg["models"]["embedder"]) if r["l1"]["enabled"] else None
        self.llm = LLMRouter(cfg, client) if r["l2"]["enabled"] else None
        self.fallback = r["fallback_route"]
        self.log_path = resolve_path(r["log_path"]) if r.get("log_path") else None
        self._lock = threading.Lock()

    def route(self, query: str) -> Decision:
        t0 = time.perf_counter()
        d = self._route(router_text(query))
        d.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return d

    def _route(self, q: str) -> Decision:
        detail: Dict[str, Any] = {}
        if self.rules:
            hit = self.rules.match(q)
            if hit:
                return Decision(hit["intent"], "L0", detail={"rules": hit["rules"], "rules_version": self.rules.version})
        if self.protos:
            s = self.protos.decide(self.embedder.embed_query(q, caller="router.l1"),
                                   float(self.cfg["l1"]["tau"]), float(self.cfg["l1"]["margin"]))
            detail["l1"] = s
            if s["intent"]:
                return Decision(s["intent"], "L1", detail=detail)
        if self.llm:
            r = self.llm.classify(q)
            detail["l2"] = r["intent"]
            if r["intent"]:
                self._log(q, r["intent"])
                if r["intent"] in ("CHITCHAT", "OUT_OF_SCOPE") and not self.cfg["l2"]["can_refuse"]:
                    detail["refusal_overruled"] = True   # let retrieval and the sufficiency check decide
                    return Decision("SINGLE_HOP", "L2", detail=detail)
                return Decision(r["intent"], "L2", detail=detail)
        return Decision(self.fallback, "fallback", detail=detail)

    def _log(self, query: str, intent: str) -> None:
        """Every L2 decision feeds the rule miner."""
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"query": query, "intent": intent}, ensure_ascii=False) + "\n")
