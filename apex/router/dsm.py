"""The query state machine (spec §2.5): a transition table, `state × event → next_state, action`.

Transitions are deterministic. Where one event can lead to two states, the entry lists guarded options
and the first guard that holds wins. Every transition is logged on the trace. An event with no entry for
the current state raises, so an illegal path can never pass silently.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROUTES = ("CHITCHAT", "CACHED", "SINGLE_HOP", "THEMATIC", "MULTI_HOP", "OUT_OF_SCOPE")
TERMINAL = ("DONE", "ABSTAIN")


class Transition(NamedTuple):
    guard: Optional[str]
    next_state: str
    action: str


T = Transition
TABLE: Dict[Tuple[str, str], List[Transition]] = {
    ("RECEIVED", "route"): [T(None, "ROUTED", "pick a route: L0 rules, L1 prototypes, L2 model")],
    ("RECEIVED", "no_router"): [T(None, "RETRIEVING", "retrieve")],             # ablation rows 1-5
    ("ROUTED", "CHITCHAT"): [T(None, "DONE", "canned reply, no retrieval")],
    ("ROUTED", "CACHED"): [T(None, "DONE", "return the stored answer")],
    ("ROUTED", "OUT_OF_SCOPE"): [T(None, "ABSTAIN", "decline without retrieval")],
    ("ROUTED", "SINGLE_HOP"): [T(None, "RETRIEVING", "retrieve")],
    ("ROUTED", "THEMATIC"): [T(None, "RETRIEVING", "retrieve")],                # summary level only if the tree is on
    ("ROUTED", "MULTI_HOP"): [T(None, "RETRIEVING", "retrieve")],               # M7 adds decomposition here
    ("RETRIEVING", "hits"): [T(None, "FILTERING", "filter, dedup, prune, check sufficiency")],
    ("FILTERING", "sufficient"): [T(None, "GENERATING", "generate")],
    ("FILTERING", "insufficient"): [T("can_rewrite", "REWRITE", "rewrite the query"),
                                    T(None, "ABSTAIN", "decline: not enough evidence")],
    ("REWRITE", "rewritten"): [T(None, "RETRIEVING", "retrieve with the rewritten query")],
    ("REWRITE", "no_change"): [T(None, "FILTERING", "keep the first evidence")],
    ("GENERATING", "answered"): [T("can_verify", "VERIFYING", "check every sentence against its citations"),
                                 T(None, "DONE", "return")],
    ("GENERATING", "abstained"): [T(None, "ABSTAIN", "return the model's abstention")],
    ("VERIFYING", "supported"): [T(None, "DONE", "return")],
    ("VERIFYING", "unsupported"): [T("can_regenerate", "REGENERATE", "regenerate with feedback"),
                                   T(None, "FLAG", "flag or remove unsupported sentences")],
    ("REGENERATE", "regenerated"): [T(None, "VERIFYING", "check again")],
    ("FLAG", "flagged"): [T(None, "DONE", "return")],
}


class IllegalTransition(RuntimeError):
    pass


class Machine:
    """One query's run through TABLE. Guards count down the allowed rewrites and regenerations."""

    def __init__(self, trace, max_rewrites: int = 0, max_regenerations: int = 0, verify: bool = False):
        self.trace = trace
        self.state = "RECEIVED"
        self.left = {"REWRITE": int(max_rewrites), "REGENERATE": int(max_regenerations)}
        self.verify = bool(verify)
        self.log: List[Dict[str, Any]] = trace.extra.setdefault("transitions", [])

    def _guard(self, name: Optional[str]) -> bool:
        if name is None:
            return True
        return {"can_rewrite": self.left["REWRITE"] > 0, "can_regenerate": self.left["REGENERATE"] > 0,
                "can_verify": self.verify}[name]

    def fire(self, event: str) -> str:
        options = TABLE.get((self.state, event))
        if options is None:
            raise IllegalTransition(f"no transition for event {event!r} in state {self.state}")
        t = next((o for o in options if self._guard(o.guard)), None)
        if t is None:
            raise IllegalTransition(f"every guard failed for event {event!r} in state {self.state}")
        if t.next_state in self.left:
            self.left[t.next_state] -= 1
        self.log.append({"from": self.state, "event": event, "to": t.next_state, "action": t.action})
        self.state = t.next_state
        self.trace.enter(t.next_state)
        return t.next_state
