"""M6: the state machine table, the three routing tiers, the answer cache and the rule-promotion gate."""

import json

import numpy as np
import pytest

from apex import config as C
from apex.index.embedder import Embedder
from apex.llm import OllamaClient
from apex.router import router_text
from apex.router.dsm import ROUTES, TABLE, TERMINAL, IllegalTransition, Machine
from apex.router.router import Router
from apex.router.rule_miner import cluster_prototypes, mine_rules
from apex.router.rules import AnswerCache, RuleTable, normalize_query
from apex.router.semantic import Prototypes
from apex.trace.tracer import Trace
from tests.conftest import FakeOllama, bow_embedding


def machine(**kw):
    return Machine(Trace(query="q", config_hash="c"), **kw)


def run(m, *events):
    return [m.fire(e) for e in events]


# ---- state machine
def test_table_is_closed_and_every_state_can_finish():
    states = {s for s, _ in TABLE}
    nexts = {t.next_state for ts in TABLE.values() for t in ts}
    assert nexts <= states | set(TERMINAL)                       # no dead ends
    assert not states & set(TERMINAL)                            # nothing leaves a terminal state
    assert states - {"RECEIVED"} <= nexts                        # every state is reachable
    assert all(ts[-1].guard is None for ts in TABLE.values())    # an unguarded default always exists
    assert all(("ROUTED", r) in TABLE for r in ROUTES)


def test_happy_path_and_trace():
    m = machine(verify=True)
    assert run(m, "route", "SINGLE_HOP", "hits", "sufficient", "answered", "supported") == \
        ["ROUTED", "RETRIEVING", "FILTERING", "GENERATING", "VERIFYING", "DONE"]
    assert [s["state"] for s in m.trace.states] == ["RECEIVED", "ROUTED", "RETRIEVING", "FILTERING", "GENERATING", "VERIFYING", "DONE"]
    assert [t["event"] for t in m.trace.extra["transitions"]][:2] == ["route", "SINGLE_HOP"]


def test_rewrite_and_regeneration_happen_at_most_once():
    m = machine(max_rewrites=1, max_regenerations=1, verify=True)
    assert run(m, "no_router", "hits", "insufficient", "rewritten", "hits", "insufficient")[-1] == "ABSTAIN"
    m = machine(max_rewrites=1, max_regenerations=1, verify=True)
    assert run(m, "no_router", "hits", "sufficient", "answered", "unsupported", "regenerated", "unsupported", "flagged") == \
        ["RETRIEVING", "FILTERING", "GENERATING", "VERIFYING", "REGENERATE", "VERIFYING", "FLAG", "DONE"]


@pytest.mark.parametrize("route,end", [("CHITCHAT", "DONE"), ("CACHED", "DONE"), ("OUT_OF_SCOPE", "ABSTAIN")])
def test_short_routes_skip_retrieval(route, end):
    assert run(machine(), "route", route) == ["ROUTED", end]


def test_illegal_transition_raises():
    with pytest.raises(IllegalTransition):
        machine().fire("sufficient")
    m = machine()
    run(m, "route", "CHITCHAT")
    with pytest.raises(IllegalTransition):
        m.fire("hits")


# ---- L0
@pytest.mark.parametrize("q,intent", [
    ("Hello!", "CHITCHAT"), ("Thank you so much.", "CHITCHAT"), ("What can you do?", "CHITCHAT"),
    ("Which film came out first, Alien or Dune?", "MULTI_HOP"), ("Are Lyon and Nice both in France?", "MULTI_HOP"),
    ("Compare hooks with class components", "MULTI_HOP"),
    ("What dataset is used?", None), ("Who are you calling a liar in chapter 3?", None), ("Hello world is printed by which program?", None)])
def test_seed_rules(q, intent):
    hit = RuleTable.load("apex/router/rules/v1.yaml").match(q)
    assert (hit and hit["intent"]) == intent


def test_conflicting_rules_abstain(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("version: 9\nrules:\n  - {id: a, intent: CHITCHAT, pattern: hello}\n  - {id: b, intent: MULTI_HOP, pattern: both}\n", encoding="utf-8")
    t = RuleTable.load(str(p))
    assert t.match("hello")["rules"] == ["a"]
    assert t.match("hello both") is None


def test_normalize_and_router_text():
    assert normalize_query("  What’s   NEW?! ") == "what's new"
    assert router_text("Why?\n\nOptions:\n(A) x\n(B) y") == "Why?"


def test_answer_cache_keys_on_query_scope_corpus_and_config(tmp_path):
    a = AnswerCache(str(tmp_path / "a.sqlite"), "h1")
    a.put("What is X?", None, "nodes:3", {"answer": "x"})
    assert a.get("what is x", None, "nodes:3") == {"answer": "x"}
    assert a.get("what is x", "doc.pdf", "nodes:3") is None
    assert a.get("what is x", None, "nodes:4") is None           # corpus changed
    assert AnswerCache(str(tmp_path / "a.sqlite"), "h2").get("what is x", None, "nodes:3") is None


# ---- L1, L2 and tier order
def test_prototype_threshold_and_margin(tmp_path):
    p = Prototypes(["A", "B", "A"], np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), {"embedder": "e"})
    v = np.array([0.0, 0.6, 0.8], dtype=np.float32)
    assert p.decide(v, 0.75, 0.1)["intent"] == "A"               # best prototype of each intent
    assert p.decide(v, 0.85, 0.1)["intent"] is None
    assert p.decide(v, 0.75, 0.3)["intent"] is None
    p.save(tmp_path / "p.json")
    assert Prototypes.load(str(tmp_path / "p.json"), "e").intents == ["A", "B", "A"]
    with pytest.raises(ValueError):
        Prototypes.load(str(tmp_path / "p.json"), "other")


@pytest.fixture
def rcfg(cfg, tmp_path):
    vecs = np.array([bow_embedding("alpha beta gamma"), bow_embedding("delta epsilon zeta")])
    Prototypes(["SINGLE_HOP", "MULTI_HOP"], vecs, {"embedder": cfg["models"]["embedder"]}).save(tmp_path / "p.json")
    return C.deep_merge(cfg, {"router": {"enabled": True, "prototypes": str(tmp_path / "p.json"), "log_path": str(tmp_path / "l2.jsonl")}})


def make(cfg, intent="THEMATIC"):
    fake = FakeOllama(lambda p: {"intent": intent})
    client = OllamaClient(cfg, transport=fake)
    return Router(cfg, client, Embedder(cfg, client)), fake


def test_tiers_run_cheapest_first(rcfg, tmp_path):
    r, fake = make(rcfg)
    assert (r.route("hello").tier, len(fake.calls)) == ("L0", 0)
    d = r.route("alpha beta gamma")
    assert (d.route, d.tier, fake.count("/api/generate")) == ("SINGLE_HOP", "L1", 0)
    d = r.route("omega sigma kappa")
    assert (d.route, d.tier, fake.count("/api/generate")) == ("THEMATIC", "L2", 1)
    assert json.loads((tmp_path / "l2.jsonl").read_text()) == {"query": "omega sigma kappa", "intent": "THEMATIC"}


def test_model_refusal_can_be_overruled_and_fallback(rcfg):
    r, _ = make(rcfg, "OUT_OF_SCOPE")
    assert r.route("omega sigma kappa").route == "OUT_OF_SCOPE"
    r, _ = make(C.deep_merge(rcfg, {"router": {"l2": {"can_refuse": False}}}), "OUT_OF_SCOPE")
    assert r.route("omega sigma kappa").route == "SINGLE_HOP"
    r, _ = make(rcfg, "NONSENSE")
    d = r.route("lambda theta rho")      # a new question: the client caches replies by prompt
    assert (d.route, d.tier) == ("SINGLE_HOP", "fallback")


# ---- promotion loop
def _rows(n, noise=0):
    out = []
    for i in range(n):
        out.append({"question": f"which of the two films number {i} is older", "l2": "MULTI_HOP", "gold": "MULTI_HOP"})
        out.append({"question": f"what dataset does paper {i} use", "l2": "SINGLE_HOP", "gold": "SINGLE_HOP"})
    for i in range(noise):
        out.append({"question": f"older results for model {i}", "l2": "MULTI_HOP", "gold": "SINGLE_HOP"})
    return out


def test_miner_ships_only_rules_that_pass_the_gate():
    res = mine_rules(_rows(40), _rows(40), ["MULTI_HOP", "SINGLE_HOP"])
    assert {s["intent"] for s in res["shipped"]} == {"MULTI_HOP", "SINGLE_HOP"}
    assert all(s["held_out"]["precision"] >= 0.95 and s["held_out"]["support"] >= 20 for s in res["shipped"])
    assert mine_rules(_rows(40), _rows(10), ["MULTI_HOP"])["shipped"] == []                  # too little support
    noisy = mine_rules(_rows(40, 30), _rows(40, 30), ["MULTI_HOP"])                          # the model mislabels "older"
    assert "older" not in {s["term"] for s in noisy["shipped"]}


def test_cluster_prototypes_drop_mixed_clusters():
    rng = np.random.default_rng(0)
    a, b = rng.normal([5, 0], 0.05, (30, 2)), rng.normal([0, 5], 0.05, (30, 2))
    res = cluster_prototypes(np.vstack([a, b]), ["A"] * 30 + ["A", "B"] * 15)
    assert [p[0] for p in res["prototypes"]] == ["A"]
    assert len(res["clusters"]) == 2
