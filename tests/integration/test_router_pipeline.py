"""M6 end to end, offline: one query per route through the pipeline, with the trace it leaves."""

import numpy as np
import pytest

from apex import config as C
from apex.pipeline import Components, NaivePipeline
from apex.ingest.pipeline import ingest_path
from apex.llm import OllamaClient
from apex.router.semantic import Prototypes
from tests.conftest import FakeOllama, bow_embedding


def answer_fn(payload):
    if "intent" in str(payload.get("format")):
        q = payload["prompt"].lower()
        return {"intent": "OUT_OF_SCOPE" if "taxi" in q else "THEMATIC" if "theme" in q else "MULTI_HOP"}
    return FakeOllama.default_answer(payload)


@pytest.fixture
def pipe(cfg, tmp_path):
    d = tmp_path / "corpus"; d.mkdir()
    (d / "freedonia.txt").write_text("The capital of Freedonia is Fredville. Fredville sits on the river Marx.", encoding="utf-8")
    protos = Prototypes(["SINGLE_HOP", "MULTI_HOP"], np.array([bow_embedding("what is the capital of freedonia"), bow_embedding("zzz yyy xxx")]),
                        {"embedder": cfg["models"]["embedder"]})
    protos.save(tmp_path / "p.json")
    cfg = C.deep_merge(cfg, {"router": {"enabled": True, "prototypes": str(tmp_path / "p.json"), "log_path": None,
                                        "answer_cache": {"enabled": True, "path": str(tmp_path / "ans.sqlite")}}})
    fake = FakeOllama(answer_fn)
    comps = Components(cfg, client=OllamaClient(cfg, transport=fake))
    ingest_path(str(d), cfg, comps.store, comps.embedder)
    return NaivePipeline(comps), fake


@pytest.mark.parametrize("q,route,tier,end,calls", [
    ("Hello there!", "CHITCHAT", "L0", "DONE", 0),
    ("What is the capital of Freedonia?", "SINGLE_HOP", "L1", "DONE", 1),
    ("Overall theme please", "THEMATIC", "L2", "DONE", 2),
    ("Mayor birthplace, river town", "MULTI_HOP", "L2", "DONE", 2),
    ("Taxi booking now", "OUT_OF_SCOPE", "L2", "ABSTAIN", 1)])
def test_one_query_per_route(pipe, q, route, tier, end, calls):
    p, _ = pipe
    r = p.answer(q)
    t = r["_trace"]
    assert (r["route"], r["routing_tier"], t.state, r["totals"]["llm_calls"]) == (route, tier, end, calls)
    assert r["abstained"] == (end == "ABSTAIN")
    assert ("RETRIEVING" in [s["state"] for s in t.states]) == (route not in ("CHITCHAT", "OUT_OF_SCOPE"))
    assert r["pipeline"] == "apex_m6" and r["trace_path"]


def test_repeated_question_is_served_from_the_answer_cache(pipe):
    p, fake = pipe
    a = p.answer("What is the capital of Freedonia?")
    n = len(fake.calls)
    b = p.answer("what is the capital of freedonia")
    assert (b["route"], b["totals"]["llm_calls"], len(fake.calls)) == ("CACHED", 0, n)
    assert b["answer"] == a["answer"] and b["citations"] == a["citations"] and b["trace_id"] != a["trace_id"]
