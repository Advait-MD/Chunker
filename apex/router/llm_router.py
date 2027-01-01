"""L2 routing: one short JSON call to a small Ollama model. The last resort, used when L0 and L1 both miss."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from apex.llm import OllamaClient

PROMPT_DIR = Path(__file__).resolve().parents[1] / "generate" / "prompts"
INTENTS = ("CHITCHAT", "SINGLE_HOP", "THEMATIC", "MULTI_HOP", "OUT_OF_SCOPE")  # CACHED is decided by L0 only
SCHEMA = {"type": "object", "properties": {"intent": {"type": "string", "enum": list(INTENTS)}}, "required": ["intent"]}


class LLMRouter:
    def __init__(self, cfg: Dict[str, Any], client: OllamaClient):
        l2 = cfg["router"]["l2"]
        self.client = client
        self.model = l2.get("model") or cfg["models"]["router"]
        self.max_tokens, self.num_ctx = int(l2["max_tokens"]), int(l2["num_ctx"])
        self.system = (PROMPT_DIR / l2["prompt"]).read_text(encoding="utf-8")

    def classify(self, query: str) -> Dict[str, Any]:
        res = self.client.generate(f"Question: {query}\n\nIntent in JSON:", model=self.model, caller="router.l2",
                                   system=self.system, temperature=0.0, max_tokens=self.max_tokens,
                                   num_ctx=self.num_ctx, json_schema=SCHEMA, state="ROUTED")
        try:
            intent = res.json().get("intent")
        except ValueError:
            intent = None
        return {"intent": intent if intent in INTENTS else None, "latency_ms": res.latency_ms,
                "cache_hit": res.cache_hit, "server_ms": (res.raw.get("total_duration") or 0) / 1e6}
