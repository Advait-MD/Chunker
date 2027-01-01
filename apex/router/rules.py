"""L0 routing: a versioned table of regex rules, and an exact-match answer cache. No model calls.

Rules live in apex/router/rules/*.yaml, so a bad promotion is reverted by pointing `router.rules` at the
previous file. If rules for different intents match the same query, L0 abstains and the next tier decides.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from apex.config import resolve_path


def normalize_query(q: str) -> str:
    """Lowercase, unify quotes, collapse spaces, drop trailing punctuation."""
    q = q.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", q).strip().rstrip("?!. ").strip()


@dataclass(frozen=True)
class Rule:
    id: str
    intent: str
    pattern: str
    source: str = "seed"

    def matches(self, norm: str) -> bool:
        return re.search(self.pattern, norm) is not None


class RuleTable:
    def __init__(self, rules: List[Rule], version: Any = None):
        self.rules, self.version = rules, version

    @classmethod
    def load(cls, path: str) -> "RuleTable":
        d = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8"))
        rules = [Rule(r["id"], r["intent"], r["pattern"], r.get("source", "seed")) for r in d["rules"]]
        if len({r.id for r in rules}) != len(rules):
            raise ValueError(f"duplicate rule ids in {path}")
        for r in rules:
            re.compile(r.pattern)
        return cls(rules, d.get("version"))

    def match(self, query: str) -> Optional[Dict[str, Any]]:
        norm = normalize_query(query)
        hit = [r for r in self.rules if r.matches(norm)]
        if not hit or len({r.intent for r in hit}) > 1:
            return None
        return {"intent": hit[0].intent, "rules": [r.id for r in hit]}


class AnswerCache:
    """Normalised query + document filter + config hash → a finished answer. Off in evaluation runs."""

    def __init__(self, path: str, config_hash: str):
        p = Path(resolve_path(path))
        p.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(p), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.commit()
        self._lock = threading.Lock()
        self.config_hash = config_hash

    def _key(self, query: str, source: Optional[str], corpus: str) -> str:
        return json.dumps([normalize_query(query), source, corpus, self.config_hash])

    def get(self, query: str, source: Optional[str], corpus: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT value FROM answers WHERE key = ?", (self._key(query, source, corpus),)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, query: str, source: Optional[str], corpus: str, result: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)",
                               (self._key(query, source, corpus), json.dumps(result, ensure_ascii=False)))
            self._conn.commit()
