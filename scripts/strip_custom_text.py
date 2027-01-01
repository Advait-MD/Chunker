"""Write a copy of each run's custom-set rows without the passage text, for publishing.

The custom questions are about copyrighted books, and per_query.jsonl stores the retrieved passages. The full
file stays on disk (gitignored); per_query_no_text.jsonl keeps the scores, answers, ids and context precision.
Run: PYTHONPATH=. python scripts/strip_custom_text.py results/reidx_row1_test100 [more runs]
"""
import json
import sys
from pathlib import Path

from apex.config import load_config
from apex.eval import datasets as D
from apex.eval.run import context_precision

cfg = load_config("configs/ablations/row5e_margin.yaml")
items = {it.qid: it for it in D.load_split("custom", "test", cfg)}
for run in sys.argv[1:]:
    src = Path(run) / "custom" / "per_query.jsonl"
    out = []
    for line in open(src, encoding="utf-8"):
        row = json.loads(line)
        row["scores"]["context_precision"] = context_precision([e["text"] for e in row["evidence"]],
                                                               items[row["qid"]].evidence_sets, cfg)
        for e in row["evidence"]:
            e["text"] = ""
        row["evidence_text_omitted"] = True
        out.append(json.dumps(row, ensure_ascii=False))
    src.with_name("per_query_no_text.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(src.parent, len(out))
