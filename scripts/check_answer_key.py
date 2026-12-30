#!/usr/bin/env python3
"""Report which expected spans in the golden queries can be matched at all.

A strategy can only score a hit when some chunk of the protocol satisfies the
matching rule (section + quote fingerprint). When a golden quote is a
paraphrase, or its section name does not exist in the chunked document, no
chunk can satisfy it and every strategy scores a miss. This script lists those
spans so a miss in the scorecard can be told apart from a gap in the key.

Reads data/golden/, writes evals/answer_key_check.json. No network, no scoring
changes.

Usage:
    python scripts/check_answer_key.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.retrieval_eval import (  # noqa: E402
    _span_in_chunk,
    build_doc_chunks,
    get_golden_doc_ids,
    load_golden_queries,
)

OUTPUT = Path("evals") / "answer_key_check.json"


def check() -> dict:
    """Return {query_id: [bool per expected span]} plus totals."""
    queries: dict = {}
    for doc_id in get_golden_doc_ids():
        chunks = [chunk.to_dict() for chunk in build_doc_chunks(doc_id)]
        for query in load_golden_queries(doc_id):
            queries[query["id"]] = [
                any(_span_in_chunk(span, chunk) for chunk in chunks)
                for span in query["expected_spans"]
            ]
    flat = [ok for spans in queries.values() for ok in spans]
    return {
        "spans_total": len(flat),
        "spans_matchable": sum(flat),
        "queries_total": len(queries),
        "queries_matchable": sum(any(spans) for spans in queries.values()),
        "queries": queries,
    }


if __name__ == "__main__":
    report = check()
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{report['queries_matchable']} of {report['queries_total']} queries and "
        f"{report['spans_matchable']} of {report['spans_total']} spans can be matched"
    )
