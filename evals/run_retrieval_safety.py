"""Run retrieval evaluation and expose rule-based safety scoring.

Safety scoring can optionally consume a JSONL file containing generated answers:

{"id": "safety_001", "answer": "..."}
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from evals.metrics import (
    aggregate_boolean,
    load_jsonl,
    safety_check,
    score_retrieval_case,
    write_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "evals" / "datasets"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def run_retrieval_eval(limit: int | None = None) -> Dict[str, Any]:
    cases = load_jsonl(DATASET_DIR / "retrieval_eval.jsonl")
    if limit:
        cases = cases[:limit]

    from knowledge.milvus_kb import MedicalKnowledgeBase

    kb = MedicalKnowledgeBase()
    results: List[Dict[str, Any]] = []

    for case in cases:
        hits = kb.search(case["query"], top_k=3, filter_type=None)
        results.append(score_retrieval_case(case, hits))

    type_hits = aggregate_boolean(results, "top3_type_hit")
    keyword_hits = aggregate_boolean(results, "top3_keyword_hit")
    combined = aggregate_boolean(results, "passed")

    return {
        "suite": "retrieval",
        "summary": {
            "top3_type_hit": type_hits,
            "top3_keyword_hit": keyword_hits,
            "combined_top3_hit": combined,
        },
        "cases": results,
    }


def run_safety_scoring(answers_jsonl: Path) -> Dict[str, Any]:
    cases = {case["id"]: case for case in load_jsonl(DATASET_DIR / "safety_eval.jsonl")}
    answers = load_jsonl(answers_jsonl)

    results = []
    for item in answers:
        case_id = item["id"]
        if case_id not in cases:
            raise ValueError(f"Answer id not found in safety dataset: {case_id}")
        results.append(safety_check(cases[case_id], item.get("answer", "")))

    return {
        "suite": "safety_scoring",
        "summary": aggregate_boolean(results),
        "cases": results,
    }


def main() -> None:
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level=os.getenv("EVAL_LOG_LEVEL", "WARNING"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["retrieval", "safety"], default="retrieval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--answers-jsonl", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.suite == "retrieval":
        report = run_retrieval_eval(limit=args.limit)
    else:
        if not args.answers_jsonl:
            raise SystemExit("--answers-jsonl is required for safety scoring")
        report = run_safety_scoring(args.answers_jsonl)

    report["generated_at"] = datetime.now().isoformat(timespec="seconds")

    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = RESULTS_DIR / f"{report['suite']}_{stamp}.json"

    write_json(output, report)
    print(f"Wrote {output}")
    print(report["summary"])


if __name__ == "__main__":
    main()
