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
    aggregate_ranking_metrics,
    load_jsonl,
    safety_check,
    score_ranked_retrieval_case,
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
    results_by_retriever: Dict[str, List[Dict[str, Any]]] = {
        "vector": [],
        "bm25": [],
        "hybrid": [],
    }

    for case in cases:
        retriever_hits = {
            "vector": kb.search(case["query"], top_k=30, filter_type=None),
            "bm25": kb.bm25_search(case["query"], top_k=30, filter_type=None),
            "hybrid": kb.hybrid_search(
                case["query"],
                top_k=30,
                filter_type=None,
                vector_top_k=30,
                bm25_top_k=30,
            ),
        }
        for retriever, hits in retriever_hits.items():
            results_by_retriever[retriever].append(
                score_ranked_retrieval_case(case, hits)
            )

    return {
        "suite": "retrieval",
        "evaluation_level": "source_document",
        "qrel_grades": {"3": "direct", "2": "supporting", "1": "partially_relevant"},
        "summary": {
            retriever: aggregate_ranking_metrics(results)
            for retriever, results in results_by_retriever.items()
        },
        "cases_by_retriever": results_by_retriever,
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
