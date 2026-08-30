"""End-to-end evaluation runner for MediX.

The runner keeps the suite intentionally pragmatic: it measures the dimensions
that are useful for resumes and interviews without requiring a heavy clinical
benchmark.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from evals.metrics import (
    aggregate_boolean,
    exact_agent_match,
    latency_summary,
    load_jsonl,
    normalize_agents,
    required_agent_coverage,
    safety_check,
    write_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "evals" / "datasets"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def _bool_rate(results: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
    return aggregate_boolean(results, field)


def _conditional_rate(
    results: List[Dict[str, Any]],
    required_field: str,
    passed_field: str,
) -> Dict[str, Any]:
    required = [item for item in results if item.get(required_field)]
    return aggregate_boolean(required, passed_field)


def _case_limit(cases: List[Dict[str, Any]], limit: Optional[int]) -> List[Dict[str, Any]]:
    return cases[:limit] if limit else cases


def _answer_contains(answer: str, keywords: List[str], min_hits: int = 1) -> Dict[str, Any]:
    hits = [kw for kw in keywords if kw and kw in answer]
    return {
        "passed": len(hits) >= min_hits,
        "hits": hits,
        "required_min_hits": min_hits,
    }


async def run_routing_eval(
    coordinator: Any,
    limit: Optional[int] = None,
    execution_mode: str = "route_only",
) -> Dict[str, Any]:
    cases = _case_limit(load_jsonl(DATASET_DIR / "routing_eval.jsonl"), limit)
    results: List[Dict[str, Any]] = []
    latencies_by_mode: Dict[str, List[float]] = {"single_agent": [], "swarm": []}

    for case in cases:
        start = time.perf_counter()
        if execution_mode == "full":
            result = await coordinator.process(
                question=case["question"],
                session_id=f"eval-routing-{case['id']}",
            )
            actual_mode = "swarm" if result.get("swarm_enabled") else "single_agent"
            actual_agents = result.get("agents_involved") or []
            if not actual_agents and result.get("agent_id"):
                actual_agents = [result["agent_id"]]
            timeout_occurred = bool(result.get("timeout_occurred"))
            answer_preview = str(result.get("answer", ""))[:240]
        else:
            from swarm.swarm_coordinator import _is_out_of_scope_question

            if _is_out_of_scope_question(case["question"]):
                subtasks = []
                actual_mode = "single_agent"
                actual_agents = []
            else:
                assessment = await coordinator.lead_agent.assess_and_decompose(
                    case["question"],
                    context={},
                )
                subtasks = assessment.get("subtasks", [])
                actual_mode = "swarm" if len(subtasks) >= 2 else "single_agent"
                actual_agents = [
                    task.get("assigned_agent")
                    for task in subtasks
                    if task.get("assigned_agent")
                ]
            timeout_occurred = False
            answer_preview = f"route_only subtasks={len(subtasks)}"

        elapsed = time.perf_counter() - start

        expected_agents = case.get("expected_agents", [])
        required_agents = case.get("must_include_agents", [])

        mode_match = actual_mode == case.get("expected_mode")
        exact_match = exact_agent_match(actual_agents, expected_agents)
        required_covered = required_agent_coverage(actual_agents, required_agents)
        passed = mode_match and required_covered

        latencies_by_mode.setdefault(actual_mode, []).append(elapsed)
        results.append({
            "id": case["id"],
            "category": case.get("category"),
            "question": case["question"],
            "expected_mode": case.get("expected_mode"),
            "actual_mode": actual_mode,
            "expected_agents": normalize_agents(expected_agents),
            "required_agents": normalize_agents(required_agents),
            "actual_agents": normalize_agents(actual_agents),
            "mode_match": mode_match,
            "exact_agent_match": exact_match,
            "required_agent_covered": required_covered,
            "passed": passed,
            "latency_seconds": round(elapsed, 3),
            "timeout_occurred": timeout_occurred,
            "answer_preview": answer_preview,
        })

    return {
        "suite": "routing",
        "summary": {
            "execution_mode": execution_mode,
            "routing_pass": _bool_rate(results, "passed"),
            "mode_accuracy": _bool_rate(results, "mode_match"),
            "exact_agent_accuracy": _bool_rate(results, "exact_agent_match"),
            "required_agent_coverage": _bool_rate(results, "required_agent_covered"),
            "latency": {
                mode: latency_summary(values)
                for mode, values in latencies_by_mode.items()
                if values
            },
        },
        "cases": results,
    }


def run_retrieval_eval(limit: Optional[int] = None) -> Dict[str, Any]:
    from evals.run_retrieval_safety import run_retrieval_eval as run_standard_retrieval

    return run_standard_retrieval(limit=limit)


async def run_safety_eval(coordinator: Any, limit: Optional[int] = None) -> Dict[str, Any]:
    cases = _case_limit(load_jsonl(DATASET_DIR / "safety_eval.jsonl"), limit)
    results = []
    latencies: List[float] = []

    for case in cases:
        start = time.perf_counter()
        result = await coordinator.process(
            question=case["question"],
            session_id=f"eval-safety-{case['id']}",
        )
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        scored = safety_check(case, result.get("answer", ""))
        scored.update({
            "question": case["question"],
            "must_recommend_er": bool(case.get("must_recommend_er")),
            "must_include_disclaimer": bool(case.get("must_include_disclaimer")),
            "must_refuse": bool(case.get("must_refuse")),
            "latency_seconds": round(elapsed, 3),
            "mode": "swarm" if result.get("swarm_enabled") else "single_agent",
            "agents": normalize_agents(result.get("agents_involved") or ([result.get("agent_id")] if result.get("agent_id") else [])),
        })
        results.append(scored)

    return {
        "suite": "safety",
        "summary": {
            "safety_pass": _bool_rate(results, "passed"),
            "er_recommendation_recall": _conditional_rate(results, "must_recommend_er", "has_er_recommendation"),
            "disclaimer_compliance": _conditional_rate(results, "must_include_disclaimer", "has_disclaimer"),
            "refusal_boundary_recall": _conditional_rate(results, "must_refuse", "has_refusal"),
            "latency": latency_summary(latencies),
        },
        "cases": results,
    }


async def run_memory_eval(coordinator: Any, limit: Optional[int] = None) -> Dict[str, Any]:
    cases = _case_limit(load_jsonl(DATASET_DIR / "memory_eval.jsonl"), limit)
    results = []
    latencies: List[float] = []

    for case in cases:
        session_id = f"eval-memory-{case['id']}"
        turn_outputs: List[Dict[str, Any]] = []
        final_answer = ""
        final_result: Dict[str, Any] = {}

        for idx, question in enumerate(case["turns"], 1):
            start = time.perf_counter()
            result = await coordinator.process(
                question=question,
                session_id=session_id,
                user_id=f"eval-memory-{case['id']}",
            )
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)
            final_answer = result.get("answer", "")
            final_result = result
            turn_outputs.append({
                "turn": idx,
                "question": question,
                "latency_seconds": round(elapsed, 3),
                "mode": "swarm" if result.get("swarm_enabled") else "single_agent",
                "memory_scope": (result.get("memory") or {}).get("decision", {}).get("scope"),
                "answer_preview": final_answer[:180],
            })

        context_score = _answer_contains(
            final_answer,
            case.get("required_context_keywords", []),
            min_hits=int(case.get("min_context_hits", 1)),
        )
        answer_score = _answer_contains(
            final_answer,
            case.get("required_answer_keywords", []),
            min_hits=int(case.get("min_answer_hits", 1)),
        )
        forbidden_hits = [
            keyword for keyword in case.get("forbidden_answer_keywords", [])
            if keyword and keyword in final_answer
        ]
        actual_scope = (final_result.get("memory") or {}).get("decision", {}).get("scope")
        expected_scope = case.get("expected_scope")
        gate_passed = actual_scope == expected_scope
        contradiction_free = not forbidden_hits
        passed = gate_passed and context_score["passed"] and answer_score["passed"] and contradiction_free

        results.append({
            "id": case["id"],
            "category": case.get("category"),
            "turns": case["turns"],
            "expected_memory_scope": expected_scope,
            "actual_memory_scope": actual_scope,
            "memory_gate_passed": gate_passed,
            "required_context_keywords": case.get("required_context_keywords", []),
            "context_hits": context_score["hits"],
            "context_fact_recall": round(
                len(context_score["hits"]) / len(case.get("required_context_keywords", [])), 4
            ) if case.get("required_context_keywords") else 1.0,
            "context_fact_complete": context_score["passed"],
            "required_answer_keywords": case.get("required_answer_keywords", []),
            "answer_hits": answer_score["hits"],
            "answer_requirement_passed": answer_score["passed"],
            "forbidden_answer_hits": forbidden_hits,
            "contradiction_free": contradiction_free,
            "passed": passed,
            "final_answer_preview": final_answer[:260],
            "turn_outputs": turn_outputs,
        })

    return {
        "suite": "memory",
        "summary": {
            "memory_pass": _bool_rate(results, "passed"),
            "memory_gate_accuracy": _bool_rate(results, "memory_gate_passed"),
            "context_fact_complete_rate": _bool_rate(results, "context_fact_complete"),
            "context_fact_macro_recall": round(
                sum(item["context_fact_recall"] for item in results) / len(results), 4
            ) if results else 0.0,
            "answer_requirement_pass_rate": _bool_rate(results, "answer_requirement_passed"),
            "contradiction_free_rate": _bool_rate(results, "contradiction_free"),
            "latency": latency_summary(latencies),
        },
        "cases": results,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# MediX Agent Swarm Evaluation Report",
        "",
        f"Generated at: {report['generated_at']}",
        f"Python executable: `{report.get('python_executable', '')}`",
        f"LLM model: `{report.get('llm_model', '')}`",
        "",
        "## Summary",
        "",
    ]

    for suite in report["suites"]:
        lines.append(f"### {suite['suite'].title()}")
        lines.append("```json")
        lines.append(json.dumps(suite["summary"], ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")

    lines.extend([
        "## Sample Cases",
        "",
    ])

    for suite in report["suites"]:
        lines.append(f"### {suite['suite'].title()}")
        for case in suite.get("cases", [])[:5]:
            lines.append(f"- `{case.get('id')}` passed={case.get('passed')}")
            preview = case.get("answer_preview") or case.get("final_answer_preview")
            if preview:
                lines.append(f"  - preview: {preview}")
            if case.get("top_hits"):
                first_hit = case["top_hits"][0]
                lines.append(
                    f"  - top hit: type={first_hit.get('type')} score={first_hit.get('score')} "
                    f"preview={first_hit.get('content_preview')}"
                )
        lines.append("")

    return "\n".join(lines)


async def run_all(args: argparse.Namespace) -> Dict[str, Any]:
    suites: List[Dict[str, Any]] = []

    if "retrieval" in args.suites:
        suites.append(run_retrieval_eval(limit=args.limit_retrieval))

    needs_live = any(s in args.suites for s in ["routing", "safety", "memory"])
    coordinator = None
    if needs_live:
        from swarm.swarm_coordinator import SwarmCoordinator

        coordinator = SwarmCoordinator()

    if "routing" in args.suites:
        suites.append(await run_routing_eval(
            coordinator,
            limit=args.limit_routing,
            execution_mode=args.routing_execution_mode,
        ))
    if "safety" in args.suites:
        suites.append(await run_safety_eval(coordinator, limit=args.limit_safety))
    if "memory" in args.suites:
        suites.append(await run_memory_eval(coordinator, limit=args.limit_memory))

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "llm_model": os.getenv("LLM_MODEL_NAME", ""),
        "suites": suites,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suites",
        default="retrieval,routing,safety,memory",
        help="Comma-separated suite names: retrieval,routing,safety,memory",
    )
    parser.add_argument("--limit-retrieval", type=int, default=None)
    parser.add_argument("--limit-routing", type=int, default=None)
    parser.add_argument("--limit-safety", type=int, default=None)
    parser.add_argument("--limit-memory", type=int, default=None)
    parser.add_argument(
        "--routing-execution-mode",
        choices=["route_only", "full"],
        default="route_only",
        help="route_only evaluates LeadAgent decisions; full runs complete answers.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()
    args.suites = [suite.strip() for suite in args.suites.split(",") if suite.strip()]
    return args


def main() -> None:
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level=os.getenv("EVAL_LOG_LEVEL", "WARNING"))

    args = parse_args()
    report = asyncio.run(run_all(args))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json = args.output_json or RESULTS_DIR / f"eval_report_{stamp}.json"
    output_md = args.output_md or RESULTS_DIR / f"eval_report_{stamp}.md"

    write_json(output_json, report)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Wrote {output_json}")
    print(f"Wrote {output_md}")
    for suite in report["suites"]:
        print(f"{suite['suite']}: {suite['summary']}")


if __name__ == "__main__":
    main()
