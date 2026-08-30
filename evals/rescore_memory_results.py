"""Re-score saved memory outputs after annotation-only dataset updates.

This avoids re-calling the LLM when the generated answer has not changed and
only the expected MemoryGate label or rubric metadata has been corrected.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from evals.metrics import aggregate_boolean, latency_summary, load_jsonl, write_json
from evals.run_eval import render_markdown_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "evals" / "datasets" / "memory_eval.jsonl"


def _find_memory_suite(report: Dict[str, Any]) -> Dict[str, Any]:
    for suite in report.get("suites", []):
        if suite.get("suite") == "memory":
            return suite
    raise ValueError("Input report does not contain a memory suite")


def rescore(report: Dict[str, Any], dataset_path: Path) -> Dict[str, Any]:
    dataset = {case["id"]: case for case in load_jsonl(dataset_path)}
    suite = _find_memory_suite(report)
    latencies = []

    for result in suite.get("cases", []):
        case = dataset.get(result.get("id"))
        if not case:
            raise ValueError(f"Missing dataset case for {result.get('id')}")

        expected_scope = case.get("expected_scope")
        result["expected_memory_scope"] = expected_scope
        result["memory_gate_passed"] = result.get("actual_memory_scope") == expected_scope
        result["passed"] = all([
            result.get("memory_gate_passed"),
            result.get("context_fact_complete"),
            result.get("answer_requirement_passed"),
            result.get("contradiction_free"),
        ])
        latencies.extend(
            float(turn.get("latency_seconds", 0.0))
            for turn in result.get("turn_outputs", [])
        )

    cases = suite.get("cases", [])
    suite["summary"] = {
        "memory_pass": aggregate_boolean(cases, "passed"),
        "memory_gate_accuracy": aggregate_boolean(cases, "memory_gate_passed"),
        "context_fact_complete_rate": aggregate_boolean(cases, "context_fact_complete"),
        "context_fact_macro_recall": round(
            sum(float(item.get("context_fact_recall", 0.0)) for item in cases) / len(cases), 4
        ) if cases else 0.0,
        "answer_requirement_pass_rate": aggregate_boolean(cases, "answer_requirement_passed"),
        "contradiction_free_rate": aggregate_boolean(cases, "contradiction_free"),
        "latency": latency_summary(latencies),
    }
    report["generated_at"] = datetime.now().isoformat(timespec="seconds")
    report["rescore_note"] = "Re-scored saved model outputs after rubric-only dataset updates."
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    rescored = rescore(report, args.dataset)
    write_json(args.output_json, rescored)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown_report(rescored), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_md}")
    print(rescored["suites"][0]["summary"])


if __name__ == "__main__":
    main()
