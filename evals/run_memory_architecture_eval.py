"""Evaluate rolling-summary compression and MemoryGate retrieval policy."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import LLMClient
from memory import ConversationCompactor, MemoryGate, ShortTermMemory


DATASET = ROOT / "evals" / "datasets" / "memory_architecture_eval.jsonl"
RESULT_DIR = ROOT / "evals" / "results"
RESULT_STEM = "memory_architecture_eval_v2"
EVAL_MESSAGE_THRESHOLD = 10
EVAL_RECENT_TURNS = 2
DEFAULT_SUMMARY_MAX_CHARS = 1800


class OfflineSummaryLLM:
    """Deterministic lifecycle double; live mode is required for quality claims."""

    def __init__(self):
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        text = messages[-1]["content"]
        known_facts = (
            "高血压", "无药物过敏", "氨氯地平5mg", "2型糖尿病",
            "青霉素过敏", "长期服用二甲双胍", "停用二甲双胍", "哮喘",
            "没有食物过敏", "沙丁胺醇", "怀孕12周",
        )
        found = [fact for fact in known_facts if fact in text]
        if "停用二甲双胍" in found:
            found = [fact for fact in found if fact != "长期服用二甲双胍"]
        return json.dumps({
            "patient_reported_facts": found,
            "confirmed_conditions": [
                fact for fact in found if fact in ("高血压", "2型糖尿病", "哮喘")
            ],
            "current_symptoms": [],
            "important_negatives": [
                fact for fact in found if "无" in fact or "没有" in fact
            ],
            "medications": [
                fact for fact in found
                if any(name in fact for name in ("氨氯地平", "二甲双胍", "沙丁胺醇"))
            ],
            "allergies": [fact for fact in found if "过敏" in fact],
            "risk_signals": [],
            "advice_already_given": [],
            "unresolved_questions": [],
        }, ensure_ascii=False)


def load_cases():
    return [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _rate(passed, total):
    return {
        "passed": passed,
        "total": total,
        "rate": round(passed / total, 4) if total else 0.0,
    }


def _classification_metrics(results, positive_scope):
    true_positive = sum(
        item["expected_scope"] == positive_scope and item["actual_scope"] == positive_scope
        for item in results
    )
    false_positive = sum(
        item["expected_scope"] != positive_scope and item["actual_scope"] == positive_scope
        for item in results
    )
    false_negative = sum(
        item["expected_scope"] == positive_scope and item["actual_scope"] != positive_scope
        for item in results
    )
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def run_gate_eval(cases):
    gate = MemoryGate()
    results = []
    for case in (item for item in cases if item["type"] == "gate"):
        decision = gate.decide(
            case["question"],
            case.get("recent_history", []),
            case.get("rolling_summary"),
        )
        results.append({
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_scope": case["expected_scope"],
            "actual_scope": decision.scope,
            "reason": decision.reason,
            "passed": decision.scope == case["expected_scope"],
        })

    total = len(results)
    correct = sum(item["passed"] for item in results)
    gated_calls = sum(item["actual_scope"] == "long_term" for item in results)
    required_calls = sum(item["expected_scope"] == "long_term" for item in results)
    short_cases = [item for item in results if item["expected_scope"] == "short_only"]
    urgent_cases = [item for item in results if item["category"].startswith("urgent")]
    return {
        "configuration": {
            "policy": "deterministic_rule_gate",
            "baseline": "always_search_long_term",
        },
        "summary": {
            "scope_accuracy": _rate(correct, total),
            "long_term_lookup": _classification_metrics(results, "long_term"),
            "always_search_calls": total,
            "gated_search_calls": gated_calls,
            "required_search_calls": required_calls,
            "remote_call_reduction": round(1 - gated_calls / total, 4) if total else 0.0,
            "short_coverage_duplicate_lookups_avoided": _rate(
                sum(item["actual_scope"] != "long_term" for item in short_cases),
                len(short_cases),
            ),
            "urgent_remote_lookups_avoided": _rate(
                sum(item["actual_scope"] != "long_term" for item in urgent_cases),
                len(urgent_cases),
            ),
        },
        "cases": results,
    }


def _message_chars(messages):
    return sum(len(str(item.get("content", ""))) for item in messages)


async def run_compaction_eval(cases, live, summary_max_chars):
    llm = LLMClient() if live else OfflineSummaryLLM()
    memory = ShortTermMemory(storage_type="memory")
    results = []
    total_summary_calls = 0

    for case in (item for item in cases if item["type"] == "compaction"):
        session_id = f"eval-memory-{case['id']}-{uuid.uuid4()}"
        memory.clear_session(session_id)
        compactor = ConversationCompactor(
            llm_client=llm,
            message_threshold=EVAL_MESSAGE_THRESHOLD,
            char_threshold=999999,
            recent_turns=EVAL_RECENT_TURNS,
            summary_max_chars=summary_max_chars,
        )
        facts_by_turn = {item["turn"]: item["text"] for item in case["facts"]}
        started = time.perf_counter()
        compaction_calls = 0
        for turn in range(1, case["turn_count"] + 1):
            user_text = facts_by_turn.get(
                turn,
                f"第{turn}轮补充：今天没有新增症状，早晚饮食、睡眠时长、日常活动和精神状态都与前一天基本一致。"
                "我按此前建议继续记录身体变化，也没有自行增加药物、减少药量或尝试新的治疗方式；"
                "如果后续出现明显不适、指标波动或者新的伴随症状，我会再补充具体发生时间、持续时长和诱因。",
            )
            memory.add_turn(
                session_id,
                user_text,
                f"已记录第{turn}轮信息。本轮内容没有形成新的诊断结论，也没有改变此前已经记录的疾病、"
                "过敏和用药状态。请继续保持观察；如果出现胸痛、呼吸困难、意识改变等高危表现，"
                "应及时就医，而不是等待下一轮线上咨询。",
            )
            compact_result = await compactor.compact_if_needed(memory, session_id)
            if compact_result.get("compacted"):
                compaction_calls += 1

        elapsed = time.perf_counter() - started
        snapshot = memory.get_memory_snapshot(
            session_id,
            recent_turns=EVAL_RECENT_TURNS,
        )
        summary_text = json.dumps(snapshot["rolling_summary"], ensure_ascii=False)
        all_messages = memory.get_all_messages(session_id, include_archived=True)
        active_messages = memory.get_all_messages(session_id)
        expected = case["expected_keywords"]
        hits = [keyword for keyword in expected if keyword in summary_text]
        forbidden_hits = [
            keyword for keyword in case.get("forbidden_keywords", [])
            if keyword in summary_text
        ]
        raw_chars = _message_chars(all_messages)
        compacted_context_chars = len(summary_text) + _message_chars(active_messages)
        reduction = 1 - compacted_context_chars / raw_chars if raw_chars else 0.0
        lifecycle_passed = (
            len(all_messages) == case["turn_count"] * 2
            and len(active_messages) == EVAL_RECENT_TURNS * 2
            and snapshot["summary_version"] == case["expected_summary_version"]
        )
        fact_recall = len(hits) / len(expected) if expected else 1.0
        passed = fact_recall == 1.0 and not forbidden_hits and lifecycle_passed
        total_summary_calls += compaction_calls
        results.append({
            "id": case["id"],
            "category": case["category"],
            "turn_count": case["turn_count"],
            "message_count": len(all_messages),
            "active_messages": len(active_messages),
            "archived_messages": len(all_messages) - len(active_messages),
            "summary_version": snapshot["summary_version"],
            "summary_calls": compaction_calls,
            "expected_keywords": expected,
            "keyword_hits": hits,
            "forbidden_keyword_hits": forbidden_hits,
            "fact_recall": round(fact_recall, 4),
            "raw_context_chars": raw_chars,
            "compacted_context_chars": compacted_context_chars,
            "context_char_reduction": round(reduction, 4),
            "lifecycle_passed": lifecycle_passed,
            "passed": passed,
            "latency_seconds": round(elapsed, 3),
        })

    expected_facts = sum(len(item["expected_keywords"]) for item in results)
    retained_facts = sum(len(item["keyword_hits"]) for item in results)
    average_reduction = (
        sum(item["context_char_reduction"] for item in results) / len(results)
        if results else 0.0
    )
    return {
        "configuration": {
            "message_threshold": EVAL_MESSAGE_THRESHOLD,
            "recent_turns_retained": EVAL_RECENT_TURNS,
            "summary_max_chars": summary_max_chars,
            "mode": "live_llm" if live else "offline_structure",
        },
        "summary": {
            "case_pass_rate": _rate(sum(item["passed"] for item in results), len(results)),
            "archived_fact_micro_recall": round(retained_facts / expected_facts, 4) if expected_facts else 0.0,
            "state_conflict_free_rate": _rate(
                sum(not item["forbidden_keyword_hits"] for item in results),
                len(results),
            ),
            "average_context_char_reduction": round(average_reduction, 4),
            "total_summary_calls": total_summary_calls,
            "total_latency_seconds": round(sum(item["latency_seconds"] for item in results), 3),
        },
        "cases": results,
    }


async def run(live=False, summary_max_chars=DEFAULT_SUMMARY_MAX_CHARS, output_suffix=""):
    cases = load_cases()
    report = {
        "generated_at": datetime.now().isoformat(),
        "evaluation_scope": "memory_architecture",
        "memory_gate": run_gate_eval(cases),
        "rolling_compaction": await run_compaction_eval(
            cases,
            live=live,
            summary_max_chars=summary_max_chars,
        ),
    }
    suffix = f"_{output_suffix}" if output_suffix else ""
    result_json = RESULT_DIR / f"{RESULT_STEM}{suffix}.json"
    result_md = RESULT_DIR / f"{RESULT_STEM}{suffix}.md"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    result_md.write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report):
    gate = report["memory_gate"]["summary"]
    compact = report["rolling_compaction"]["summary"]
    config = report["rolling_compaction"]["configuration"]
    lines = [
        "# Memory Architecture Evaluation V2",
        "",
        "## Evaluation design",
        "",
        "- Rolling summary is evaluated directly on archived-fact retention, state updates and context-size reduction; no answer-generation score is mixed in.",
        "- MemoryGate is compared with an always-search-long-term baseline and evaluated as a long-term lookup classifier.",
        f"- Compaction threshold is lowered to {config['message_threshold']} messages and summary budget set to {config['summary_max_chars']} characters for this lightweight evaluation; production configuration is unchanged.",
        "",
        "## MemoryGate results",
        "",
        f"- Scope accuracy: {gate['scope_accuracy']['rate']:.1%} ({gate['scope_accuracy']['passed']}/{gate['scope_accuracy']['total']})",
        f"- Long-term lookup precision / recall / F1: {gate['long_term_lookup']['precision']:.1%} / {gate['long_term_lookup']['recall']:.1%} / {gate['long_term_lookup']['f1']:.1%}",
        f"- Remote calls: {gate['gated_search_calls']} with gate vs {gate['always_search_calls']} with always-search baseline ({gate['remote_call_reduction']:.1%} reduction)",
        f"- Short-memory duplicate lookups avoided: {gate['short_coverage_duplicate_lookups_avoided']['passed']}/{gate['short_coverage_duplicate_lookups_avoided']['total']}",
        f"- Urgent remote lookups avoided: {gate['urgent_remote_lookups_avoided']['passed']}/{gate['urgent_remote_lookups_avoided']['total']}",
        "",
        "## Rolling summary results",
        "",
        f"- Mode: `{config['mode']}`",
        f"- Archived-fact micro recall: {compact['archived_fact_micro_recall']:.1%}",
        f"- State-conflict-free cases: {compact['state_conflict_free_rate']['passed']}/{compact['state_conflict_free_rate']['total']}",
        f"- Average context character reduction: {compact['average_context_char_reduction']:.1%}",
        f"- Summary calls / total latency: {compact['total_summary_calls']} / {compact['total_latency_seconds']:.3f}s",
        "",
        "| Case | Turns | Summary versions | Active / archived messages | Fact recall | Context reduction | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in report["rolling_compaction"]["cases"]:
        lines.append(
            f"| {case['id']} | {case['turn_count']} | {case['summary_version']} | "
            f"{case['active_messages']} / {case['archived_messages']} | "
            f"{case['fact_recall']:.1%} | {case['context_char_reduction']:.1%} | "
            f"{'PASS' if case['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Interpretation boundaries",
        "",
        "- The gate results measure policy selection and avoided remote calls, not Mem0 semantic retrieval quality.",
        "- Fact retention is keyword-audited on three controlled conversations. Live mode uses the configured LLM, but the set remains a lightweight engineering regression test.",
        "- Character reduction is a provider-independent context proxy, not an exact tokenizer-specific token count.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the configured LLM to evaluate rolling-summary quality.",
    )
    parser.add_argument(
        "--summary-max-chars",
        type=int,
        default=DEFAULT_SUMMARY_MAX_CHARS,
        help="Summary character budget used only for this evaluation run.",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Append a suffix to the generated result files for A/B comparisons.",
    )
    args = parser.parse_args()
    report = asyncio.run(run(
        live=args.live,
        summary_max_chars=args.summary_max_chars,
        output_suffix=args.output_suffix,
    ))
    print(json.dumps({
        "memory_gate": report["memory_gate"]["summary"],
        "rolling_compaction": report["rolling_compaction"]["summary"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
