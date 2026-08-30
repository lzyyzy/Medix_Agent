"""Measure long-conversation summary compression and Mem0 retrieval behavior."""
from __future__ import annotations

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
from memory import ConversationCompactor, LongTermMemory, ShortTermMemory


COMPACTION_DATASET = ROOT / "evals" / "datasets" / "memory_compression_long_eval.jsonl"
LONG_TERM_DATASET = ROOT / "evals" / "datasets" / "long_term_retrieval_eval.jsonl"
RESULT_JSON = ROOT / "evals" / "results" / "memory_effect_eval.json"
RESULT_MD = ROOT / "evals" / "results" / "memory_effect_eval.md"


def load_jsonl(path: Path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _rate(passed: int, total: int):
    return {
        "passed": passed,
        "total": total,
        "rate": round(passed / total, 4) if total else 0.0,
    }


def _message_chars(messages):
    return sum(len(str(message.get("content", ""))) for message in messages)


def _generic_user_turn(turn: int) -> str:
    return (
        f"第{turn}轮补充：今天的饮食、睡眠、活动和情绪总体平稳，没有新增明显不适。"
        "我会继续按此前建议记录症状出现时间、持续时长和可能诱因，也不会自行调整药物或剂量；"
        "如果出现胸痛、呼吸困难、意识改变或其他急性症状，会优先线下就医。"
    )


def _generic_assistant_turn(turn: int) -> str:
    return (
        f"已记录第{turn}轮信息。本轮不新增诊断结论，也不改变已记录的疾病、过敏、用药或检查结果。"
        "请继续观察并保留关键指标；如出现高危症状，应及时联系医疗机构。"
    )


def _fact_hit(summary_text: str, aliases):
    return any(alias in summary_text for alias in aliases)


async def run_summary_eval():
    llm = LLMClient()
    memory = ShortTermMemory(storage_type="memory")
    cases = load_jsonl(COMPACTION_DATASET)
    results = []
    summary_attempt_latencies = []

    for case in cases:
        session_id = f"eval-summary-{case['id']}-{uuid.uuid4()}"
        memory.clear_session(session_id)
        compactor = ConversationCompactor(
            llm_client=llm,
            message_threshold=30,
            char_threshold=999999,
            recent_turns=3,
            summary_max_chars=1800,
        )
        facts_by_turn = {fact["turn"]: fact["text"] for fact in case["facts"]}
        compaction_calls = 0
        compaction_attempts = 0
        compaction_failures = []
        started = time.perf_counter()
        for turn in range(1, case["turn_count"] + 1):
            memory.add_turn(
                session_id,
                facts_by_turn.get(turn, _generic_user_turn(turn)),
                _generic_assistant_turn(turn),
            )
            before = time.perf_counter()
            result = await compactor.compact_if_needed(memory, session_id)
            elapsed = time.perf_counter() - before
            if result.get("compacted") or result.get("reason") == "summary_failed":
                compaction_attempts += 1
                summary_attempt_latencies.append(elapsed)
            if result.get("compacted"):
                compaction_calls += 1
            elif result.get("reason") == "summary_failed":
                compaction_failures.append(str(result.get("error", "summary_failed")))

        snapshot = memory.get_memory_snapshot(session_id, recent_turns=3)
        summary_text = json.dumps(snapshot["rolling_summary"], ensure_ascii=False)
        full_history = memory.get_all_messages(session_id, include_archived=True)
        injected_context_chars = len(summary_text) + _message_chars(snapshot["recent_history"])
        full_history_chars = _message_chars(full_history)
        facts = case["facts"]
        retained = [fact["key"] for fact in facts if _fact_hit(summary_text, fact["aliases"])]
        missing = [fact["key"] for fact in facts if fact["key"] not in retained]
        forbidden_hits = [
            phrase for phrase in case.get("forbidden_phrases", []) if phrase in summary_text
        ]
        reduction = 1 - injected_context_chars / full_history_chars if full_history_chars else 0.0
        results.append({
            "id": case["id"],
            "turn_count": case["turn_count"],
            "summary_version": snapshot["summary_version"],
            "summary_calls": compaction_calls,
            "summary_attempts": compaction_attempts,
            "summary_failures": compaction_failures,
            "full_history_chars": full_history_chars,
            "injected_context_chars": injected_context_chars,
            "full_history_context_reduction": round(reduction, 4),
            "expected_fact_count": len(facts),
            "retained_facts": retained,
            "missing_facts": missing,
            "fact_recall": round(len(retained) / len(facts), 4),
            "forbidden_phrase_hits": forbidden_hits,
            "state_consistent": not forbidden_hits,
            "latency_seconds": round(time.perf_counter() - started, 3),
        })

    expected_facts = sum(item["expected_fact_count"] for item in results)
    retained_facts = sum(len(item["retained_facts"]) for item in results)
    successful_compactions = sum(item["summary_calls"] for item in results)
    compaction_attempts = sum(item["summary_attempts"] for item in results)
    return {
        "configuration": {
            "message_threshold": 30,
            "recent_turns_retained": 3,
            "summary_max_chars": 1800,
            "comparison": "full_history_vs_rolling_summary_plus_recent_turns",
        },
        "summary": {
            "archived_fact_micro_recall": round(retained_facts / expected_facts, 4),
            "case_average_fact_recall": round(
                sum(item["fact_recall"] for item in results) / len(results), 4
            ),
            "state_consistency": _rate(
                sum(item["state_consistent"] for item in results), len(results)
            ),
            "average_context_char_reduction": round(
                sum(item["full_history_context_reduction"] for item in results) / len(results), 4
            ),
            "compaction_success_rate": _rate(successful_compactions, compaction_attempts),
            "summary_call_count": successful_compactions,
            "summary_attempt_count": compaction_attempts,
            "summary_attempt_latency": {
                "avg": round(sum(summary_attempt_latencies) / len(summary_attempt_latencies), 3)
                if summary_attempt_latencies else 0.0,
                "max": round(max(summary_attempt_latencies), 3) if summary_attempt_latencies else 0.0,
            },
        },
        "cases": results,
    }


def _rank_of_expected(results, expected_session_ids):
    expected = set(expected_session_ids)
    if not expected:
        return None
    for rank, item in enumerate(results, 1):
        if (item.get("metadata") or {}).get("session_id") in expected:
            return rank
    return None


def _relevant_session_recall_at_3(results, expected_session_ids):
    expected = set(expected_session_ids)
    if not expected:
        return None
    retrieved = {
        (item.get("metadata") or {}).get("session_id")
        for item in results[:3]
    }
    return len(expected & retrieved) / len(expected)


async def run_long_term_eval(index_wait_seconds=12, reuse_user_id=None):
    dataset = load_jsonl(LONG_TERM_DATASET)
    records = [item for item in dataset if item["type"] == "record"]
    queries = [item for item in dataset if item["type"] == "query"]
    user_id = reuse_user_id or f"medix-eval-ltm-{uuid.uuid4()}"
    memory = LongTermMemory()
    if not memory.enabled:
        raise RuntimeError("Mem0 is unavailable; set MEM0_API_KEY before running this evaluation")

    stored = []
    if reuse_user_id:
        stored = [
            {
                "id": record["id"],
                "session_id": record["session_id"],
                "memory_id": "reused_existing_fixture",
                "attempts": 0,
                "submitted": True,
            }
            for record in records
        ]
    else:
        for record in records:
            memory_id = None
            attempts = 0
            for attempts in range(1, 3):
                memory_id = await memory.add_session_summary_async(
                    session_id=record["session_id"],
                    question="跨会话历史记录",
                    answer=record["content"],
                    user_id=user_id,
                    memory_type="evaluation_fixture",
                    metadata={"evaluation": "long_term_retrieval_v1", "record_id": record["id"]},
                )
                if memory_id:
                    break
                await asyncio.sleep(1)
            stored.append({
                "id": record["id"],
                "session_id": record["session_id"],
                "memory_id": memory_id,
                "attempts": attempts,
                "submitted": bool(memory_id),
            })

        # Mem0 accepts writes asynchronously. Querying immediately measures queue
        # timing rather than retrieval quality, so wait for the small fixture set.
        await asyncio.sleep(index_wait_seconds)

    results = []
    for query in queries:
        hits = []
        query_attempts = 0
        for query_attempts in range(1, 4):
            hits = await memory.search_similar_sessions_async(
                query=query["query"],
                limit=3,
                user_id=user_id,
                min_score=0.0,
            )
            if hits or query_attempts == 3 or query.get("is_negative"):
                break
            await asyncio.sleep(query_attempts)
        expected = query["expected_session_ids"]
        rank = _rank_of_expected(hits, expected)
        relevant_recall = _relevant_session_recall_at_3(hits, expected)
        is_negative = bool(query.get("is_negative"))
        passed = not hits if is_negative else rank is not None
        results.append({
            "id": query["id"],
            "query": query["query"],
            "expected_session_ids": expected,
            "is_negative": is_negative,
            "first_expected_rank": rank,
            "relevant_session_recall_at_3": relevant_recall,
            "passed": passed,
            "query_attempts": query_attempts,
            "retrieved_sessions": [
                {
                    "rank": index,
                    "session_id": (item.get("metadata") or {}).get("session_id"),
                    "score": item.get("score"),
                    "preview": str(item.get("content", ""))[:120],
                }
                for index, item in enumerate(hits, 1)
            ],
        })

    positive = [item for item in results if not item["is_negative"]]
    negative = [item for item in results if item["is_negative"]]
    submitted_sessions = {item["session_id"] for item in stored if item["submitted"]}
    seeded_positive = [
        item for item in positive
        if set(item["expected_session_ids"]).issubset(submitted_sessions)
    ]
    top1 = sum(item["first_expected_rank"] == 1 for item in positive)
    top3 = sum(item["first_expected_rank"] is not None for item in positive)
    mrr = sum(1 / item["first_expected_rank"] for item in positive if item["first_expected_rank"]) / len(positive)
    macro_recall = sum(item["relevant_session_recall_at_3"] for item in positive) / len(positive)
    negative_rejections = sum(not item["retrieved_sessions"] for item in negative)
    conditional_top3 = sum(item["first_expected_rank"] is not None for item in seeded_positive)
    return {
        "configuration": {
            "retriever": "Mem0 cloud",
            "top_k": 3,
            "evaluation_user_id": user_id,
            "records_written": len(stored),
            "index_wait_seconds": index_wait_seconds,
            "reused_existing_fixture": bool(reuse_user_id),
        },
        "summary": {
            "fixture_write_success_rate": _rate(
                sum(item["submitted"] for item in stored), len(stored)
            ),
            "positive_top1_hit_rate": _rate(top1, len(positive)),
            "positive_top3_hit_rate": _rate(top3, len(positive)),
            "positive_mrr_at_3": round(mrr, 4) if positive else 0.0,
            "positive_macro_recall_at_3": round(macro_recall, 4) if positive else 0.0,
            "seeded_positive_top3_hit_rate": _rate(conditional_top3, len(seeded_positive)),
            "negative_query_rejection_rate": _rate(negative_rejections, len(negative)),
            "end_to_end_lookup_accuracy": _rate(
                sum(item["passed"] for item in results), len(results)
            ),
        },
        "stored_records": stored,
        "cases": results,
    }


def render_markdown(report):
    compression = report["rolling_summary"]
    retrieval = report["long_term_retrieval"]
    c = compression["summary"]
    r = retrieval["summary"]
    lines = [
        "# Memory Effect Evaluation",
        "",
        "## Rolling Summary Compression",
        "",
        "- Comparison: full visible conversation history vs rolling summary plus the latest three turns.",
        f"- Archived-fact micro recall: {c['archived_fact_micro_recall']:.1%}",
        f"- Case-average fact recall: {c['case_average_fact_recall']:.1%}",
        f"- State consistency: {c['state_consistency']['passed']}/{c['state_consistency']['total']}",
        f"- Average full-history context character reduction: {c['average_context_char_reduction']:.1%}",
        f"- Compaction success: {c['compaction_success_rate']['passed']}/{c['compaction_success_rate']['total']}",
        f"- Summary-attempt latency: {c['summary_attempt_latency']['avg']:.3f}s average, {c['summary_attempt_latency']['max']:.3f}s max ({c['summary_attempt_count']} attempts)",
        "",
        "| Case | Turns | Full chars | Injected chars | Reduction | Fact recall | Missing facts |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for case in compression["cases"]:
        lines.append(
            f"| {case['id']} | {case['turn_count']} | {case['full_history_chars']} | "
            f"{case['injected_context_chars']} | {case['full_history_context_reduction']:.1%} | "
            f"{case['fact_recall']:.1%} | {', '.join(case['missing_facts']) or '-'} |"
        )
    lines.extend([
        "",
        "## Long-Term Retrieval",
        "",
        f"- Fixture write success: {r['fixture_write_success_rate']['passed']}/{r['fixture_write_success_rate']['total']}",
        f"- Positive-query Top-1 / Top-3 hit rate: {r['positive_top1_hit_rate']['rate']:.1%} / {r['positive_top3_hit_rate']['rate']:.1%}",
        f"- Positive-query relevant-session macro Recall@3: {r['positive_macro_recall_at_3']:.1%}",
        f"- Top-3 hit rate after successful fixture writes: {r['seeded_positive_top3_hit_rate']['rate']:.1%}",
        f"- Positive-query MRR@3: {r['positive_mrr_at_3']:.3f}",
        f"- Unsupported-history rejection rate: {r['negative_query_rejection_rate']['rate']:.1%}",
        f"- End-to-end lookup accuracy: {r['end_to_end_lookup_accuracy']['rate']:.1%}",
        "",
        "| Query | Expected session | First expected rank | Relevant Recall@3 | Result |",
        "|---|---|---:|---:|---:|",
    ])
    for case in retrieval["cases"]:
        expected = ", ".join(case["expected_session_ids"]) or "no matching history"
        rank = case["first_expected_rank"] or "-"
        recall = "-" if case["relevant_session_recall_at_3"] is None else f"{case['relevant_session_recall_at_3']:.1%}"
        lines.append(f"| {case['id']} | {expected} | {rank} | {recall} | {'PASS' if case['passed'] else 'FAIL'} |")
    lines.extend([
        "",
        "## Interpretation Boundaries",
        "",
        "- Compression reduction compares against injecting the entire visible history; it is not a tokenizer-specific token count.",
        "- Long-term retrieval uses a random, isolated Mem0 user. Negative-query rejection reveals that retrieval alone cannot verify unsupported personal facts; the answer layer still needs evidence and abstention checks.",
        "- The datasets are lightweight regression sets with intentionally difficult state-update and unsupported-history cases, not public medical benchmarks.",
    ])
    return "\n".join(lines) + "\n"


async def run(skip_summary=False, reuse_long_term_user_id=None):
    if skip_summary:
        if not RESULT_JSON.exists():
            raise RuntimeError("No prior summary evaluation report exists to reuse")
        report = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
        report["generated_at"] = datetime.now().isoformat()
    else:
        report = {
            "generated_at": datetime.now().isoformat(),
            "rolling_summary": await run_summary_eval(),
        }
    report["long_term_retrieval"] = await run_long_term_eval(
        reuse_user_id=reuse_long_term_user_id,
    )
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    RESULT_MD.write_text(render_markdown(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Reuse the latest rolling-summary result and only rerun long-term retrieval.",
    )
    parser.add_argument(
        "--reuse-long-term-user-id",
        default=None,
        help="Query an existing isolated evaluation user without writing new fixtures.",
    )
    args = parser.parse_args()
    report = asyncio.run(run(
        skip_summary=args.skip_summary,
        reuse_long_term_user_id=args.reuse_long_term_user_id,
    ))
    print(json.dumps({
        "rolling_summary": report["rolling_summary"]["summary"],
        "long_term_retrieval": report["long_term_retrieval"]["summary"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
