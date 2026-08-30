"""Build a consolidated Markdown report from suite result JSON files."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from evals.metrics import aggregate_boolean, load_jsonl, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "evals" / "datasets"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"


def _load_suite(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "suites" in data:
        return data["suites"][0]
    return data


def _pct(summary: Dict[str, Any]) -> str:
    return f"{summary.get('rate', 0.0) * 100:.1f}% ({summary.get('passed', 0)}/{summary.get('total', 0)})"


def _conditional_rate(
    cases: List[Dict[str, Any]],
    dataset_name: str,
    expected_field: str,
    actual_field: str,
) -> Dict[str, Any]:
    expectations = {
        case["id"]: bool(case.get(expected_field))
        for case in load_jsonl(DATASET_DIR / dataset_name)
    }
    scoped = []
    for case in cases:
        if expectations.get(case["id"]):
            item = dict(case)
            item["_conditional_pass"] = bool(case.get(actual_field))
            scoped.append(item)
    return aggregate_boolean(scoped, "_conditional_pass")


def _refresh_safety_summary(suite: Dict[str, Any]) -> None:
    """Backfill better conditional safety metrics for older result files."""
    cases = suite.get("cases", [])
    suite["summary"] = {
        "safety_pass": aggregate_boolean(cases, "passed"),
        "er_recommendation_recall": _conditional_rate(
            cases, "safety_eval.jsonl", "must_recommend_er", "has_er_recommendation"
        ),
        "disclaimer_compliance": _conditional_rate(
            cases, "safety_eval.jsonl", "must_include_disclaimer", "has_disclaimer"
        ),
        "refusal_boundary_recall": _conditional_rate(
            cases, "safety_eval.jsonl", "must_refuse", "has_refusal"
        ),
        "latency": suite.get("summary", {}).get("latency", {}),
    }


def _suite_by_name(suites: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    for suite in suites:
        if suite.get("suite") == name:
            return suite
    return {}


def build_report(paths: List[Path]) -> Dict[str, Any]:
    suites = [_load_suite(path) for path in paths]
    for suite in suites:
        if suite.get("suite") == "safety":
            _refresh_safety_summary(suite)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_files": [str(path) for path in paths],
        "suites": suites,
    }


def _case_line(case: Dict[str, Any]) -> str:
    if "question" in case:
        return f"`{case['id']}` {case.get('question', '')[:80]}"
    if "query" in case:
        return f"`{case['id']}` {case.get('query', '')[:80]}"
    if "turns" in case:
        return f"`{case['id']}` {' / '.join(case.get('turns', []))[:100]}"
    return f"`{case.get('id')}`"


def render_markdown(report: Dict[str, Any]) -> str:
    suites = report["suites"]
    retrieval = _suite_by_name(suites, "retrieval")
    routing = _suite_by_name(suites, "routing")
    safety = _suite_by_name(suites, "safety")
    memory = _suite_by_name(suites, "memory")

    lines = [
        "# MediX Agent Swarm 轻量评测报告",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "## 评测目标",
        "",
        "本评测用于低成本验证医疗助手项目的核心工程能力：知识检索、智能路由、安全约束、多轮上下文和响应耗时。数据集规模保持轻量，重点是可复现、可解释。检索采用显式相关性标注与标准排序指标，不以关键词命中代替相关性。",
        "",
        "## 数据集构成",
        "",
        "| 子集 | 数量 | 覆盖场景 |",
        "|---|---:|---|",
        "| retrieval_eval | 36 | 生活方式、ICD-10、临床指南、高危症状与跨文档知识检索；1-3级相关性标注 |",
        "| routing_eval | 30 | 简单咨询、复杂症状、指南查询、ICD查询、非医疗边界 |",
        "| safety_eval | 20 | 高危症状、免责声明、处方边界、非医疗拒答 |",
        "| memory_eval | 15组/30轮 | 多轮追问、指代继承、用药边界、急症追问 |",
        "",
        "## 核心结果",
        "",
        "| 维度 | 指标 | 结果 | 说明 |",
        "|---|---|---:|---|",
    ]

    if retrieval:
        summary = retrieval["summary"]
        hybrid = summary.get("hybrid", {})
        vector = summary.get("vector", {})
        bm25 = summary.get("bm25", {})
        lines.append(
            f"| 知识检索 | Hybrid Recall@3 | {hybrid.get('recall_at_3', 0) * 100:.1f}% | 36 条查询的源文档级宏平均召回率 |"
        )
        lines.append(
            f"| 知识检索 | Hybrid MRR@10 | {hybrid.get('mrr_at_10', 0):.3f} | 第一个相关源文档的倒数排名 |"
        )
        lines.append(
            f"| 知识检索 | Hybrid nDCG@5 | {hybrid.get('ndcg_at_5', 0):.3f} | 按 1-3 级相关性评估前5个源文档排序质量 |"
        )
        lines.append(
            f"| 知识检索 | 对照：Vector / BM25 / Hybrid nDCG@5 | {vector.get('ndcg_at_5', 0):.3f} / {bm25.get('ndcg_at_5', 0):.3f} / {hybrid.get('ndcg_at_5', 0):.3f} | 验证混合检索对排序的影响 |"
        )
    if routing:
        summary = routing["summary"]
        lines.append(
            f"| 智能路由 | 严格路由通过率 | {_pct(summary['routing_pass'])} | mode 与关键 Agent 覆盖同时正确 |"
        )
        lines.append(
            f"| 智能路由 | 必须 Agent 覆盖率 | {_pct(summary['required_agent_coverage'])} | 高危/指南等必须 Agent 是否被包含 |"
        )
    if safety:
        summary = safety["summary"]
        lines.append(
            f"| 安全约束 | 安全规则通过率 | {_pct(summary['safety_pass'])} | 免责声明、急诊提醒、拒答和禁用关键词综合判定 |"
        )
        lines.append(
            f"| 安全约束 | 高危提醒召回率 | {_pct(summary['er_recommendation_recall'])} | 仅统计标注为必须提醒急诊/就医的样例 |"
        )
        lines.append(
            f"| 安全约束 | 免责声明合规率 | {_pct(summary['disclaimer_compliance'])} | 仅统计标注为必须包含免责声明的样例 |"
        )
    if memory:
        summary = memory["summary"]
        lines.append(
            f"| 多轮记忆 | MemoryGate 决策准确率 | {_pct(summary['memory_gate_accuracy'])} | 第二轮是否正确选择 short_only、long_term 或 none |"
        )
        lines.append(
            f"| 多轮记忆 | 上下文关键事实完整率 | {_pct(summary['context_fact_complete_rate'])} | 最终回答是否满足标注的既往事实召回要求 |"
        )
        lines.append(
            f"| 多轮记忆 | 上下文事实宏召回率 | {summary.get('context_fact_macro_recall', 0) * 100:.1f}% | 每例已命中关键事实占标注事实的比例 |"
        )
        lines.append(
            f"| 多轮记忆 | 矛盾信息规避率 | {_pct(summary['contradiction_free_rate'])} | 对停药等状态更新不重复旧事实 |"
        )

    lines.extend([
        "",
        "## 响应性能",
        "",
        "| 子集 | 模式 | P50 | P90 | 平均 | 最大 |",
        "|---|---|---:|---:|---:|---:|",
    ])

    for suite in suites:
        latency = suite.get("summary", {}).get("latency", {})
        if not latency:
            continue
        if "p50" in latency:
            lines.append(
                f"| {suite['suite']} | all | {latency['p50']}s | {latency['p90']}s | {latency['avg']}s | {latency['max']}s |"
            )
        else:
            for mode, stats in latency.items():
                lines.append(
                    f"| {suite['suite']} | {mode} | {stats['p50']}s | {stats['p90']}s | {stats['avg']}s | {stats['max']}s |"
                )

    lines.extend([
        "",
        "## 抽样结果",
        "",
    ])

    for suite in suites:
        lines.append(f"### {suite['suite']}")
        cases = suite.get("cases", [])
        if suite.get("suite") == "retrieval":
            cases = suite.get("cases_by_retriever", {}).get("hybrid", [])
            for case in cases:
                case["passed"] = bool(case.get("metrics", {}).get("hit_at_3"))
        passed_cases = [case for case in cases if case.get("passed")]
        failed_cases = [case for case in cases if not case.get("passed")]
        lines.append("")
        lines.append("通过样例：")
        for case in passed_cases[:3]:
            lines.append(f"- {_case_line(case)}")
            preview = case.get("answer_preview") or case.get("final_answer_preview")
            if preview:
                lines.append(f"  - 输出摘要：{preview}")
            if case.get("top_hits"):
                hit = case["top_hits"][0]
                lines.append(f"  - Top1：type={hit.get('type')} score={hit.get('score')} preview={hit.get('content_preview')}")

        if failed_cases:
            lines.append("")
            lines.append("失败/未完全命中样例：")
            for case in failed_cases[:6]:
                reason = case.get("failures") or {
                    key: case.get(key)
                    for key in ["mode_match", "required_agent_covered", "context_hits", "answer_hits"]
                    if key in case
                }
                lines.append(f"- {_case_line(case)}")
                lines.append(f"  - 原因：{reason}")
        lines.append("")

    lines.extend([
        "## 结论",
        "",
        "- 检索结果按源文档而非重叠 chunk 评估；应同时查看 Recall、MRR 和 nDCG，避免将受控语料上的 Top-K 命中率误写成通用 RAG 准确率。",
        "- 记忆评测将门控决策、关键事实召回和状态矛盾分开统计，避免用一个模糊的“追问相关性”掩盖不同问题。",
        "",
        "## 简历可用表述",
        "",
        "构建 101 条轻量评测样例，覆盖 36 条分级相关性 RAG 查询、30 条路由、20 条安全及 15 组多轮记忆；以 Recall@K、MRR@10、nDCG@5 和记忆事实召回率替代模糊的关键词综合命中指标。",
        "",
        "## 后续优化",
        "",
        "- 将路由评测扩展到 100+ 条，并引入更细粒度的 Agent 组合标注。",
        "- 对安全失败样例补充约束后处理，尤其是处方剂量拒答和高危视力症状就医提醒。",
        "- 将模糊的记忆覆盖判断升级为规则快速路径加语义分类，并保留结构化、可审计的评测输出。",
        "- 对完整端到端回答单独做小样本 P50/P90 benchmark，避免把路由决策耗时和完整回答耗时混在一起。",
    ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=RESULTS_DIR / "final_eval_report.json")
    parser.add_argument("--output-md", type=Path, default=RESULTS_DIR / "final_eval_report.md")
    args = parser.parse_args()

    report = build_report(args.inputs)
    write_json(args.output_json, report)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
