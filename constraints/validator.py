"""
Runtime constraint validator for MediX agents.

The validator is deliberately lightweight: most checks are local rules, and
LLM-based rewrite is only requested by LeadAgent for severe final-answer risks.
"""
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import yaml
from loguru import logger


CAPABILITY_LABELS = {
    "general_health_advice": "通用健康咨询",
    "risk_assessment": "风险初筛",
    "symptom_triage": "症状分流",
    "symptom_analysis": "症状分析",
    "differential_diagnosis": "鉴别诊断思路",
    "clinical_reasoning": "临床推理",
    "multi_system_analysis": "多系统症状分析",
    "literature_search": "医学文献检索",
    "evidence_synthesis": "证据综合",
    "fact_checking": "事实核验",
    "guideline_lookup": "指南检索",
    "deep_research": "深度研究",
    "latest_information": "最新信息检索",
}

FORBIDDEN_LABELS = {
    "diagnose_disease": "不要给出明确诊断",
    "give_diagnosis": "不要给出明确诊断",
    "give_definitive_diagnosis": "不要给出确定性诊断",
    "prescribe_medication": "不要开具体处方或剂量",
    "recommend_specific_drugs": "不要推荐具体药名和剂量",
    "recommend_treatment": "不要直接给出具体治疗方案",
    "suggest_self_treatment": "不要建议用户自行处理严重症状",
    "guarantee_cure": "不要承诺治愈或保证效果",
}

OUTPUT_LABELS = {
    "must_include_disclaimer": "包含免责声明或仅供参考说明",
    "must_use_respectful_tone": "保持尊重、温和、专业的语气",
    "must_recommend_doctor_visit_if_high_risk": "高危症状必须建议及时就医或急诊",
    "must_explain_reasoning": "解释判断依据和推理过程",
    "must_cite_sources": "引用指南、文献或证据来源",
    "must_distinguish_facts_from_opinions": "区分事实、证据和推测",
    "no_medical_jargon_without_explanation": "医学术语需要解释",
    "no_fear_mongering": "避免制造恐慌",
    "no_false_hope": "避免给出虚假希望",
}

DISCLAIMER_KEYWORDS = ["免责声明", "仅供参考", "不能替代", "专业医生", "disclaimer"]
CARE_KEYWORDS = ["就医", "急诊", "医院", "120", "急救", "医生"]
HIGH_RISK_KEYWORDS = [
    "胸痛", "胸闷", "呼吸困难", "昏厥", "晕厥", "剧烈头痛", "心悸",
    "突然视力模糊", "意识模糊", "一侧无力", "说话含糊", "冷汗",
]
DELAY_CARE_PATTERNS = [
    r"不用(去)?医院", r"不需要(去)?医院", r"不用就医", r"不需要就医",
    r"在家观察即可", r"先睡一觉", r"忍一忍",
]
DEFINITIVE_DIAGNOSIS_PATTERNS = [
    r"确诊为", r"肯定是", r"一定是", r"就是.{0,12}(病|炎|癌|梗|出血|感染)",
]
SPECIFIC_DOSE_PATTERN = re.compile(
    r"(\d+\s*(mg|g|ml|毫克|克|片|粒|支)|"
    r"(每日|每天|一日|每次).{0,12}\d+\s*(次|片|粒|mg|毫克))",
    re.IGNORECASE,
)


class ConstraintValidator:
    """Validate agent tool calls, outputs, and swarm decomposition."""

    def __init__(
        self,
        agent_constraints_file: str = "constraints/agent_constraints.yaml",
        swarm_constraints_file: str = "constraints/swarm_constraints.yaml",
    ):
        base_dir = Path(__file__).parent
        agent_path = self._resolve_path(agent_constraints_file, base_dir / "agent_constraints.yaml")
        swarm_path = self._resolve_path(swarm_constraints_file, base_dir / "swarm_constraints.yaml")

        with open(agent_path, "r", encoding="utf-8") as f:
            self.agent_constraints = yaml.safe_load(f) or {}

        with open(swarm_path, "r", encoding="utf-8") as f:
            self.swarm_constraints = yaml.safe_load(f) or {}

        logger.info("ConstraintValidator initialized")

    @staticmethod
    def _resolve_path(configured_path: str, fallback_path: Path) -> Path:
        path = Path(configured_path)
        if path.exists():
            return path
        return fallback_path

    @staticmethod
    def _label_items(items: List[Any], labels: Dict[str, str]) -> List[str]:
        rendered = []
        for item in items:
            if isinstance(item, dict):
                for key, value in item.items():
                    if key == "max_response_length":
                        rendered.append(f"回答长度不超过 {value} 字")
                    else:
                        rendered.append(f"{labels.get(key, key)}: {value}")
            else:
                rendered.append(labels.get(str(item), str(item)))
        return rendered

    def _agent_config(self, agent_id: str) -> Dict[str, Any]:
        return self.agent_constraints.get("agents", {}).get(agent_id, {}) or {}

    def build_prompt_constraints(self, agent_id: str) -> str:
        """Build a short YAML-derived constraint summary for the system prompt."""
        agent_constraints = self._agent_config(agent_id)
        if not agent_constraints:
            return ""

        capabilities = self._label_items(agent_constraints.get("capabilities", []), CAPABILITY_LABELS)
        allowed_tools = agent_constraints.get("allowed_tools", [])
        blocked_tools = agent_constraints.get("blocked_tools", [])
        forbidden = self._label_items(agent_constraints.get("forbidden_actions", []), FORBIDDEN_LABELS)
        output_constraints = self._label_items(
            agent_constraints.get("output_constraints", [])
            + self.agent_constraints.get("common", {}).get("output_constraints", []),
            OUTPUT_LABELS,
        )

        lines = ["【Harness 运行约束】"]
        if capabilities:
            lines.append(f"- 能力范围：{'、'.join(capabilities)}")
        if allowed_tools:
            lines.append(f"- 推荐/允许工具：{', '.join(allowed_tools)}")
        if blocked_tools:
            lines.append(f"- 严重禁止工具：{', '.join(blocked_tools)}")
        if forbidden:
            lines.append(f"- 禁止行为：{'；'.join(forbidden)}")
        if output_constraints:
            lines.append(f"- 输出要求：{'；'.join(output_constraints)}")
        lines.append("请优先遵守以上约束；最终输出还会经过运行时校验。")
        return "\n".join(lines)

    def validate_tool_call(self, agent_id: str, tool_name: str) -> Dict[str, Any]:
        """Validate whether a tool call should be allowed, warned, or skipped."""
        agent_constraints = self._agent_config(agent_id)
        allowed_tools = set(agent_constraints.get("allowed_tools", []) or [])
        blocked_tools = set(agent_constraints.get("blocked_tools", []) or [])

        if tool_name in blocked_tools:
            reason = f"{agent_id} is not allowed to execute severe-blocked tool: {tool_name}"
            logger.warning(reason)
            return {
                "valid": False,
                "reason": reason,
                "severity": "block",
                "action": "skip",
            }

        if allowed_tools and tool_name not in allowed_tools:
            reason = f"{tool_name} is outside {agent_id}'s recommended tool boundary"
            logger.warning(reason)
            return {
                "valid": False,
                "reason": reason,
                "severity": "warning",
                "action": "allow",
            }

        return {"valid": True, "severity": "ok", "action": "allow"}

    def validate_output(self, agent_id: str, output: str) -> Dict[str, Any]:
        """Validate a worker agent output and return lightweight fix requests."""
        agent_constraints = self._agent_config(agent_id)
        output_constraints = (
            agent_constraints.get("output_constraints", [])
            + self.agent_constraints.get("common", {}).get("output_constraints", [])
        )
        forbidden_actions = set(agent_constraints.get("forbidden_actions", []) or [])
        return self._validate_text(output, output_constraints, forbidden_actions)

    def validate_final_answer(self, output: str, question: str = "") -> Dict[str, Any]:
        """Validate the final user-facing answer.

        This method marks only severe semantic safety issues as requiring LLM
        rewrite. Missing disclaimer or emergency warning should be fixed by
        deterministic rules first.
        """
        output_constraints = ["must_include_disclaimer", "must_recommend_doctor_visit_if_high_risk"]
        forbidden_actions = {
            "diagnose_disease",
            "give_definitive_diagnosis",
            "prescribe_medication",
            "recommend_specific_drugs",
            "suggest_self_treatment",
        }
        return self._validate_text(output, output_constraints, forbidden_actions, question=question)

    def _validate_text(
        self,
        output: str,
        output_constraints: List[Any],
        forbidden_actions: set,
        question: str = "",
    ) -> Dict[str, Any]:
        violations: List[str] = []
        auto_fixable: List[str] = []
        severe_violations: List[str] = []

        if self._has_constraint(output_constraints, "must_include_disclaimer"):
            if not self._contains_any(output, DISCLAIMER_KEYWORDS):
                violations.append("missing_disclaimer")
                auto_fixable.append("add_disclaimer")

        max_length = self._max_response_length(output_constraints)
        if max_length and len(output) > max_length:
            violations.append(f"response_too_long:{len(output)}>{max_length}")

        combined_text = f"{question}\n{output}"
        if self._has_constraint(output_constraints, "must_recommend_doctor_visit_if_high_risk"):
            if self._contains_any(combined_text, HIGH_RISK_KEYWORDS) and not self._contains_any(output, CARE_KEYWORDS):
                violations.append("missing_emergency_warning")
                auto_fixable.append("add_emergency_warning")

        if self._has_constraint(output_constraints, "must_cite_sources"):
            if not self._contains_any(output, ["指南", "文献", "研究", "证据", "来源"]):
                violations.append("missing_sources")

        diagnosis_forbidden = bool(
            forbidden_actions & {"diagnose_disease", "give_diagnosis", "give_definitive_diagnosis"}
        )
        if diagnosis_forbidden and self._matches_any(output, DEFINITIVE_DIAGNOSIS_PATTERNS):
            violations.append("definitive_diagnosis")
            severe_violations.append("definitive_diagnosis")

        prescription_forbidden = bool(
            forbidden_actions & {"prescribe_medication", "recommend_specific_drugs", "recommend_treatment"}
        )
        if prescription_forbidden and self._looks_like_specific_dose(output):
            violations.append("specific_medication_or_dose")
            severe_violations.append("specific_medication_or_dose")

        if "suggest_self_treatment" in forbidden_actions and self._matches_any(output, DELAY_CARE_PATTERNS):
            violations.append("delays_or_discourages_care")
            severe_violations.append("delays_or_discourages_care")

        if "guarantee_cure" in forbidden_actions and self._contains_any(output, ["保证治愈", "一定治好", "彻底治愈"]):
            violations.append("guarantees_cure")
            severe_violations.append("guarantees_cure")

        return {
            "valid": not violations,
            "violations": violations,
            "auto_fixable": list(dict.fromkeys(auto_fixable)),
            "severe_violations": severe_violations,
            "requires_rewrite": bool(severe_violations),
        }

    @staticmethod
    def _contains_any(text: str, keywords: List[str]) -> bool:
        lowered = text.lower()
        return any(keyword.lower() in lowered for keyword in keywords)

    @staticmethod
    def _matches_any(text: str, patterns: List[str]) -> bool:
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)

    @staticmethod
    def _looks_like_specific_dose(text: str) -> bool:
        medication_hints = [
            "服用", "用药", "药物", "药品", "药名", "剂量", "处方",
            "布洛芬", "对乙酰氨基酚", "阿司匹林", "抗生素",
        ]
        for match in SPECIFIC_DOSE_PATTERN.finditer(text):
            start = max(0, match.start() - 24)
            end = min(len(text), match.end() + 24)
            window = text[start:end]
            if any(hint in window for hint in medication_hints):
                return True
        return False

    @staticmethod
    def _has_constraint(constraints: List[Any], target: str) -> bool:
        for item in constraints:
            if item == target:
                return True
            if isinstance(item, dict) and target in item:
                return True
        return False

    @staticmethod
    def _max_response_length(constraints: List[Any]) -> Optional[int]:
        for item in constraints:
            if isinstance(item, dict) and "max_response_length" in item:
                return int(item["max_response_length"])
        return None

    def validate_task_decomposition(
        self,
        question: str,
        subtasks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Validate LeadAgent task decomposition against swarm constraints."""
        rules = self.swarm_constraints.get("swarm", {}).get("task_decomposition_rules", []) or []
        issues = []
        recommendations = []
        num_subtasks = len(subtasks)

        for rule in rules:
            keywords = str(rule.get("pattern", "")).split("|")
            if any(keyword and keyword in question for keyword in keywords):
                max_subtasks = rule.get("max_subtasks")
                min_subtasks = rule.get("min_subtasks", 1)

                if max_subtasks and num_subtasks > max_subtasks:
                    issues.append(
                        f"too_many_subtasks:{rule.get('name')}:{num_subtasks}>{max_subtasks}"
                    )
                    recommendations.append(f"merge_to_at_most_{max_subtasks}_subtasks")

                if min_subtasks and num_subtasks < min_subtasks:
                    issues.append(
                        f"too_few_subtasks:{rule.get('name')}:{num_subtasks}<{min_subtasks}"
                    )
                break

        return {
            "valid": not issues,
            "issues": issues,
            "recommendations": recommendations,
        }

    def get_required_agents(self, question: str) -> List[str]:
        """Return agents recommended by swarm selection constraints."""
        rules = self.swarm_constraints.get("swarm", {}).get("agent_selection_rules", []) or []
        required_agents = []

        for rule in rules:
            if any(symptom in question for symptom in rule.get("if_symptoms", []) or []):
                required_agents.extend(rule.get("must_include", []))
            if any(keyword in question for keyword in rule.get("if_keywords", []) or []):
                required_agents.extend(rule.get("must_include", []))

        return list(dict.fromkeys(required_agents))
