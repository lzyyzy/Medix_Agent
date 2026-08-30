"""LeadAgent: decompose user questions and synthesize worker results."""
import asyncio
import json
import re
import uuid
from typing import Any, Dict, List, Optional

from loguru import logger

from core.llm_client import LLMClient
from .shared_context import SharedContext, SubTask

try:
    from constraints import ConstraintValidator
    from validation import AutoFixer

    LEAD_HARNESS_ENABLED = True
except ImportError:
    LEAD_HARNESS_ENABLED = False


class LeadAgent:
    """Lead Agent for routing/decomposition and final answer synthesis."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.agent_id = "lead_agent"
        self.llm_client = llm_client or LLMClient()
        self.validator = ConstraintValidator() if LEAD_HARNESS_ENABLED else None
        self.auto_fixer = AutoFixer() if LEAD_HARNESS_ENABLED else None

    def _get_system_prompt(self) -> str:
        return """你是医疗 Swarm 的 LeadAgent，负责分析用户问题并分配给合适的 Worker Agent。

可用 Worker Agent：
1. consultation_agent：健康咨询、常见疾病科普、生活方式建议、初步风险提示。
2. diagnostic_agent：复杂症状分析、风险评估、鉴别诊断思路、ICD-10 查询。
3. research_agent：临床指南、医学证据、文献和深度研究。

分配原则：
- 能用 1 个 Agent 解决的，不要分给 2 个。
- 常见健康咨询优先 consultation_agent。
- 多症状、持续加重、高危表现优先加入 diagnostic_agent。
- 问指南、循证证据、最新进展时加入 research_agent。
- 你只负责任务分配，不指定具体工具，Worker 会自己选择工具。

只输出 JSON，不要输出解释。格式：
{
  "subtasks": [
    {
      "description": "具体任务说明",
      "assigned_agent": "consultation_agent|diagnostic_agent|research_agent"
    }
  ]
}
"""

    async def assess_and_decompose(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"问题：{question}\n\n背景：{context or '无'}"},
        ]

        try:
            content = await self.llm_client.chat(messages)
            logger.debug(f"LeadAgent assessment: {content[:200]}...")

            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())

            return self._fallback_decomposition("无法解析 LLM 响应，默认使用 ConsultationAgent")
        except Exception as e:
            logger.error(f"LeadAgent assessment error: {e}")
            return {"subtasks": [], "reason": f"评估失败：{e}"}

    def _fallback_decomposition(self, reason: str) -> Dict[str, Any]:
        return {
            "subtasks": [{
                "type": "consultation_agent_task",
                "description": "回答用户问题，提供安全、简洁的医疗咨询建议。",
                "assigned_agent": "consultation_agent",
            }],
            "reason": reason,
        }

    def create_subtasks(
        self,
        decomposition_result: Dict[str, Any],
        shared_context: SharedContext,
    ) -> List[SubTask]:
        subtasks = []
        for data in decomposition_result.get("subtasks", []) or []:
            assigned_agent = data["assigned_agent"]
            inferred_type = data.get("type") or f"{assigned_agent}_task"
            subtask = SubTask(
                id=str(uuid.uuid4()),
                type=inferred_type,
                description=data["description"],
                assigned_agent=assigned_agent,
            )
            shared_context.add_subtask(subtask)
            subtasks.append(subtask)
            logger.info(f"Created SubTask: {subtask.type} (assigned to: {subtask.assigned_agent})")
        return subtasks

    async def wait_for_completion(
        self,
        shared_context: SharedContext,
        timeout: float = 30.0,
    ) -> bool:
        start_time = asyncio.get_event_loop().time()
        while True:
            if shared_context.is_all_subtasks_completed():
                logger.info("All subtasks completed")
                return True

            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed > timeout:
                logger.warning(f"Timeout waiting for subtasks ({timeout}s)")
                return False

            await asyncio.sleep(0.5)

    async def synthesize_results(
        self,
        question: str,
        shared_context: SharedContext,
        timeout_occurred: bool = False,
    ) -> str:
        all_contributions = shared_context.get_contributions()

        if not all_contributions:
            if timeout_occurred:
                return (
                    "抱歉，由于系统响应超时，未能在规定时间内完成分析。\n\n"
                    "【建议】请简化问题后重试；如果症状严重或紧急，请立即就医或拨打 120。"
                )
            return "抱歉，Swarm 未能提供有效分析结果。"

        contributions_text = []
        completed_agents = []
        for contrib in all_contributions:
            subtask = shared_context.get_subtask(contrib.subtask_id)
            contributions_text.append(
                f"**{contrib.agent_id}** ({subtask.type if subtask else 'unknown'}):\n"
                f"{contrib.result}"
            )
            completed_agents.append(contrib.agent_id)

        timeout_note = ""
        if timeout_occurred:
            all_subtasks = shared_context.task_decomposition.values()
            incomplete_tasks = [
                subtask.type for subtask in all_subtasks
                if subtask.status.value in ["pending", "claimed"]
            ]
            if incomplete_tasks:
                timeout_note = (
                    f"\n\n注意：以下模块未能在超时时间内完成：{', '.join(incomplete_tasks)}。"
                    f"请基于已完成的 {len(completed_agents)} 个 Agent 结果谨慎总结。"
                )

        memory_context = shared_context.memory_pool.get("memory_snapshot", {})
        memory_note = ""
        if memory_context:
            memory_note = f"\n\n会话记忆背景：\n{json.dumps(memory_context, ensure_ascii=False)}"

        synthesis_prompt = f"""你是医疗 Swarm 的 LeadAgent，负责整合多个专业 Agent 的分析结果。

用户问题：
{question}

Agent 贡献：
{chr(10).join(contributions_text)}
{timeout_note}
{memory_note}

任务：
整合以上信息，生成一个全面但简洁的最终答复。

要求：
1. 综合各 Agent 观点，不要机械堆叠。
2. 保持医疗建议谨慎，不要给出明确诊断或具体处方剂量。
3. 如果出现胸痛、呼吸困难、意识异常、突然神经功能缺损等高危情况，明确建议及时就医或急诊。
4. 给出核心建议。
5. 包含免责声明。
6. 如果有模块超时，说明答案基于部分结果。

输出格式建议：
【综合判断】
...

【核心建议】
1. ...
2. ...

【免责声明】
...
"""

        try:
            response = await self.llm_client.chat([
                {"role": "user", "content": synthesis_prompt}
            ])
            return await self._apply_final_harness(question, response)
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            return f"汇总结果时出错：{e}"

    async def _apply_final_harness(self, question: str, answer: str) -> str:
        """Apply deterministic final fixes, then one optional safety rewrite."""
        if not (self.validator and answer):
            return answer

        validation = self.validator.validate_final_answer(answer, question=question)
        fixed_answer = answer

        if not validation.get("valid"):
            logger.warning(f"LeadAgent final answer violations: {validation.get('violations')}")

        if self.auto_fixer and validation.get("auto_fixable"):
            fixed_answer = self.auto_fixer.fix_output(
                fixed_answer,
                validation.get("auto_fixable", []),
            )

        if not validation.get("requires_rewrite"):
            return fixed_answer

        # Last-resort safety rewrite: one call only, no retry loop here.
        return await self._rewrite_final_answer_once(question, fixed_answer, validation)

    async def _rewrite_final_answer_once(
        self,
        question: str,
        answer: str,
        validation: Dict[str, Any],
    ) -> str:
        """Rewrite severe final-answer violations at most once."""
        violations = ", ".join(validation.get("severe_violations", []))
        logger.warning(f"LeadAgent invoking one-time safety rewrite: {violations}")

        rewrite_prompt = f"""你是医疗助手最终答案的安全审校器。请只做必要的安全改写，不要扩写。

用户问题：
{question}

需要处理的高风险问题：
{violations}

原最终答案：
{answer}

改写要求：
1. 保留原答案中有用且安全的信息。
2. 删除或改写明确诊断、具体药物剂量、延误急救、自行处理严重症状等高风险表达。
3. 不新增没有依据的医学事实。
4. 保持简洁，使用中文。
5. 保留或补充免责声明。

请直接输出修正后的最终答案，不要解释你的修改过程。"""

        try:
            rewritten = await self.llm_client.chat(
                [{"role": "user", "content": rewrite_prompt}],
                temperature=0.2,
                max_tokens=1200,
            )
            if not rewritten or len(rewritten.strip()) < 20:
                logger.warning("Safety rewrite returned empty/too-short content; using deterministic fixed answer")
                return answer
            return rewritten
        except Exception as e:
            logger.error(f"Safety rewrite failed; using deterministic fixed answer: {e}")
            return answer
