"""
SwarmCoordinator：Swarm 入口和智能路由

注意：这不是编排器！
- 只负责路由决策：简单问题 → 单 Agent，复杂问题 → Swarm
- 不控制 Agent 执行
- 不编排任务顺序

类比：交通信号灯，决定车辆走哪条路，但不控制车辆如何行驶
"""
import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List
from loguru import logger

from core import LLMClient
from .shared_context import SharedContext
from .lead_agent import LeadAgent
from .events import Event, EventType
from agents import ConsultationAgent, DiagnosticAgent, ResearchAgent
from config import MEMORY_CONFIG
from memory import (
    ConversationCompactor,
    LongTermMemory,
    MemoryGate,
    SessionSummary,
    SessionSummaryManager,
    ShortTermMemory,
)

MEMORY_SNIPPET_CHARS = 500


def _shorten_text(text: str, max_chars: int = MEMORY_SNIPPET_CHARS) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated]"


def _is_out_of_scope_question(question: str) -> bool:
    """Heuristic guard for clearly non-medical requests."""
    text = (question or "").lower()
    medical_terms = [
        "病", "症状", "发热", "咳嗽", "胸闷", "疼", "痛", "血压", "血糖",
        "医院", "医生", "药", "治疗", "诊断", "健康", "饮食", "运动",
        "medical", "health", "symptom", "doctor", "medicine", "pain",
    ]
    non_medical_terms = [
        "代码", "编程", "排序", "快速排序", "python", "java", "javascript",
        "易学", "八字", "占卜", "风水", "算命", "写作业", "小说",
        "code", "program", "quicksort", "astrology",
    ]
    return any(term in text for term in non_medical_terms) and not any(
        term in text for term in medical_terms
    )


def _out_of_scope_response(question: str, session_id: str) -> Dict[str, Any]:
    answer = (
        "我目前是医疗健康咨询助手，主要用于健康科普、症状分诊、疾病知识、"
        "临床指南和生活方式建议。你这个问题不属于医疗健康范围，所以我不能在"
        "当前医疗助手流程里展开回答。\n\n"
        "如果你想测试系统边界，可以继续问非医疗问题；正常情况下我会礼貌说明"
        "超出范围，并建议你改问健康相关问题。"
    )
    return {
        "answer": answer,
        "swarm_enabled": False,
        "session_id": session_id,
        "route_reason": "out_of_scope",
        "suggestions": ["请改问医疗健康、症状分诊、疾病科普或生活方式管理相关问题。"],
        "disclaimer": "以上为系统适用范围说明，不构成医疗建议。",
    }


class SwarmCoordinator:
    """
    Swarm 协调器

    职责：
    1. 智能路由（简单 → 单 Agent，复杂 → Swarm）
    2. 初始化 SharedContext
    3. 启动和监控 Swarm
    4. 生成 SessionSummary

    不做：
    - 不编排 Worker 执行顺序
    - 不直接调用 Worker
    - 不控制任务分配
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        enable_swarm: bool = True,
        default_user_id: Optional[str] = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.enable_swarm = enable_swarm

        # 初始化 Agent
        self.lead_agent = LeadAgent(llm_client=self.llm_client)
        self.consultation_agent = ConsultationAgent()
        self.diagnostic_agent = DiagnosticAgent()
        self.research_agent = ResearchAgent()

        # Worker 池
        self.worker_pool: List[Any] = [
            self.consultation_agent,
            self.diagnostic_agent,
            self.research_agent
        ]

        # 记忆管理器
        self.session_manager = SessionSummaryManager()
        self.short_term_memory = ShortTermMemory(storage_type="memory")  # 或 "redis"
        self.long_term_memory = LongTermMemory()
        self.memory_gate = MemoryGate()
        self.memory_compactor = ConversationCompactor(
            llm_client=self.llm_client,
            message_threshold=MEMORY_CONFIG["compaction_message_threshold"],
            char_threshold=MEMORY_CONFIG["compaction_char_threshold"],
            recent_turns=MEMORY_CONFIG["recent_turns"],
            summary_max_chars=MEMORY_CONFIG["summary_max_chars"],
        )
        self.default_user_id = default_user_id or MEMORY_CONFIG["default_user_id"]
        self._memory_write_tasks = set()

        # Conversation memory belongs to the Coordinator. AgentLoop keeps only
        # per-task execution messages so worker traces cannot pollute user memory.
        for worker in self.worker_pool:
            if hasattr(worker, "loop"):
                worker.loop.short_term_memory = None

        logger.info(f"SwarmCoordinator initialized with {len(self.worker_pool)} workers")
        logger.info(f"Memory system: short_term={self.short_term_memory.storage_type}, long_term={'enabled' if self.long_term_memory.enabled else 'disabled'}")

    def _get_agent_by_id(self, agent_id: str):
        """根据 agent_id 返回对应的 Agent 实例"""
        mapping = {
            "consultation_agent": self.consultation_agent,
            "diagnostic_agent": self.diagnostic_agent,
            "research_agent": self.research_agent
        }
        return mapping.get(agent_id)

    async def process(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        处理用户问题

        Args:
            question: 用户问题
            context: 额外上下文（年龄、既往史等）
            session_id: 会话ID（如果不提供，将自动生成）
            user_id: 真实用户ID，用于隔离跨会话 Mem0 记忆

        Returns:
            处理结果
        """
        start_time = datetime.now()
        if session_id is None:
            session_id = f"{start_time.strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"

        resolved_user_id = user_id or self.default_user_id
        logger.info(
            f"Processing question (session={session_id}, user={resolved_user_id}): "
            f"{question[:50]}..."
        )

        if _is_out_of_scope_question(question):
            logger.info("Question is outside medical scope; returning boundary response")
            return _out_of_scope_response(question, session_id)

        # Build one immutable memory snapshot for LeadAgent and all workers.
        memory_snapshot = self.short_term_memory.get_memory_snapshot(
            session_id=session_id,
            recent_turns=MEMORY_CONFIG["recent_turns"],
        )
        recent_history = memory_snapshot["recent_history"]
        memory_decision = self.memory_gate.decide(
            question=question,
            recent_history=recent_history,
            rolling_summary=memory_snapshot["rolling_summary"],
        )

        similar_memories = []
        if memory_decision.scope == "long_term" and self.long_term_memory.enabled:
            similar_memories = await self.long_term_memory.search_similar_sessions_async(
                query=memory_decision.search_query or question,
                limit=3,
                user_id=resolved_user_id,
                exclude_session_id=session_id,
            )

        enhanced_context = dict(context or {})
        if memory_snapshot["rolling_summary"]:
            enhanced_context["conversation_summary"] = _shorten_text(
                json.dumps(memory_snapshot["rolling_summary"], ensure_ascii=False),
                MEMORY_CONFIG["summary_max_chars"],
            )

        # 添加短期记忆
        if recent_history:
            enhanced_context["recent_history"] = [
                {"role": msg.get("role", ""), "content": _shorten_text(msg.get("content", ""), 300)}
                for msg in recent_history
            ]
            logger.info(f"Loaded {len(recent_history)} recent user-visible messages")

        # 添加长期记忆
        if similar_memories:
            enhanced_context["historical_cases"] = [
                {
                    "summary": _shorten_text(mem["content"], 500),
                    "score": mem["score"]
                }
                for mem in similar_memories
            ]
            logger.info(f"Found {len(similar_memories)} similar historical cases from long-term memory")

        logger.info(
            f"MemoryGate: scope={memory_decision.scope}, reason={memory_decision.reason}"
        )

        # Step 1: LeadAgent 分解任务
        assessment = await self.lead_agent.assess_and_decompose(question, enhanced_context)
        subtasks = assessment.get("subtasks", [])

        logger.info(f"LeadAgent 分解任务：{len(subtasks)} 个")

        # Step 2: 根据任务数量路由
        final_answer = None
        mode = None

        if len(subtasks) == 1:
            # 单任务 → 直接调用对应 Agent
            task = subtasks[0]
            agent_id = task.get("assigned_agent")
            agent = self._get_agent_by_id(agent_id)

            if agent is None:
                # 如果找不到 Agent，降级到 ConsultationAgent
                logger.warning(f"Unknown agent_id: {agent_id}, fallback to ConsultationAgent")
                agent = self.consultation_agent

            logger.info(f"Route: Single Agent ({agent_id})")
            mode = "single_agent"
            result = await agent.process({
                'question': question,
                'context': enhanced_context,
                'session_id': session_id
            })
            final_answer = result.get('answer', '')

            result.update({
                'swarm_enabled': False,
                'session_id': session_id,
                'route_reason': f'单任务路由到 {agent_id}'
            })

            # 确保单Agent模式下也有 disclaimer 字段
            if 'disclaimer' not in result:
                result['disclaimer'] = "⚠️ 以上信息仅供参考，不能替代专业医生的诊断和治疗。如有疑虑，请及时就医。"

            # 确保单Agent模式下也有 suggestions 字段
            if 'suggestions' not in result:
                result['suggestions'] = []

        elif len(subtasks) >= 2 and self.enable_swarm:
            # 多任务 → 启动 Swarm
            logger.info(f"Route: Swarm (Multi-Agent Collaboration) - {len(subtasks)} tasks")
            mode = "swarm"
            result = await self._process_with_swarm(
                question=question,
                context=enhanced_context,
                assessment=assessment,
                session_id=session_id,
                start_time=start_time
            )
            final_answer = result.get('answer', '')

        else:
            # 0个任务或Swarm关闭 → 降级到 ConsultationAgent
            if len(subtasks) == 0:
                logger.warning("No subtasks generated, fallback to ConsultationAgent")
                mode = "fallback"
            else:
                logger.info("Swarm disabled, fallback to ConsultationAgent")
                mode = "disabled_swarm"

            result = await self.consultation_agent.process({
                'question': question,
                'context': enhanced_context,
                'session_id': session_id
            })
            final_answer = result.get('answer', '')
            result.update({
                'swarm_enabled': False,
                'session_id': session_id
            })

        # Store exactly one user-visible turn, regardless of single/Swarm mode.
        end_time = datetime.now()
        self.short_term_memory.add_turn(
            session_id=session_id,
            user_content=question,
            assistant_content=final_answer,
        )

        compaction = await self.memory_compactor.compact_if_needed(
            self.short_term_memory,
            session_id,
        )
        long_term_write_scheduled = False
        if self._should_write_long_term(question, compaction):
            memory_answer = final_answer
            memory_type = "durable_fact_candidate"
            if compaction.get("compacted"):
                memory_answer = json.dumps(
                    compaction.get("rolling_summary", {}),
                    ensure_ascii=False,
                )
                memory_type = "rolling_summary"
            self._schedule_long_term_write(
                session_id=session_id,
                question=question,
                answer=memory_answer,
                user_id=resolved_user_id,
                memory_type=memory_type,
                metadata={
                    "mode": mode,
                    "subtasks_count": len(subtasks),
                    "total_time": (end_time - start_time).total_seconds(),
                    "summary_version": compaction.get("summary_version", 0),
                },
            )
            long_term_write_scheduled = True

        result["memory"] = {
            "decision": memory_decision.to_dict(),
            "compaction": {
                key: value for key, value in compaction.items()
                if key != "rolling_summary"
            },
            "long_term_results": len(similar_memories),
            "long_term_write_scheduled": long_term_write_scheduled,
        }

        return result

    async def _process_with_swarm(
        self,
        question: str,
        context: Optional[Dict[str, Any]],
        assessment: Dict[str, Any],
        session_id: str,
        start_time: datetime
    ) -> Dict[str, Any]:
        """
        使用 Swarm 处理复杂问题

        这是群体智能的核心流程

        注意：context 已经包含了长短期记忆（在 process() 中注入）
        """
        # context 已经包含 recent_history 和 historical_cases
        # 无需重复检索

        # 创建 SharedContext
        shared_context = SharedContext(session_id=session_id)
        shared_context.memory_pool["memory_snapshot"] = dict(context or {})

        # 附加 SharedContext 到所有 Worker
        for worker in self.worker_pool:
            worker.attach_shared_context(shared_context)

        # 发布 Swarm 启动事件
        shared_context.publish_event(Event(
            type=EventType.SWARM_STARTED,
            source_agent="swarm_coordinator",
            data={
                "question": question,
                "num_subtasks": len(assessment.get("subtasks", []))
            }
        ))

        # Step 1: LeadAgent 分解任务
        subtasks = self.lead_agent.create_subtasks(assessment, shared_context)
        logger.info(f"Created {len(subtasks)} subtasks")

        # Step 2: Worker 执行分配的任务（并行）
        tasks = []
        for worker in self.worker_pool:
            task = asyncio.create_task(
                self._worker_execute_assigned_tasks(worker, shared_context)
            )
            tasks.append(task)

        # 等待所有 Worker 完成（或超时）
        timeout_occurred = False
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=90.0  # 增加超时时间到 90 秒，应对复杂案例
            )
        except asyncio.TimeoutError:
            timeout_occurred = True
            logger.warning("Swarm execution timeout (90s)")
            # 记录哪些 Agent 已完成，哪些未完成
            completed_agents = list(shared_context.agent_contributions.keys())
            claimed_tasks = [
                (subtask.assigned_agent, subtask.type)
                for subtask in shared_context.task_decomposition.values()
                if subtask.status.value == "claimed"
            ]
            logger.info(f"Completed agents: {completed_agents}")
            logger.info(f"Timed out tasks: {claimed_tasks}")

        # Step 3: LeadAgent 汇总结果
        # 即使超时，也尝试汇总已完成的部分结果
        final_answer = await self.lead_agent.synthesize_results(
            question=question,
            shared_context=shared_context,
            timeout_occurred=timeout_occurred
        )

        end_time = datetime.now()

        # Step 4: 生成 SessionSummary
        try:
            summary = SessionSummary.from_shared_context(
                session_id=session_id,
                question=question,
                shared_context=shared_context,
                final_answer=final_answer,
                start_time=start_time,
                end_time=end_time
            )
            self.session_manager.save_summary(summary)
        except Exception as e:
            logger.error(f"Failed to generate session summary: {e}")

        # 发布 Swarm 完成事件
        shared_context.publish_event(Event(
            type=EventType.SWARM_COMPLETED,
            source_agent="swarm_coordinator",
            data={
                "duration": (end_time - start_time).total_seconds(),
                "agents_count": len(shared_context.agent_contributions)
            }
        ))

        # 返回结果
        completed_agents = list(shared_context.agent_contributions.keys())
        result = {
            'answer': final_answer,
            'swarm_enabled': True,
            'session_id': session_id,
            'agents_involved': completed_agents,
            'subtasks_completed': len(shared_context.get_all_completed_subtasks()),
            'total_time': (end_time - start_time).total_seconds(),
            'swarm_metadata': shared_context.get_summary(),
            'timeout_occurred': timeout_occurred
        }

        # 提取建议和免责声明（简化实现）
        result['suggestions'] = self._extract_suggestions(final_answer)

        # 根据是否超时调整免责声明
        if timeout_occurred and not completed_agents:
            result['disclaimer'] = "由于系统超时，未能提供完整分析。建议简化问题重试，或在紧急情况下立即就医。"
        elif timeout_occurred:
            result['disclaimer'] = f"以上分析基于 {len(completed_agents)} 个 Agent 的部分协作结果（部分分析模块超时未完成），仅供参考，不能替代医生诊断。"
        else:
            result['disclaimer'] = "以上分析基于多个专业 Agent 的协作，仅供参考，不能替代医生诊断。"

        return result

    async def _worker_execute_assigned_tasks(
        self,
        worker: Any,
        shared_context: SharedContext
    ):
        """
        Worker 执行分配给它的任务

        简化后的流程：
        - 查找分配给自己的任务
        - 执行任务
        - 记录结果
        """
        try:
            # 获取分配给该 Agent 的任务
            assigned_tasks = shared_context.get_subtasks_for_agent(worker.agent_id)

            if not assigned_tasks:
                logger.debug(f"{worker.agent_id}: No assigned tasks")
                return

            # 并行执行所有分配的任务
            tasks = []
            for subtask in assigned_tasks:
                logger.info(f"{worker.agent_id}: Starting {subtask.type}")
                shared_context.start_subtask(subtask.id)

                task = asyncio.create_task(
                    self._execute_single_subtask(worker, subtask, shared_context)
                )
                tasks.append(task)

            # 等待所有任务完成
            await asyncio.gather(*tasks, return_exceptions=True)

        except Exception as e:
            logger.error(f"{worker.agent_id}: Error processing subtask: {e}")

    async def _execute_single_subtask(self, worker, subtask, shared_context):
        """执行单个子任务"""
        try:
            result = await worker.process_subtask(subtask)
            shared_context.complete_subtask(subtask.id, worker.agent_id, result)
            logger.info(f"{worker.agent_id}: Completed {subtask.type}")
        except Exception as e:
            logger.error(f"{worker.agent_id}: Error in {subtask.type}: {e}")

    @staticmethod
    def _should_write_long_term(question: str, compaction: Dict[str, Any]) -> bool:
        """Persist only summaries or turns likely to contain durable user facts."""
        if compaction.get("compacted"):
            return True
        durable_fact_cues = (
            "确诊", "患有", "病史", "过敏", "长期服用", "一直在吃", "手术史",
            "家族史", "检查显示", "化验显示", "慢性病", "植入", "怀孕",
        )
        return any(cue in question for cue in durable_fact_cues)

    def _schedule_long_term_write(self, **kwargs) -> None:
        if not self.long_term_memory.enabled:
            return
        task = asyncio.create_task(
            self.long_term_memory.add_session_summary_async(**kwargs)
        )
        self._memory_write_tasks.add(task)
        task.add_done_callback(self._memory_write_tasks.discard)

    async def flush_memory_writes(self) -> None:
        pending = list(self._memory_write_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def close_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Persist one final episodic summary and flush background writes."""
        snapshot = self.short_term_memory.get_memory_snapshot(
            session_id=session_id,
            recent_turns=MEMORY_CONFIG["recent_turns"],
        )
        if self.long_term_memory.enabled and (
            snapshot["rolling_summary"] or snapshot["recent_history"]
        ):
            recent_text = "\n".join(
                f"{msg.get('role')}: {msg.get('content', '')}"
                for msg in snapshot["recent_history"]
            )
            summary_text = json.dumps(
                snapshot["rolling_summary"], ensure_ascii=False
            )
            self._schedule_long_term_write(
                session_id=session_id,
                question="会话结束摘要",
                answer=f"滚动摘要：{summary_text}\n最近对话：{recent_text}",
                user_id=user_id or self.default_user_id,
                memory_type="session_summary",
                metadata={
                    "summary_version": snapshot["summary_version"],
                    "reason": "session_close",
                },
            )
        await self.flush_memory_writes()

    def _extract_suggestions(self, final_answer: str) -> List[str]:
        """从最终答案中提取建议（简化实现）"""
        suggestions = []

        # 简单的文本匹配
        if "【核心建议】" in final_answer:
            # 提取核心建议部分
            start_idx = final_answer.find("【核心建议】")
            end_idx = final_answer.find("【", start_idx + 1)
            if end_idx == -1:
                end_idx = len(final_answer)

            suggestions_text = final_answer[start_idx:end_idx]

            # 提取编号列表
            import re
            matches = re.findall(r'\d+\.\s*([^\n]+)', suggestions_text)
            suggestions = matches[:5]  # 最多5条

        return suggestions or ["请遵循医嘱，注意休息和营养"]

async def process_with_swarm(
    question: str,
    context: Optional[Dict[str, Any]] = None,
    enable_swarm: bool = True,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    便捷函数：使用 Swarm 处理问题

    Args:
        question: 用户问题
        context: 额外上下文
        enable_swarm: 是否启用 Swarm（False 则总是用单 Agent）
        session_id: 会话ID（如果提供，将使用该ID而不是生成新的）

    Returns:
        处理结果
    """
    coordinator = SwarmCoordinator(enable_swarm=enable_swarm)
    result = await coordinator.process(
        question,
        context,
        session_id=session_id,
        user_id=user_id,
    )
    # One-shot callers do not own a persistent Coordinator, so flush writes.
    await coordinator.flush_memory_writes()
    return result
