"""Agent execution loop with memory and Harness validation."""
import json
import uuid
from typing import Any, Dict, List, Optional

from loguru import logger

from .llm_client import LLMResponse
from .state_manager import StateManager, TaskStatus

try:
    from constraints import ConstraintValidator
    from validation import AutoFixer

    CONSTRAINTS_ENABLED = True
except ImportError:
    logger.warning("Constraints module not found, running without constraint validation")
    CONSTRAINTS_ENABLED = False


class AgentLoop:
    """ReAct-style loop: LLM -> tool calls -> observations -> final answer."""

    def __init__(
        self,
        max_iterations: int = 10,
        short_term_memory: Optional[Any] = None,
        max_tool_calls: int = 2,
    ):
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.state_manager = StateManager()
        self.short_term_memory = short_term_memory
        self.tool_call_count = 0

        self.validator = ConstraintValidator() if CONSTRAINTS_ENABLED else None
        self.auto_fixer = AutoFixer() if CONSTRAINTS_ENABLED else None
        if CONSTRAINTS_ENABLED:
            logger.debug("Constraint validation enabled")

    async def run(
        self,
        agent,
        input_data: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        task_id = str(uuid.uuid4())
        state = self.state_manager.create_state(
            task_id=task_id,
            agent_id=agent.agent_id,
            input_data=input_data,
            max_iterations=self.max_iterations,
        )
        self.tool_call_count = 0
        logger.info(f"Starting Agent Loop for {agent.agent_id}, task_id={task_id}")

        try:
            state.status = TaskStatus.IN_PROGRESS
            messages = self._initialize_messages(agent, input_data, session_id)
            self._record_user_message(session_id, messages, input_data)

            tools_openai_format = agent.get_tools_for_llm()
            logger.debug(f"Agent has {len(tools_openai_format) if tools_openai_format else 0} skills available")

            while state.should_continue():
                state.iteration += 1
                logger.debug(f"=== Iteration {state.iteration}/{state.max_iterations} ===")

                try:
                    llm_response: LLMResponse = await agent.llm_client.chat_with_tools(
                        messages=messages,
                        tools=tools_openai_format,
                        tool_choice="auto",
                        temperature=agent.config.get("temperature", 0.7),
                    )

                    state.add_intermediate_result({
                        "iteration": state.iteration,
                        "llm_response": {
                            "content": llm_response.content,
                            "tool_calls": [
                                {"name": tc.name, "arguments": tc.arguments}
                                for tc in llm_response.tool_calls
                            ],
                            "finish_reason": llm_response.finish_reason,
                        },
                    })

                    if llm_response.has_tool_calls():
                        if self.tool_call_count >= self.max_tool_calls:
                            logger.warning(
                                f"Reached max tool calls ({self.max_tool_calls}); requesting final answer"
                            )
                            messages.append({
                                "role": "user",
                                "content": (
                                    f"已完成 {self.max_tool_calls} 次信息检索或工具调用。"
                                    "请基于已有信息提供最终答复，不要继续调用工具。"
                                ),
                            })
                            continue

                        logger.info(
                            f"LLM requested {len(llm_response.tool_calls)} tool calls "
                            f"({self.tool_call_count}/{self.max_tool_calls} used)"
                        )
                        messages.append(self._create_assistant_message_with_tools(llm_response))
                        self._record_tool_request(session_id, llm_response)

                        for tool_call in llm_response.tool_calls:
                            self.tool_call_count += 1
                            logger.debug(
                                f"Executing: {tool_call.name}({tool_call.arguments}) "
                                f"- call {self.tool_call_count}"
                            )

                            validation_result = self._validate_tool_call(agent.agent_id, tool_call.name)
                            if validation_result.get("action") == "skip":
                                tool_result = {
                                    "error": "tool_call_blocked_by_harness",
                                    "tool": tool_call.name,
                                    "reason": validation_result.get("reason"),
                                    "instruction": (
                                        "This tool call was skipped by runtime constraints. "
                                        "Continue with available information and stay within the agent boundary."
                                    ),
                                }
                            else:
                                tool_result = await agent.execute_tool(
                                    tool_name=tool_call.name,
                                    arguments=tool_call.arguments,
                                )

                            messages.append(agent.llm_client.create_tool_message(
                                tool_call_id=tool_call.id,
                                tool_name=tool_call.name,
                                result=tool_result,
                            ))
                            self._record_tool_result(session_id, tool_call.name, tool_result)

                        continue

                    final_answer = self._validate_and_fix_output(agent.agent_id, llm_response.content or "")
                    self._record_final_answer(session_id, final_answer)

                    result = {
                        "answer": final_answer,
                        "iterations": state.iteration,
                        "agent_id": agent.agent_id,
                    }
                    if hasattr(agent, "post_process_result"):
                        result = await agent.post_process_result(result, final_answer)

                    state.mark_completed(result)
                    break

                except Exception as e:
                    logger.error(f"Error in iteration {state.iteration}: {e}")
                    if state.iteration >= state.max_iterations:
                        state.mark_failed(str(e))
                        break

            if not state.is_completed():
                result = await self._fallback_final_answer(agent, messages, state)
                state.mark_completed(result)

            logger.info(
                f"Agent Loop finished: status={state.status.value}, iterations={state.iteration}"
            )
            return state.final_result or {}

        except Exception as e:
            logger.error(f"Agent Loop failed: {e}")
            state.mark_failed(str(e))
            raise

    def _initialize_messages(
        self,
        agent,
        input_data: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = []

        system_prompt = agent.get_system_prompt()
        if system_prompt and self.validator:
            harness_prompt = self.validator.build_prompt_constraints(agent.agent_id)
            if harness_prompt:
                system_prompt = f"{system_prompt}\n\n{harness_prompt}"

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if self.short_term_memory and session_id:
            history = self.short_term_memory.get_history(session_id, limit=2)
            if history:
                logger.info(f"Loaded {len(history)} historical messages from short-term memory")
                messages.extend(history)

        messages.append({"role": "user", "content": agent.format_user_input(input_data)})
        return messages

    def _create_assistant_message_with_tools(self, llm_response: LLMResponse) -> Dict[str, Any]:
        message = {
            "role": "assistant",
            "content": llm_response.content or None,
        }
        if llm_response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in llm_response.tool_calls
            ]
        return message

    def _validate_tool_call(self, agent_id: str, tool_name: str) -> Dict[str, Any]:
        if not self.validator:
            return {"valid": True, "action": "allow"}

        validation_result = self.validator.validate_tool_call(agent_id, tool_name)
        if not validation_result.get("valid"):
            logger.warning(f"Harness tool boundary: {validation_result.get('reason')}")
        return validation_result

    def _validate_and_fix_output(self, agent_id: str, answer: str) -> str:
        if not self.validator or not answer:
            return answer

        validation_result = self.validator.validate_output(agent_id, answer)
        if validation_result.get("valid"):
            return answer

        logger.warning(f"Output constraint violations: {validation_result.get('violations')}")
        if self.auto_fixer and validation_result.get("auto_fixable"):
            return self.auto_fixer.fix_output(answer, validation_result.get("auto_fixable", []))
        return answer

    async def _fallback_final_answer(self, agent, messages: List[Dict[str, Any]], state) -> Dict[str, Any]:
        try:
            messages.append({
                "role": "user",
                "content": "已达到最大迭代次数。请基于已有信息提供简洁、安全的最终答复。",
            })
            answer = await agent.llm_client.chat(messages)
            answer = self._validate_and_fix_output(agent.agent_id, answer)
            return {
                "answer": answer,
                "iterations": state.iteration,
                "warning": "max_iterations_reached",
                "agent_id": agent.agent_id,
            }
        except Exception as e:
            logger.error(f"Failed to generate fallback answer: {e}")
            return {
                "answer": "抱歉，系统在处理您的问题时遇到了问题。建议您简化问题后重试；如有紧急症状，请立即就医。",
                "iterations": state.iteration,
                "warning": "max_iterations_reached",
                "error": str(e),
                "agent_id": agent.agent_id,
            }

    def _record_user_message(
        self,
        session_id: Optional[str],
        messages: List[Dict[str, Any]],
        input_data: Dict[str, Any],
    ) -> None:
        if not (self.short_term_memory and session_id):
            return
        user_message = messages[-1]["content"] if messages else str(input_data)
        self.short_term_memory.add_message(session_id=session_id, role="user", content=user_message)

    def _record_tool_request(self, session_id: Optional[str], llm_response: LLMResponse) -> None:
        if not (self.short_term_memory and session_id):
            return
        tool_names = [tc.name for tc in llm_response.tool_calls]
        self.short_term_memory.add_message(
            session_id=session_id,
            role="assistant",
            content=f"调用工具：{', '.join(tool_names)}",
        )

    def _record_tool_result(self, session_id: Optional[str], tool_name: str, tool_result: Any) -> None:
        if not (self.short_term_memory and session_id):
            return
        result_summary = str(tool_result)[:200]
        self.short_term_memory.add_message(
            session_id=session_id,
            role="tool",
            content=f"{tool_name}: {result_summary}",
        )

    def _record_final_answer(self, session_id: Optional[str], final_answer: str) -> None:
        if not (self.short_term_memory and session_id):
            return
        self.short_term_memory.add_message(
            session_id=session_id,
            role="assistant",
            content=final_answer or "(empty response)",
        )
        logger.debug(f"Recorded final answer to short-term memory (session={session_id})")
