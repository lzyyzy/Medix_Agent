"""
LLM客户端
支持调用 OpenAI 兼容的 API（如字节跳动豆包、OpenAI、Deepseek 等）
支持 function calling
"""
import sys
import asyncio
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from openai import AsyncOpenAI
from loguru import logger

sys.path.insert(0, '/Users/saintgeo/Desktop/self-learn/swarm')
from config import LLM_CONFIG


@dataclass
class ToolCall:
    """Function call 数据结构"""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    """LLM 响应数据结构（支持 function calling）"""
    content: Optional[str]
    tool_calls: List[ToolCall]
    finish_reason: str  # "stop", "tool_calls", "length", "content_filter"

    def has_tool_calls(self) -> bool:
        """是否包含 function calls"""
        return len(self.tool_calls) > 0


class LLMClient:
    """统一的LLM客户端，支持多种模型"""

    def __init__(self, model_type: str = "openai_compatible"):
        """
        初始化LLM客户端

        Args:
            model_type: 模型类型，默认 "openai_compatible"（支持 OpenAI 兼容的 API）
        """
        self.model_type = model_type

        if model_type == "openai_compatible":
            # 使用 OpenAI 兼容的 API（通过 config.py 配置）
            self.config = LLM_CONFIG
            self.client = AsyncOpenAI(
                api_key=self.config["api_key"],
                base_url=self.config["base_url"]
            )
            self.model_name = self.config["model_name"]
            self.temperature = self.config.get("temperature", 0.7)
            self.max_tokens = self.config.get("max_tokens", 8192)
            self.thinking_type = self.config.get("thinking_type")
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _is_deepseek(self) -> bool:
        """Return whether the configured endpoint/model is DeepSeek."""
        model_name = str(getattr(self, "model_name", "")).lower()
        base_url = str(self.config.get("base_url", "")).lower()
        return "deepseek" in model_name or "deepseek" in base_url

    def _apply_provider_options(self, request_params: Dict[str, Any]) -> Dict[str, Any]:
        """Apply provider-specific OpenAI-compatible options."""
        thinking_type = str(self.thinking_type or "").strip().lower()
        if self._is_deepseek() and thinking_type and thinking_type != "default":
            extra_body = dict(request_params.get("extra_body") or {})
            extra_body.setdefault("thinking", {"type": thinking_type})
            request_params["extra_body"] = extra_body
        return request_params

    async def _create_completion_with_retry(
        self,
        request_params: Dict[str, Any],
        label: str,
        max_retries: int = 3
    ):
        """Create a chat completion and retry transient empty/provider failures."""
        for attempt in range(max_retries):
            try:
                self._apply_provider_options(request_params)
                response = await self.client.chat.completions.create(**request_params)
                if not getattr(response, "choices", None):
                    raise ValueError("LLM response missing choices")
                return response
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"{label} failed: {e}")
                    raise
                logger.warning(f"{label} failed, retrying ({attempt + 1}/{max_retries}): {e}")
                await asyncio.sleep(2 ** attempt)

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        异步聊天接口

        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]
            temperature: 温度参数（可选）
            max_tokens: 最大token数（可选）

        Returns:
            模型返回的文本
        """
        temperature = temperature or self.temperature
        max_tokens = max_tokens or self.max_tokens

        for attempt in range(3):
            try:
                logger.debug(f"Calling LLM ({self.model_type}) with {len(messages)} messages")

                request_params = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    **kwargs
                }
                self._apply_provider_options(request_params)
                response = await self.client.chat.completions.create(**request_params)

                if not getattr(response, "choices", None):
                    raise ValueError("LLM response missing choices")

                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("LLM response content is empty")

                logger.debug(f"LLM response length: {len(content)} chars")
                return content

            except Exception as e:
                if attempt == 2:
                    logger.error(f"LLM call failed: {e}")
                    raise
                logger.warning(f"LLM call failed, retrying ({attempt + 1}/3): {e}")
                await asyncio.sleep(2 ** attempt)

    async def chat_with_retry(
        self,
        messages: List[Dict[str, str]],
        max_retries: int = 3,
        **kwargs
    ) -> str:
        """
        带重试的聊天接口

        Args:
            messages: 消息列表
            max_retries: 最大重试次数

        Returns:
            模型返回的文本
        """
        for attempt in range(max_retries):
            try:
                return await self.chat(messages, **kwargs)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                logger.warning(f"Retry {attempt + 1}/{max_retries} after error: {e}")
                await asyncio.sleep(2 ** attempt)  # 指数退避

    def create_message(self, role: str, content: str) -> Dict[str, str]:
        """
        创建消息对象

        Args:
            role: 角色，"user" 或 "assistant" 或 "system"
            content: 消息内容

        Returns:
            消息字典
        """
        return {"role": role, "content": content}

    async def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        带工具支持的聊天接口

        Args:
            messages: 消息列表
            tools: 工具定义列表（OpenAI format）
            tool_choice: 工具选择策略 ("auto"/"required"/"none")
            temperature: 温度参数
            max_tokens: 最大token数

        Returns:
            LLMResponse 对象
        """
        try:
            temperature = temperature or self.temperature
            max_tokens = max_tokens or self.max_tokens

            logger.debug(f"Calling LLM with {len(tools) if tools else 0} tools")

            # 准备请求参数
            request_params = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **kwargs
            }

            # 添加工具参数（如果提供）
            if tools:
                request_params["tools"] = tools
                if tool_choice != "auto":
                    request_params["tool_choice"] = tool_choice

            response = await self._create_completion_with_retry(
                request_params,
                "LLM call with tools"
            )

            # 解析响应
            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason

            # 提取工具调用
            tool_calls = []
            if hasattr(message, 'tool_calls') and message.tool_calls:
                for tc in message.tool_calls:
                    tool_calls.append(ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments)
                    ))
                logger.debug(f"LLM requested {len(tool_calls)} tool calls")

            return LLMResponse(
                content=message.content,
                tool_calls=tool_calls,
                finish_reason=finish_reason
            )

        except Exception as e:
            logger.error(f"LLM call with tools failed: {e}")
            raise

    def create_tool_message(
        self,
        tool_call_id: str,
        tool_name: str,
        result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        创建工具执行结果消息

        Args:
            tool_call_id: 工具调用ID
            tool_name: 工具名称
            result: 工具执行结果

        Returns:
            工具消息字典
        """
        content = json.dumps(result, ensure_ascii=False)
        if len(content) > 4000:
            content = content[:4000].rstrip() + "\n...[tool result truncated]"

        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": content
        }
