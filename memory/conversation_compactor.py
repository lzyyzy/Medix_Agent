"""LLM-backed rolling summaries for long conversations."""
import asyncio
import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger


SUMMARY_FIELDS = (
    "patient_reported_facts",
    "confirmed_conditions",
    "current_symptoms",
    "important_negatives",
    "medications",
    "allergies",
    "risk_signals",
    "advice_already_given",
    "unresolved_questions",
)


class ConversationCompactor:
    """Compact older user-visible turns while keeping recent turns verbatim."""

    def __init__(
        self,
        llm_client: Any,
        message_threshold: int = 30,
        char_threshold: int = 12000,
        recent_turns: int = 3,
        summary_max_chars: int = 1800,
    ):
        self.llm_client = llm_client
        self.message_threshold = max(message_threshold, recent_turns * 2 + 2)
        self.char_threshold = max(char_threshold, 1000)
        self.recent_messages = max(recent_turns * 2, 2)
        self.summary_max_chars = max(summary_max_chars, 500)
        self._locks: Dict[str, asyncio.Lock] = {}
        self._failure_state: Dict[str, Dict[str, int]] = {}

    async def compact_if_needed(self, memory: Any, session_id: str) -> Dict[str, Any]:
        lock = self._locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            candidate = memory.get_compaction_candidate(
                session_id=session_id,
                message_threshold=self.message_threshold,
                char_threshold=self.char_threshold,
                retain_messages=self.recent_messages,
            )
            if not candidate:
                return {"compacted": False, "reason": "below_threshold"}

            failure_state = self._failure_state.get(session_id, {})
            retry_after = failure_state.get("retry_after_message_count", 0)
            if candidate["active_message_count"] < retry_after:
                return {
                    "compacted": False,
                    "reason": "failure_backoff",
                    "retry_after_message_count": retry_after,
                }

            try:
                summary = await self._summarize(candidate)
            except Exception as exc:
                failures = failure_state.get("failures", 0) + 1
                retry_gap = min(self.recent_messages * (2 ** (failures - 1)), 24)
                self._failure_state[session_id] = {
                    "failures": failures,
                    "retry_after_message_count": candidate["active_message_count"] + retry_gap,
                }
                logger.warning(f"Conversation compaction failed; raw history retained: {exc}")
                return {
                    "compacted": False,
                    "reason": "summary_failed",
                    "error": str(exc),
                    "retry_after_message_count": candidate["active_message_count"] + retry_gap,
                }

            applied = memory.apply_compaction(
                session_id=session_id,
                expected_revision=candidate["revision"],
                archived_message_ids=[msg["message_id"] for msg in candidate["messages"]],
                rolling_summary=summary,
            )
            if not applied:
                return {"compacted": False, "reason": "stale_revision"}

            self._failure_state.pop(session_id, None)

            return {
                "compacted": True,
                "summary_version": summary["summary_version"],
                "archived_messages": len(candidate["messages"]),
                "retained_messages": self.recent_messages,
                "rolling_summary": summary,
            }

    async def _summarize(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        previous = candidate.get("rolling_summary") or {}
        compact_lines = []
        for msg in candidate["messages"]:
            content = str(msg.get("content", ""))[:1200]
            compact_lines.append(
                f"[{msg.get('message_id')}] {msg.get('role')}: {content}"
            )

        schema = {field: [] for field in SUMMARY_FIELDS}
        prompt = f"""你负责压缩医疗咨询会话。只保留用户明确提供的信息和系统已经给出的建议，不得补充或推断新事实。

安全规则：
1. 必须保留否定信息，例如“无药物过敏”“没有胸痛”。
2. 必须保留时间、症状变化、药名和用户明确提到的剂量。
3. Agent 提出的可能诊断不能写入 confirmed_conditions；只有用户明确说已由医生确诊时才可写入。
4. 新旧信息冲突时保留较新的信息，并在文本中标注“用户更新”。
5. 只输出合法 JSON，不要使用 Markdown。

输出结构：
{json.dumps(schema, ensure_ascii=False)}

已有滚动摘要：
{json.dumps(previous, ensure_ascii=False)}

需要合并的原始消息：
{chr(10).join(compact_lines)}
"""
        request_options = {}
        is_deepseek = getattr(self.llm_client, "_is_deepseek", None)
        if callable(is_deepseek) and is_deepseek():
            request_options["response_format"] = {"type": "json_object"}
        response = await self.llm_client.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1200,
            **request_options,
        )
        parsed = self._parse_json(response)
        summary = self._normalize_summary(parsed)
        summary["summary_version"] = int(candidate.get("summary_version", 0)) + 1
        previous_ids = previous.get("covered_message_ids", [])
        if not isinstance(previous_ids, list):
            previous_ids = []
        summary["covered_message_ids"] = list(dict.fromkeys(
            [str(item) for item in previous_ids]
            + [msg["message_id"] for msg in candidate["messages"]]
        ))
        return summary

    def _parse_json(self, content: str) -> Dict[str, Any]:
        text = str(content or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                raise ValueError("summary response did not contain JSON")
            parsed = json.loads(match.group())
        if not isinstance(parsed, dict):
            raise ValueError("summary response must be a JSON object")
        return parsed

    def _normalize_summary(self, parsed: Dict[str, Any]) -> Dict[str, List[str]]:
        normalized: Dict[str, List[str]] = {field: [] for field in SUMMARY_FIELDS}
        used_chars = 0
        for field in SUMMARY_FIELDS:
            value = parsed.get(field, [])
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list):
                continue
            for item in value:
                item_text = str(item).strip()[:180]
                if not item_text or item_text in normalized[field]:
                    continue
                projected = used_chars + len(field) + len(item_text)
                if projected > self.summary_max_chars:
                    break
                normalized[field].append(item_text)
                used_chars = projected
        if not any(normalized.values()):
            raise ValueError("summary did not preserve any usable information")
        return normalized
