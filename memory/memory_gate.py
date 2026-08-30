"""Decide whether a request needs no memory, session memory, or Mem0."""
from dataclasses import asdict, dataclass
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set


_CROSS_SESSION_CUES = (
    "上次", "以前", "之前", "上个月", "去年", "曾经", "历史上", "还记得",
    "既往", "复发", "再次出现", "原来", "过去",
)
_NEAR_REFERENCE_CUES = (
    "那", "这个", "这种", "还是", "刚才", "前面", "上述", "它", "继续",
)
_PERSONAL_HISTORY_CUES = (
    "我的病史", "我的过敏", "过敏史", "以前吃的药", "之前吃的药", "既往用药",
    "检查结果", "化验结果", "手术史", "家族史", "比上次", "和以前相比",
)
_URGENT_CUES = (
    "胸痛", "呼吸困难", "意识不清", "意识模糊", "昏迷", "一侧无力",
    "说话不清", "大出血", "严重过敏", "抽搐", "剧烈头痛",
)

_TOPIC_ALIASES = {
    "高血压": ("高血压", "血压高", "血压升高"),
    "糖尿病": ("糖尿病", "血糖高", "高血糖"),
    "低血糖": ("低血糖", "血糖低"),
    "胸痛": ("胸痛", "胸口痛", "胸部疼痛"),
    "胸闷": ("胸闷", "胸口发闷"),
    "头痛": ("头痛", "头疼"),
    "头晕": ("头晕", "眩晕"),
    "咳嗽": ("咳嗽", "咳"),
    "发热": ("发热", "发烧", "高热"),
    "腹痛": ("腹痛", "肚子痛", "肚子疼"),
    "过敏": ("过敏", "皮疹", "荨麻疹"),
    "用药": ("药物", "用药", "吃药", "服药", "药"),
    "饮食": ("饮食", "吃什么", "忌口"),
    "运动": ("运动", "锻炼"),
    "睡眠": ("睡眠", "失眠", "睡不着"),
}


@dataclass(frozen=True)
class MemoryDecision:
    scope: str
    reason: str
    search_query: Optional[str] = None
    short_coverage: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MemoryGate:
    """A deterministic gate that adds no extra LLM call."""

    def decide(
        self,
        question: str,
        recent_history: Optional[List[Dict[str, Any]]] = None,
        rolling_summary: Optional[Dict[str, Any]] = None,
    ) -> MemoryDecision:
        question = str(question or "").strip()
        recent_history = recent_history or []
        history_text = self._history_text(recent_history, rolling_summary)
        has_recent = bool(history_text.strip())
        covered = has_recent and self._is_covered_by_short_memory(question, history_text)

        # Urgent guidance must not wait for a remote memory lookup.
        if any(cue in question for cue in _URGENT_CUES):
            return MemoryDecision(
                scope="short_only" if has_recent else "none",
                reason="urgent_query_bypasses_long_term_lookup",
                short_coverage=covered,
            )

        cross_session = any(cue in question for cue in _CROSS_SESSION_CUES)
        near_reference = any(cue in question for cue in _NEAR_REFERENCE_CUES)
        personal_history = any(cue in question for cue in _PERSONAL_HISTORY_CUES)

        if covered:
            return MemoryDecision(
                scope="short_only",
                reason="recent_session_memory_covers_query",
                short_coverage=True,
            )

        if near_reference and has_recent:
            return MemoryDecision(
                scope="short_only",
                reason="near_reference_resolved_by_recent_session",
                short_coverage=True,
            )

        if cross_session or personal_history or (near_reference and not has_recent):
            return MemoryDecision(
                scope="long_term",
                reason="personal_history_not_covered_by_current_session",
                search_query=self._build_search_query(question, recent_history, rolling_summary),
                short_coverage=False,
            )

        if has_recent and self._shares_topic(question, history_text):
            return MemoryDecision(
                scope="short_only",
                reason="same_topic_is_available_in_recent_session",
                short_coverage=True,
            )

        return MemoryDecision(scope="none", reason="self_contained_query")

    def _history_text(
        self,
        recent_history: Iterable[Dict[str, Any]],
        rolling_summary: Optional[Dict[str, Any]],
    ) -> str:
        parts = [str(msg.get("content", "")) for msg in recent_history]
        if rolling_summary:
            parts.append(json.dumps(rolling_summary, ensure_ascii=False))
        return "\n".join(parts)

    def _is_covered_by_short_memory(self, question: str, history_text: str) -> bool:
        if self._shares_topic(question, history_text):
            return True

        normalized_question = self._normalize(question)
        normalized_history = self._normalize(history_text)
        if len(normalized_question) >= 6 and normalized_question in normalized_history:
            return True

        question_ngrams = self._ngrams(normalized_question, size=2)
        history_ngrams = self._ngrams(normalized_history, size=2)
        if not question_ngrams or not history_ngrams:
            return False
        overlap = len(question_ngrams & history_ngrams) / max(len(question_ngrams), 1)
        return overlap >= 0.45

    def _shares_topic(self, question: str, history_text: str) -> bool:
        return bool(self._extract_topics(question) & self._extract_topics(history_text))

    def _extract_topics(self, text: str) -> Set[str]:
        return {
            canonical
            for canonical, aliases in _TOPIC_ALIASES.items()
            if any(alias in text for alias in aliases)
        }

    def _build_search_query(
        self,
        question: str,
        recent_history: List[Dict[str, Any]],
        rolling_summary: Optional[Dict[str, Any]],
    ) -> str:
        topics: List[str] = []
        for msg in reversed(recent_history):
            if msg.get("role") != "user":
                continue
            topics.extend(sorted(self._extract_topics(str(msg.get("content", "")))))
            if topics:
                break
        if not topics and rolling_summary:
            topics.extend(sorted(self._extract_topics(json.dumps(rolling_summary, ensure_ascii=False))))
        suffix = " ".join(dict.fromkeys(topics))
        return f"{question} {suffix}".strip()

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text.lower())

    @staticmethod
    def _ngrams(text: str, size: int) -> Set[str]:
        if len(text) < size:
            return {text} if text else set()
        return {text[index:index + size] for index in range(len(text) - size + 1)}
