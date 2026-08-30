"""Session-scoped conversation memory with rolling-summary support."""
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any, Dict, List, Optional
import uuid

from loguru import logger


MAX_MEMORY_MESSAGE_CHARS = 800
MAX_HISTORY_TOTAL_CHARS = 3000


def _truncate_text(text: str, max_chars: int = MAX_MEMORY_MESSAGE_CHARS) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated]"


def _fit_message_budget(
    messages: List[Dict[str, Any]],
    max_chars: int = MAX_HISTORY_TOTAL_CHARS,
) -> List[Dict[str, Any]]:
    """Keep newest messages within a bounded model-context budget."""
    compacted: List[Dict[str, Any]] = []
    total = 0
    for msg in reversed(messages):
        content = _truncate_text(msg.get("content", ""))
        if total + len(content) > max_chars and compacted:
            break
        trimmed = dict(msg)
        trimmed["content"] = content
        compacted.append(trimmed)
        total += len(content)
    return list(reversed(compacted))


try:
    from .entropy_manager import MemoryEntropyManager

    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without memory deduplication")
    ENTROPY_ENABLED = False


@dataclass
class ConversationHistory:
    session_id: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    archived_messages: List[Dict[str, Any]] = field(default_factory=list)
    rolling_summary: Dict[str, Any] = field(default_factory=dict)
    summary_version: int = 0
    revision: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_message(
        self,
        role: str,
        content: str,
        turn_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        message = {
            "message_id": message_id or str(uuid.uuid4()),
            "turn_id": turn_id,
            "role": role,
            "content": str(content or ""),
            "timestamp": datetime.now().isoformat(),
        }
        self.messages.append(message)
        self.revision += 1
        self.last_updated = datetime.now()
        return message

    def get_recent_messages(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.messages[-limit:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "messages": self.messages,
            "archived_messages": self.archived_messages,
            "rolling_summary": self.rolling_summary,
            "summary_version": self.summary_version,
            "revision": self.revision,
            "created_at": self.created_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationHistory":
        history = cls(
            session_id=data["session_id"],
            messages=data.get("messages", []),
            archived_messages=data.get("archived_messages", []),
            rolling_summary=data.get("rolling_summary", {}),
            summary_version=int(data.get("summary_version", 0)),
            revision=int(data.get("revision", 0)),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_updated=datetime.fromisoformat(data["last_updated"]),
            metadata=data.get("metadata", {}),
        )
        for message in history.messages:
            message.setdefault("message_id", str(uuid.uuid4()))
            message.setdefault("turn_id", None)
        return history


class ShortTermMemory:
    """Singleton conversation store backed by memory or Redis."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        storage_type: str = "memory",
        redis_config: Optional[Dict[str, Any]] = None,
    ):
        if hasattr(self, "_initialized"):
            return

        self.storage_type = storage_type
        self.sessions: Dict[str, ConversationHistory] = {}
        self.redis_client = None
        self.entropy_manager = MemoryEntropyManager() if ENTROPY_ENABLED else None
        self._initialized = True

        if storage_type == "redis":
            try:
                import redis

                config = redis_config or {}
                self.redis_client = redis.Redis(
                    host=config.get("host", "localhost"),
                    port=config.get("port", 6379),
                    db=config.get("db", 0),
                    password=config.get("password"),
                    decode_responses=True,
                )
                self.redis_client.ping()
                logger.info("ShortTermMemory initialized with Redis")
            except Exception as exc:
                logger.error(f"Failed to connect to Redis: {exc}. Falling back to memory storage.")
                self.storage_type = "memory"
                self.redis_client = None
        else:
            logger.info("ShortTermMemory initialized with in-memory storage")

    def create_session(
        self,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationHistory:
        history = ConversationHistory(session_id=session_id, metadata=metadata or {})
        if self.storage_type == "memory":
            self.sessions[session_id] = history
        else:
            self._save_to_redis(history)
        return history

    def get_session(self, session_id: str) -> Optional[ConversationHistory]:
        if self.storage_type == "memory":
            return self.sessions.get(session_id)
        if self.storage_type == "redis" and self.redis_client:
            return self._load_from_redis(session_id)
        return None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        history = self.get_session(session_id) or self.create_session(session_id)
        message = history.add_message(role, content, turn_id=turn_id)
        self._persist(history)
        return message

    def add_turn(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
    ) -> str:
        """Atomically append one user-visible turn to session memory."""
        history = self.get_session(session_id) or self.create_session(session_id)
        turn_id = str(uuid.uuid4())
        history.add_message("user", user_content, turn_id=turn_id)
        history.add_message("assistant", assistant_content, turn_id=turn_id)
        self._persist(history)
        return turn_id

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        history = self.get_session(session_id)
        if not history:
            return []
        messages = history.get_recent_messages(limit)
        if self.entropy_manager and messages:
            messages = self.entropy_manager.deduplicate_messages(messages)
        return _fit_message_budget(messages)

    def get_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        messages = self.get_recent_messages(session_id, limit * 2)
        openai_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in messages
            if msg.get("role") in ("user", "assistant")
        ]
        return _fit_message_budget(openai_messages)

    def get_memory_snapshot(
        self,
        session_id: str,
        recent_turns: int = 3,
    ) -> Dict[str, Any]:
        history = self.get_session(session_id)
        if not history:
            return {
                "rolling_summary": {},
                "recent_history": [],
                "summary_version": 0,
            }
        recent = [
            msg for msg in history.messages
            if msg.get("role") in ("user", "assistant")
        ][-(recent_turns * 2):]
        return {
            "rolling_summary": deepcopy(history.rolling_summary),
            "recent_history": _fit_message_budget(deepcopy(recent)),
            "summary_version": history.summary_version,
        }

    def get_compaction_candidate(
        self,
        session_id: str,
        message_threshold: int,
        char_threshold: int,
        retain_messages: int,
    ) -> Optional[Dict[str, Any]]:
        history = self.get_session(session_id)
        if not history:
            return None
        visible = [
            msg for msg in history.messages
            if msg.get("role") in ("user", "assistant")
        ]
        total_chars = sum(len(str(msg.get("content", ""))) for msg in visible)
        if len(visible) < message_threshold and total_chars < char_threshold:
            return None
        if len(visible) <= retain_messages:
            return None
        return {
            "revision": history.revision,
            "active_message_count": len(visible),
            "summary_version": history.summary_version,
            "rolling_summary": deepcopy(history.rolling_summary),
            "messages": deepcopy(visible[:-retain_messages]),
        }

    def apply_compaction(
        self,
        session_id: str,
        expected_revision: int,
        archived_message_ids: List[str],
        rolling_summary: Dict[str, Any],
    ) -> bool:
        history = self.get_session(session_id)
        if not history or history.revision != expected_revision:
            return False
        archived_ids = set(archived_message_ids)
        archived = [
            msg for msg in history.messages if msg.get("message_id") in archived_ids
        ]
        if len(archived) != len(archived_ids):
            return False
        history.archived_messages.extend(archived)
        history.messages = [
            msg for msg in history.messages if msg.get("message_id") not in archived_ids
        ]
        history.rolling_summary = deepcopy(rolling_summary)
        history.summary_version = int(rolling_summary.get("summary_version", 0))
        history.revision += 1
        history.last_updated = datetime.now()
        self._persist(history)
        logger.info(
            f"Compacted session {session_id}: archived={len(archived)}, "
            f"summary_version={history.summary_version}"
        )
        return True

    def get_all_messages(
        self,
        session_id: str,
        include_archived: bool = False,
    ) -> List[Dict[str, Any]]:
        history = self.get_session(session_id)
        if not history:
            return []
        if include_archived:
            return deepcopy(history.archived_messages + history.messages)
        return deepcopy(history.messages)

    def clear_session(self, session_id: str):
        if self.storage_type == "memory":
            self.sessions.pop(session_id, None)
        elif self.redis_client:
            self.redis_client.delete(f"session:{session_id}")

    def _persist(self, history: ConversationHistory):
        if self.storage_type == "memory":
            self.sessions[history.session_id] = history
        elif self.redis_client:
            self._save_to_redis(history)

    def _save_to_redis(self, history: ConversationHistory):
        if not self.redis_client:
            return
        try:
            key = f"session:{history.session_id}"
            self.redis_client.setex(key, 3600, json.dumps(history.to_dict(), ensure_ascii=False))
        except Exception as exc:
            logger.error(f"Failed to save session to Redis: {exc}")

    def _load_from_redis(self, session_id: str) -> Optional[ConversationHistory]:
        if not self.redis_client:
            return None
        try:
            value = self.redis_client.get(f"session:{session_id}")
            return ConversationHistory.from_dict(json.loads(value)) if value else None
        except Exception as exc:
            logger.error(f"Failed to load session from Redis: {exc}")
            return None
