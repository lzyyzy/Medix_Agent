"""Cross-session user memory backed by the Mem0 cloud client."""
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

try:
    from config import MEMORY_CONFIG, MEM0_CONFIG
except ImportError:
    MEMORY_CONFIG = {"default_user_id": "local_user"}
    MEM0_CONFIG = {"api_key": ""}

try:
    from mem0 import MemoryClient

    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False
    logger.warning("mem0ai not installed; long-term memory is disabled")

try:
    from .entropy_manager import MemoryEntropyManager
except ImportError:
    MemoryEntropyManager = None


class LongTermMemory:
    """Store selected durable facts and episodic summaries in Mem0."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.enabled = False
        self.mem0 = None
        self.default_user_id = str(
            (config or {}).get("default_user_id")
            or MEMORY_CONFIG.get("default_user_id")
            or "local_user"
        )
        # Mem0's client is synchronous. Serialize background writes so summaries
        # from one session reach the service in their original order.
        self._write_lock: Optional[asyncio.Lock] = None
        self.entropy_manager = MemoryEntropyManager() if MemoryEntropyManager else None

        if not MEM0_AVAILABLE:
            return

        mem0_api_key = (
            (config or {}).get("api_key")
            or MEM0_CONFIG.get("api_key")
            or ""
        )
        if not mem0_api_key:
            logger.warning("MEM0_API_KEY is missing; long-term memory is disabled")
            return

        try:
            self.mem0 = MemoryClient(api_key=mem0_api_key)
            self.enabled = True
            logger.info("LongTermMemory initialized with Mem0 cloud service")
        except Exception as exc:
            logger.warning(f"Failed to initialize Mem0; long-term memory disabled: {exc}")

    def add_session_summary(
        self,
        session_id: str,
        question: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        memory_type: str = "episodic_summary",
    ) -> Optional[str]:
        if not self.enabled or not self.mem0:
            return None

        resolved_user_id = self._resolve_user_id(user_id)
        memory_text = f"问题：{question}\n回答：{str(answer or '')[:1800]}"
        memory_metadata = {
            "type": memory_type,
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            **(metadata or {}),
        }
        try:
            result = self.mem0.add(
                messages=[{"role": "user", "content": memory_text}],
                user_id=resolved_user_id,
                metadata=memory_metadata,
            )
            memory_id = self._extract_memory_id(result)
            logger.info(
                f"Added {memory_type} to Mem0: memory_id={memory_id}, "
                f"user_id={resolved_user_id}, session={session_id}"
            )
            return memory_id
        except Exception as exc:
            logger.error(f"Failed to add long-term memory: {exc}")
            return None

    async def add_session_summary_async(self, **kwargs) -> Optional[str]:
        """Run the synchronous Mem0 SDK outside the event-loop thread."""
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()
        async with self._write_lock:
            return await asyncio.to_thread(self.add_session_summary, **kwargs)

    def search_similar_sessions(
        self,
        query: str,
        limit: int = 5,
        user_id: Optional[str] = None,
        exclude_session_id: Optional[str] = None,
        min_score: float = 0.0,
    ) -> List[Dict[str, Any]]:
        if not self.enabled or not self.mem0:
            return []

        resolved_user_id = self._resolve_user_id(user_id)
        request_limit = max(limit * 3, limit)
        try:
            results = self.mem0.search(
                query=query,
                user_id=resolved_user_id,
                limit=request_limit,
            )
            results_list = results.get("results", []) if isinstance(results, dict) else results
            if not isinstance(results_list, list):
                results_list = []

            formatted: List[Dict[str, Any]] = []
            for result in results_list:
                metadata = result.get("metadata", {}) or {}
                if exclude_session_id and metadata.get("session_id") == exclude_session_id:
                    continue
                score = self._safe_float(result.get("score", 0.0))
                if score < min_score:
                    continue
                formatted.append({
                    "memory_id": result.get("id", "unknown"),
                    "content": result.get("memory", result.get("text", "")),
                    "score": score,
                    "metadata": metadata,
                    "timestamp": metadata.get("timestamp"),
                })

            if self.entropy_manager and formatted:
                formatted = self.entropy_manager.deduplicate_sessions(formatted)
            formatted = sorted(formatted, key=lambda item: item["score"], reverse=True)[:limit]
            logger.info(
                f"Found {len(formatted)} long-term memories for user={resolved_user_id}: "
                f"{query[:50]}..."
            )
            return formatted
        except Exception as exc:
            logger.error(f"Failed to search long-term memory: {exc}")
            return []

    async def search_similar_sessions_async(self, **kwargs) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search_similar_sessions, **kwargs)

    def update_memory(self, memory_id: str, data: str) -> bool:
        if not self.enabled or not self.mem0:
            return False
        try:
            self.mem0.update(memory_id=memory_id, data=data)
            return True
        except Exception as exc:
            logger.error(f"Failed to update Mem0 memory {memory_id}: {exc}")
            return False

    def _resolve_user_id(self, user_id: Optional[str]) -> str:
        resolved = str(user_id or self.default_user_id).strip()
        if not resolved:
            raise ValueError("user_id must not be empty")
        return resolved

    @staticmethod
    def _extract_memory_id(result: Any) -> Optional[str]:
        if not isinstance(result, dict):
            return str(result) if result is not None else None
        if result.get("id"):
            return str(result["id"])
        entries = result.get("results", [])
        if entries and isinstance(entries[0], dict) and entries[0].get("id"):
            return str(entries[0]["id"])
        return None

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0
