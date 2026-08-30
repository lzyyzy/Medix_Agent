import json
import unittest
import uuid

from memory import (
    ConversationCompactor,
    LongTermMemory,
    MemoryEntropyManager,
    MemoryGate,
    ShortTermMemory,
)
from swarm.swarm_coordinator import SwarmCoordinator


def _session(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4()}"


class FakeSummaryLLM:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail
        self.prompts = []

    async def chat(self, messages, **kwargs):
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        if self.fail:
            raise RuntimeError("summary unavailable")
        return json.dumps({
            "patient_reported_facts": ["用户自述有高血压"],
            "confirmed_conditions": [],
            "current_symptoms": ["偶有头晕"],
            "important_negatives": ["无药物过敏"],
            "medications": [],
            "allergies": ["用户自述无药物过敏"],
            "risk_signals": [],
            "advice_already_given": ["建议记录血压"],
            "unresolved_questions": ["近期血压值不详"],
        }, ensure_ascii=False)


class FakeRouteLLM:
    async def chat(self, messages, **kwargs):
        return json.dumps({
            "subtasks": [{
                "description": "提供安全的健康咨询",
                "assigned_agent": "consultation_agent",
            }]
        }, ensure_ascii=False)


class FakeAgent:
    agent_id = "consultation_agent"

    def __init__(self):
        self.contexts = []

    async def process(self, input_data):
        self.contexts.append(input_data.get("context", {}))
        return {"answer": "这是最终可见回答。", "suggestions": []}


class FakeLongTermMemory:
    enabled = True

    def __init__(self):
        self.search_calls = []
        self.write_calls = []

    async def search_similar_sessions_async(self, **kwargs):
        self.search_calls.append(kwargs)
        return [{
            "memory_id": "old-1",
            "content": "用户上个月曾咨询高血压用药。",
            "score": 0.91,
            "metadata": {"session_id": "another-session"},
        }]

    async def add_session_summary_async(self, **kwargs):
        self.write_calls.append(kwargs)
        return "memory-1"


class MemoryGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = MemoryGate()

    def test_generic_question_needs_no_memory(self):
        decision = self.gate.decide("高血压是什么？")
        self.assertEqual(decision.scope, "none")

    def test_recent_follow_up_uses_short_memory(self):
        recent = [
            {"role": "user", "content": "我有高血压，平时要注意什么？"},
            {"role": "assistant", "content": "建议规律监测血压。"},
        ]
        decision = self.gate.decide("那饮食方面呢？", recent_history=recent)
        self.assertEqual(decision.scope, "short_only")

    def test_cross_session_question_uses_long_term_memory(self):
        decision = self.gate.decide("我上个月吃过的降压药叫什么？")
        self.assertEqual(decision.scope, "long_term")
        self.assertIn("降压药", decision.search_query)

    def test_urgent_query_does_not_wait_for_long_term_memory(self):
        decision = self.gate.decide("我突然胸痛、呼吸困难，上次也发生过")
        self.assertNotEqual(decision.scope, "long_term")


class RollingCompactionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.memory = ShortTermMemory(storage_type="memory")
        self.session_id = _session("compact")
        self.memory.clear_session(self.session_id)

    async def test_rolls_30_messages_to_summary_plus_6_recent(self):
        for index in range(15):
            self.memory.add_turn(
                self.session_id,
                f"第{index + 1}轮：我有高血压，偶尔头晕。",
                f"第{index + 1}轮回答：请记录血压。",
            )

        llm = FakeSummaryLLM()
        compactor = ConversationCompactor(
            llm_client=llm,
            message_threshold=30,
            char_threshold=999999,
            recent_turns=3,
        )
        first = await compactor.compact_if_needed(self.memory, self.session_id)

        self.assertTrue(first["compacted"])
        self.assertEqual(llm.calls, 1)
        self.assertEqual(len(self.memory.get_all_messages(self.session_id)), 6)
        self.assertEqual(
            len(self.memory.get_all_messages(self.session_id, include_archived=True)),
            30,
        )
        self.assertEqual(
            self.memory.get_memory_snapshot(self.session_id)["summary_version"],
            1,
        )

        for index in range(12):
            self.memory.add_turn(
                self.session_id,
                f"新增第{index + 1}轮问题",
                f"新增第{index + 1}轮回答",
            )
        second = await compactor.compact_if_needed(self.memory, self.session_id)

        self.assertTrue(second["compacted"])
        self.assertEqual(llm.calls, 2)
        self.assertIn("已有滚动摘要", llm.prompts[-1])
        self.assertIn("用户自述有高血压", llm.prompts[-1])
        self.assertEqual(len(self.memory.get_all_messages(self.session_id)), 6)
        self.assertEqual(
            len(self.memory.get_all_messages(self.session_id, include_archived=True)),
            54,
        )
        self.assertEqual(
            self.memory.get_memory_snapshot(self.session_id)["summary_version"],
            2,
        )

    async def test_summary_failure_keeps_raw_messages(self):
        for index in range(15):
            self.memory.add_turn(self.session_id, f"问题{index}", f"回答{index}")
        compactor = ConversationCompactor(
            llm_client=FakeSummaryLLM(fail=True),
            message_threshold=30,
            char_threshold=999999,
            recent_turns=3,
        )

        result = await compactor.compact_if_needed(self.memory, self.session_id)

        self.assertFalse(result["compacted"])
        self.assertEqual(result["reason"], "summary_failed")
        self.assertEqual(len(self.memory.get_all_messages(self.session_id)), 30)
        self.assertEqual(
            self.memory.get_memory_snapshot(self.session_id)["summary_version"],
            0,
        )

        self.memory.add_turn(self.session_id, "暂时没有新情况", "继续观察")
        backed_off = await compactor.compact_if_needed(self.memory, self.session_id)
        self.assertEqual(backed_off["reason"], "failure_backoff")
        self.assertEqual(compactor.llm_client.calls, 1)


class LongTermFilteringTests(unittest.TestCase):
    def test_excludes_current_session_and_deduplicates_by_content(self):
        class FakeMem0:
            def search(self, **kwargs):
                return {"results": [
                    {
                        "id": "current",
                        "memory": "当前会话内容",
                        "score": 0.99,
                        "metadata": {"session_id": "current-session"},
                    },
                    {
                        "id": "one",
                        "memory": "历史高血压记录",
                        "score": 0.90,
                        "metadata": {"session_id": "old-a"},
                    },
                    {
                        "id": "duplicate",
                        "memory": "历史高血压记录",
                        "score": 0.80,
                        "metadata": {"session_id": "old-b"},
                    },
                    {
                        "id": "two",
                        "memory": "历史过敏记录",
                        "score": 0.70,
                        "metadata": {"session_id": "old-c"},
                    },
                ]}

        memory = LongTermMemory.__new__(LongTermMemory)
        memory.enabled = True
        memory.mem0 = FakeMem0()
        memory.default_user_id = "user-a"
        memory.entropy_manager = MemoryEntropyManager()

        results = memory.search_similar_sessions(
            query="之前的高血压记录",
            limit=3,
            user_id="user-a",
            exclude_session_id="current-session",
        )

        self.assertEqual([item["memory_id"] for item in results], ["one", "two"])


class CoordinatorMemoryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.coordinator = SwarmCoordinator(llm_client=FakeRouteLLM())
        self.fake_agent = FakeAgent()
        self.coordinator.consultation_agent = self.fake_agent
        self.coordinator.long_term_memory = FakeLongTermMemory()
        self.session_id = _session("coordinator")
        self.coordinator.short_term_memory.clear_session(self.session_id)

    async def test_coordinator_writes_only_visible_turn_and_skips_duplicate_long_lookup(self):
        first = await self.coordinator.process(
            "高血压是什么？",
            session_id=self.session_id,
            user_id="user-a",
        )
        second = await self.coordinator.process(
            "那饮食方面呢？",
            session_id=self.session_id,
            user_id="user-a",
        )

        messages = self.coordinator.short_term_memory.get_all_messages(self.session_id)
        self.assertEqual(len(messages), 4)
        self.assertEqual([msg["role"] for msg in messages], [
            "user", "assistant", "user", "assistant",
        ])
        self.assertEqual(first["memory"]["decision"]["scope"], "none")
        self.assertEqual(second["memory"]["decision"]["scope"], "short_only")
        self.assertEqual(self.coordinator.long_term_memory.search_calls, [])
        self.assertIn("recent_history", self.fake_agent.contexts[-1])

    async def test_cross_session_cue_searches_mem0_once(self):
        result = await self.coordinator.process(
            "我上个月吃过的降压药叫什么？",
            session_id=self.session_id,
            user_id="user-a",
        )

        self.assertEqual(result["memory"]["decision"]["scope"], "long_term")
        self.assertEqual(len(self.coordinator.long_term_memory.search_calls), 1)
        call = self.coordinator.long_term_memory.search_calls[0]
        self.assertEqual(call["user_id"], "user-a")
        self.assertEqual(call["exclude_session_id"], self.session_id)
        self.assertIn("historical_cases", self.fake_agent.contexts[-1])


if __name__ == "__main__":
    unittest.main()
