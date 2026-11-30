import unittest

from jarvis.agents.critic import CriticAgent
from jarvis.core.brain import BrainReply
from jarvis.core.orchestrator import Orchestrator


class FakeBrain:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.last_messages = None
        self.last_schemas = None

    async def chat(self, messages, tool_schemas=None):
        self.last_messages = messages
        self.last_schemas = tool_schemas
        if self.error:
            raise self.error
        return self.reply


class CriticReviewTests(unittest.IsolatedAsyncioTestCase):
    def make_orchestrator(self, brain):
        orch = Orchestrator.__new__(Orchestrator)
        orch.brain = brain
        orch._critic_agent = CriticAgent()
        return orch

    async def test_critic_runs_without_tools_and_returns_review(self):
        brain = FakeBrain(BrainReply(text="VERDICT: PASS\nNo unsupported claims."))
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("Проверь ответ", "Готово")

        self.assertIn("VERDICT: PASS", review)
        self.assertEqual(brain.last_schemas, [])
        self.assertIn("USER REQUEST", brain.last_messages[-1]["content"])
        self.assertIn("COMPLETED ANSWER", brain.last_messages[-1]["content"])

    async def test_critic_failure_is_reported_without_losing_original_answer(self):
        brain = FakeBrain(error=RuntimeError("offline"))
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("request", "original answer")

        self.assertTrue(review.startswith("unavailable:"))

    async def test_empty_answer_does_not_call_model(self):
        brain = FakeBrain()
        orch = self.make_orchestrator(brain)

        review = await orch._critic_review("request", "  ")

        self.assertTrue(review.startswith("unavailable:"))
        self.assertIsNone(brain.last_messages)

    async def test_critic_revision_is_tool_free_and_uses_review_findings(self):
        brain = FakeBrain(BrainReply(text="Я отвечаю как qwen3:4b. Тест основного чата пройден."))
        orch = self.make_orchestrator(brain)

        revised = await orch._revise_after_critic(
            "Назови модель и подтверди прохождение теста.",
            "В конфигурации указана openai_compatible.",
            "VERDICT: NEEDS_WORK\nНе названо имя модели и нет прямого ответа.",
        )

        self.assertIn("qwen3:4b", revised)
        self.assertIn("Тест основного чата пройден", revised)
        self.assertEqual(brain.last_schemas, [])
        self.assertIn("QUALITY REVIEW", brain.last_messages[-1]["content"])

    async def test_critic_verdict_is_parsed_after_model_preamble(self):
        brain = FakeBrain(BrainReply(text=(
            "### Expert Review\nOverall assessment\nVERDICT: PASS\nNo issues."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")
        self.assertTrue(event.payload["suppress_chat"])

    async def test_affirmative_prose_review_is_classified_as_pass(self):
        brain = FakeBrain(BrainReply(text=(
            "After review, the assistant's answer is correct and consistent "
            "with the evidence. Verdict: Correct. No issues found."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")
        self.assertTrue(event.payload["suppress_chat"])

    async def test_correct_runtime_disclaimer_does_not_turn_positive_review_into_needs_work(self):
        brain = FakeBrain(BrainReply(text=(
            "I can confirm the assistant's answer is correct and consistent with the evidence. "
            "The model and registered tools match the runtime configuration. "
            "The disclaimer that configuration does not by itself prove external endpoint "
            "reachability is also correct. Verdict: Correct. No issues found."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "pass")

    async def test_prose_review_with_actionable_defect_is_needs_work(self):
        brain = FakeBrain(BrainReply(text=(
            "The answer is mostly correct. However, the model name is missing "
            "and the answer does not identify the provider."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review("request", "answer")

        self.assertEqual(event.payload["status"], "needs_work")

    async def test_critic_cannot_flag_plugin_as_omitted_when_answer_lists_it(self):
        brain = FakeBrain(BrainReply(text=(
            "### Expert Review\nVERDICT: NEEDS_WORK\n"
            "The assistant missed listing vision_tools_optional."
        )))
        orch = self.make_orchestrator(brain)

        event = await orch._emit_critic_review(
            "List plugin statuses",
            "Enabled but without tools: vision_tools_optional and voice_tools_optional.",
        )

        self.assertEqual(event.payload["status"], "pass")
        self.assertIn("contradicted by the completed answer", event.payload["review"])
        self.assertTrue(event.payload["suppress_chat"])

    async def test_critic_revision_keeps_original_answer_on_empty_revision(self):
        brain = FakeBrain(BrainReply(text="  "))
        orch = self.make_orchestrator(brain)

        revised = await orch._revise_after_critic("request", "original answer", "needs work")

        self.assertEqual(revised, "original answer")
        self.assertEqual(brain.last_schemas, [])


if __name__ == "__main__":
    unittest.main()
