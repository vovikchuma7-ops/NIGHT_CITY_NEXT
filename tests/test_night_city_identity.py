import unittest
from types import SimpleNamespace

from jarvis.config import load_config
from jarvis.core.responses import core_reply
from jarvis.agents import build_default_registry
from jarvis.core.orchestrator import Orchestrator


class NightCityIdentityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_russian_identity_reports_configured_local_model(self):
        answer = core_reply(
            "Привет, NIGHT CITY. Представься, назови свою локальную модель и объясни, "
            "какие инструменты тебе доступны. Не выдумывай возможности.",
            self.cfg,
        )
        self.assertIn("NIGHT CITY", answer)
        self.assertIn(self.cfg.model.model, answer)
        self.assertNotIn("J.A.R.V.I.S.", answer)

    def test_russian_greeting_does_not_trigger_tools(self):
        self.assertIn("На связи", core_reply("Привет!", self.cfg))

    def test_live_identity_and_capabilities_are_reported_without_model_guessing(self):
        orch = Orchestrator.__new__(Orchestrator)
        orch.cfg = SimpleNamespace(model=SimpleNamespace(
            model="qwen3:4b", provider="openai_compatible"
        ))
        orch.registry = SimpleNamespace(all_tools=lambda: [
            SimpleNamespace(name="read_file"),
            SimpleNamespace(name="write_file"),
            SimpleNamespace(name="run_python"),
            SimpleNamespace(name="system_status"),
        ])
        orch.agents = build_default_registry(self.cfg)

        answer = orch._self_capability_reply(
            "Привет! Какая модель сейчас отвечает? Назови свои основные возможности. "
            "Отдельно укажи, какие инструменты реально доступны сейчас, а какие отключены."
        )

        self.assertIn("qwen3:4b", answer)
        self.assertIn("openai_compatible", answer)
        self.assertIn("Файлы", answer)
        self.assertIn("Код и разработка", answer)
        self.assertIn("Плагины с зарегистрированными инструментами", answer)
        self.assertIn("Отключены настройкой", answer)
        self.assertIn("11", answer)
        self.assertNotIn("Интернет и поиск", answer)
        self.assertNotIn("Браузер", answer)
        self.assertIn("Голосовые инструменты агента сейчас не зарегистрированы", answer)
        self.assertNotIn("В интерфейсе предусмотрены голосовой ввод", answer)

    def test_identity_helper_ignores_unrelated_questions(self):
        orch = Orchestrator.__new__(Orchestrator)
        self.assertIsNone(orch._self_capability_reply("Привет!"))

    def test_manager_and_critic_are_registered_roles(self):
        names = build_default_registry(self.cfg).names()
        self.assertIn("manager", names)
        self.assertIn("critic", names)


if __name__ == "__main__":
    unittest.main()
