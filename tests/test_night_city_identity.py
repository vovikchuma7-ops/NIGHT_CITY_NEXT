import unittest

from jarvis.config import load_config
from jarvis.core.responses import core_reply
from jarvis.agents import build_default_registry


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

    def test_manager_and_critic_are_registered_roles(self):
        names = build_default_registry(self.cfg).names()
        self.assertIn("manager", names)
        self.assertIn("critic", names)


if __name__ == "__main__":
    unittest.main()
