from types import SimpleNamespace

from jarvis.core.responses import core_reply
from jarvis.server.routes import _model_configuration_status


def _cfg(endpoint: str, api_key: str = ""):
    return SimpleNamespace(
        model=SimpleNamespace(
            provider="openai_compatible",
            model="qwen3:4b",
            endpoint=endpoint,
            api_key=api_key,
        ),
        A=SimpleNamespace(name="NIGHT CITY"),
    )


def test_local_ollama_is_configured_without_api_key():
    status = _model_configuration_status(_cfg("http://localhost:11434/v1"))

    assert status["configured"] is True
    assert status["local"] is True
    assert status["credentials_configured"] is False
    assert status["reachability_checked"] is False


def test_remote_endpoint_requires_credentials_to_be_marked_configured():
    without_key = _model_configuration_status(_cfg("https://api.example.test/v1"))
    with_key = _model_configuration_status(
        _cfg("https://api.example.test/v1", api_key="configured")
    )

    assert without_key["configured"] is False
    assert with_key["configured"] is True
    assert with_key["reachability_checked"] is False


def test_identity_reply_does_not_claim_endpoint_is_running_from_config_alone():
    answer = core_reply("Кто ты и какая языковая модель сейчас отвечает?", _cfg(
        "http://localhost:11434/v1"
    ))

    assert "Для диалога настроена модель qwen3:4b" in answer
    assert "не являются отдельной проверкой доступности" in answer
    assert "Сейчас запущена модель" not in answer


def test_model_only_reply_does_not_claim_server_is_running():
    answer = core_reply("Какая у тебя модель?", _cfg(
        "http://localhost:11434/v1"
    ))

    assert "В конфигурации NIGHT CITY указана модель" in answer
    assert "не подтверждает доступность сервера" in answer
    assert "Запущена модель" not in answer


def test_greeting_does_not_claim_subsystems_are_ready_without_checks():
    answer = core_reply("Привет", _cfg("http://localhost:11434/v1"))

    assert answer == "На связи. Чем займёмся?"
    assert "системы готовы" not in answer.lower()


def test_russian_language_model_question_uses_configured_model_reply():
    answer = core_reply("Какая языковая модель сейчас отвечает?", _cfg(
        "http://localhost:11434/v1"
    ))

    assert "В конфигурации NIGHT CITY указана модель qwen3:4b" in answer
    assert "не подтверждает доступность сервера" in answer
