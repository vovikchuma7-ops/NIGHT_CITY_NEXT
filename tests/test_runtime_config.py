from types import SimpleNamespace

from jarvis.config import VoiceConfig
from jarvis.core.model_capabilities import model_supports_vision
from jarvis.core.responses import core_reply
from jarvis.server.routes import (
    TTSBody,
    _agent_runtime_info,
    _filter_whisper_hallucination,
    _model_configuration_status,
)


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


def test_web_search_and_browser_tools_are_enabled_for_default_setup():
    from jarvis.config import load_config

    cfg = load_config()
    assert cfg.plugins["web_tools"].enabled is True
    assert cfg.plugins["browser_tools"].enabled is True


def test_config_accepts_explicit_cli_path(tmp_path):
    from jarvis.config import load_config
    from jarvis.main import parse_args

    profile = tmp_path / "model profile.yaml"
    profile.write_text("model:\n  model: qwen3.5:4b\n", encoding="utf-8")

    args = parse_args(["--config", str(profile)])
    assert load_config(args.config).model.model == "qwen3.5:4b"


def test_enabled_web_plugins_register_their_tools():
    from jarvis.config import load_config
    from jarvis.plugins.registry import PluginRegistry

    cfg = load_config()
    registry = PluginRegistry(cfg)
    registry.load_all()
    names = {tool.name for tool in registry.all_tools()}

    assert "web_search" in names
    assert "web_fetch" in names
    assert "browser_open" in names
    assert "browser_current" in names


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

    assert "В конфигурации NIGHT CITY указана модель `qwen3:4b`" in answer
    assert "не подтверждает доступность сервера" in answer


def test_agent_api_distinguishes_policy_from_live_tool_availability():
    available = {"read_file", "write_file"}
    code = _agent_runtime_info(
        SimpleNamespace(
            name="code",
            description="Writes and debugs code.",
            tool_allowlist=["read_file", "write_file", "run_python"],
        ),
        available,
    )
    vision = _agent_runtime_info(
        SimpleNamespace(
            name="vision",
            description="Image analysis.",
            tool_allowlist=["screenshot"],
        ),
        available,
    )
    manager = _agent_runtime_info(
        SimpleNamespace(
            name="manager",
            description="Plans work.",
            tool_allowlist=[],
        ),
        available,
    )
    executor = _agent_runtime_info(
        SimpleNamespace(
            name="executor",
            description="Executes plans.",
            tool_allowlist=None,
        ),
        available,
    )

    assert code["tools"] == ["read_file", "write_file", "run_python"]
    assert code["available_tools"] == ["read_file", "write_file"]
    assert code["tools_ready"] is True
    assert vision["tools_ready"] is False
    assert vision["available_tools"] == []
    assert manager["access"] == "reasoning_only"
    assert manager["tools_ready"] is True
    assert executor["access"] == "unrestricted"
    assert executor["available_tools"] == ["read_file", "write_file"]


def test_voice_fallback_defaults_to_russian_female():
    assert VoiceConfig().edge_voice == "ru-RU-SvetlanaNeural"
    assert TTSBody(text="test").voice == "ru-RU-SvetlanaNeural"


def test_local_stt_filter_drops_common_russian_whisper_outros():
    assert _filter_whisper_hallucination("Спасибо за просмотр") == ""
    assert _filter_whisper_hallucination("Подписывайтесь на канал") == ""
    assert _filter_whisper_hallucination("Хм...") == ""
    assert _filter_whisper_hallucination("Запусти Ollama") == "Запусти Ollama"


def test_vision_capability_detection_is_conservative():
    assert model_supports_vision("qwen3-vl:4b") is True
    assert model_supports_vision(" Qwen3.5:4B ") is True
    assert model_supports_vision("qwen3.5:4b-text-only") is False
    assert model_supports_vision("llava:7b") is True
    assert model_supports_vision("qwen3:4b") is False
    assert model_supports_vision("unknown-local-model") is False
