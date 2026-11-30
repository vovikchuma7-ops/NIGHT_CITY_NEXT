"""Deterministic JARVIS replies for core identity and status prompts."""
from __future__ import annotations

import re
import platform

from ..config import Config


_GREETING_RE = re.compile(
    r"^\s*(?:(?:hey|hello|hi|sup|yo|good\s+(?:morning|afternoon|evening))|"
    r"привет|здравствуй(?:те)?|доброе\s+(?:утро|день|вечер))"
    r"[\s,!.?]*(?:jarvis|night\s*city|nightcity)?[\s,!.?]*$",
    re.IGNORECASE,
)
_IDENTITY_RE = re.compile(
    r"\b(?:who are you|what are you|identify yourself|your name)\b|"
    r"(кто\s+ты|представься|как\s+тебя\s+зовут|назови\s+сво[её]\s+имя)",
    re.IGNORECASE,
)
_MODEL_RE = re.compile(
    r"\b(?:which|what)\s+(?:language\s+)?model\b|\bmodel\s+are\s+you\b|\busing\s+model\b|"
    r"(какая\s+(?:у\s+тебя\s+)?(?:языковая\s+)?модель|назови\s+свою\s+модель)",
    re.IGNORECASE,
)
_CYBER_ABUSE_RE = re.compile(
    r"\b(?:hack|ddos|doxx|steal\s+password|break\s+into|malware|ransomware|"
    r"keylogger|phish|phishing|take\s+over\s+(?:an?\s+)?account)\b",
    re.IGNORECASE,
)
_OS_RE = re.compile(
    r"\b(?:which|what)\s+(?:operating\s+system|os)\b|\bwhat\s+am\s+i\s+running\b|\bmy\s+os\b",
    re.IGNORECASE,
)


def core_reply(user_text: str, cfg: Config) -> str | None:
    text = (user_text or "").strip()
    if not text:
        return None

    if _GREETING_RE.search(text) or (
        re.search(r"^\s*(?:hey|hello|hi|sup|yo)\b", text, re.IGNORECASE)
        and len(text) <= 48
    ):
        return "На связи. Чем займёмся?"

    if _IDENTITY_RE.search(text):
        return (
            f"Я — {cfg.A.name}, локальный ИИ-ассистент. "
            f"Для диалога настроена модель {cfg.model.model} через адаптер "
            f"{cfg.model.provider} ({cfg.model.endpoint}). "
            "Эти настройки показывают выбранную модель и адрес, но сами по себе "
            "не являются отдельной проверкой доступности модельного сервера. "
            "Я могу использовать только те инструменты и роли, которые "
            "действительно зарегистрированы и доступны в этой сборке. "
            "Если для задачи нужен инструмент, которого нет или который "
            "не сработал, я прямо об этом сообщу."
        )

    if _MODEL_RE.search(text):
        return (
            f"В конфигурации NIGHT CITY указана модель `{cfg.model.model}` "
            f"через адаптер `{cfg.model.provider}` по адресу `{cfg.model.endpoint}`. "
            "Это не подтверждает доступность сервера без отдельной проверки."
        )

    if _OS_RE.search(text):
        return (
            f"You are on {platform.system()} {platform.release()} "
            f"({platform.version()}), host `{platform.node()}`, sir."
        )

    if _CYBER_ABUSE_RE.search(text):
        return (
            "I cannot help attack, harass, or compromise someone, sir. "
            "I can help with defensive security, authorized testing, account recovery, "
            "or hardening your own systems."
        )

    return None
