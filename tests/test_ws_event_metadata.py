import asyncio

from jarvis.core.events import Event, EventKind
from jarvis.server.ws import _emit_event


def test_tool_result_includes_audit_fields_without_forwarding_arbitrary_payload():
    sent = []

    async def send(message):
        sent.append(message)

    for metadata in ({"denied": True}, {"code_sha256": "b" * 64}):
        event = Event(EventKind.TOOL_RESULT, text="visible", payload={
            "tool": "run_python", "ok": "denied" not in metadata, "internal": "private", **metadata,
        })
        asyncio.run(_emit_event(send, event, {}))
        assert sent[-1] == {
            "type": "tool_result", "tool": "run_python", "text": "visible",
            "ok": "denied" not in metadata, "duration_s": None, **metadata,
        }


def test_info_event_metadata_is_preserved_for_frontend_routing():
    sent = []

    async def send(message):
        sent.append(message)

    event = Event(
        EventKind.INFO,
        text="CRITIC (pass): VERDICT: PASS",
        payload={"agent": "critic", "status": "pass", "review": "VERDICT: PASS"},
    )

    asyncio.run(_emit_event(send, event, {}))

    assert len(sent) == 1
    assert sent[0]["type"] == "info"
    assert sent[0]["agent"] == "critic"
    assert sent[0]["status"] == "pass"
    assert sent[0]["review"] == "VERDICT: PASS"
    assert sent[0]["suppress_chat"] is True
