"""Orchestrator with a fake Ollama client: router fallbacks, the
extraction prompt, and full message -> route -> extract -> guard -> tool
dispatch. No model runs; the fake returns canned responses in order.
"""

import json
from datetime import datetime
from types import SimpleNamespace

import pytest

import config
from core.orchestrator import Orchestrator, build_extraction_messages
from tools.registry import TOOL_REGISTRY
from tools.reminders import ADD_REMINDER_SCHEMA, add_reminder, list_reminders
from tools.wardrobe import list_wardrobe_items


def _reply(content):
    return SimpleNamespace(message=SimpleNamespace(content=content))


class FakeOllama:
    """Stands in for ollama.Client. Each chat() call pops the next canned
    reply: a string (non-streaming) or a list of strings (streamed tokens),
    or an Exception to raise. Calls are recorded for inspection."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if kwargs.get("stream"):
            return iter([_reply(token) for token in reply])
        return _reply(reply)


def make(*replies):
    orchestrator = Orchestrator(tool_registry=TOOL_REGISTRY)
    orchestrator.client = FakeOllama(*replies)
    return orchestrator


# --- the registry itself ------------------------------------------------------

def test_every_tool_has_a_unique_route_and_a_formatter():
    routes = [entry["route"] for entry in TOOL_REGISTRY.values()]
    assert len(routes) == len(set(routes))
    assert "chat" not in routes  # reserved for the static fallback route
    for name, entry in TOOL_REGISTRY.items():
        assert entry["schema"]["function"]["description"], name
        assert "describe" in entry or "speak_prose" in entry, name


def test_router_sees_every_route():
    names = {r["name"] for r in make()._routes}
    assert names == {"chat", *(e["route"] for e in TOOL_REGISTRY.values())}


# --- route(): never blocks a reply --------------------------------------------

def test_route_returns_a_known_label():
    assert make('{"route": "list_reminders"}').route("what are my reminders", []) == "list_reminders"


@pytest.mark.parametrize(
    "reply",
    [
        '{"route": "launch_rockets"}',  # not a real route
        '{"route": ',                   # truncated JSON
        '["list_reminders"]',           # valid JSON, wrong shape
        "",
        ConnectionError("ollama is down"),
    ],
)
def test_route_falls_back_to_chat(reply):
    assert make(reply).route("hi", []) == "chat"


def test_route_sends_history_to_the_router():
    orchestrator = make('{"route": "chat"}')
    history = [{"role": "assistant", "content": "Want me to delete the dentist reminder?"}]
    orchestrator.route("yes do it", history)
    prompt = orchestrator.client.calls[0]["messages"][0]["content"]
    assert "delete the dentist reminder" in prompt and "yes do it" in prompt
    assert orchestrator.client.calls[0]["model"] == config.ROUTER_MODEL


# --- extraction prompt ----------------------------------------------------------

def test_extraction_prompt_contains_field_descriptions():
    # Putting the schema in the prompt took extraction from 59% to 95%:
    # Ollama's `format` constrains the grammar but never shows the model
    # a field description. Losing this would silently undo that.
    fn = ADD_REMINDER_SCHEMA["function"]
    now = datetime(2026, 11, 25, 10, 0)
    messages = build_extraction_messages(fn, "remind me tomorrow at 8", [], now=now)
    system = messages[0]["content"]
    assert fn["parameters"]["properties"]["time"]["description"] in system
    # `now` goes last so the per-tool prefix stays cacheable.
    assert system.rstrip().endswith("2026-11-25T10:00:00.")
    assert messages[-1] == {"role": "user", "content": "remind me tomorrow at 8"}


def test_bound_strings_caps_free_text_only():
    schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "day": {"type": "string", "enum": ["today", "tomorrow"]},
            "names": {"type": "array", "items": {"type": "string"}},
            "short": {"type": "string", "maxLength": 5},
        },
    }
    bounded = Orchestrator._bound_strings(schema)["properties"]
    cap = config.EXTRACTION_MAX_STRING_LENGTH
    assert bounded["text"]["maxLength"] == cap
    assert bounded["names"]["items"]["maxLength"] == cap
    assert "maxLength" not in bounded["day"]
    assert bounded["short"]["maxLength"] == 5
    assert "maxLength" not in schema["properties"]["text"]  # original untouched


# --- full dispatch ---------------------------------------------------------------

def _send(orchestrator, text, history=()):
    shown, spoken = [], []
    result = orchestrator.stream_response(text, list(history), shown.append, on_speech=spoken.append)
    return result, shown, spoken


def test_delete_reminder_by_name_end_to_end():
    add_reminder("dentist appointment", "2026-12-01T17:00:00")
    add_reminder("call mom", "2026-12-01T18:00:00")
    orchestrator = make('{"route": "delete_reminder"}', '{"reminders": ["dentist"]}')

    result, shown, spoken = _send(orchestrator, "cancel my dentist reminder")

    assert result == 'Deleted reminder: "dentist appointment".'
    assert shown == spoken == [result]
    assert [r["text"] for r in list_reminders()] == ["call mom"]
    extraction = orchestrator.client.calls[1]
    assert extraction["model"] == config.EXTRACTION_MODEL
    assert extraction["format"]["properties"]["reminders"]["items"]["maxLength"]


def test_truncated_extraction_deletes_nothing():
    add_reminder("dentist appointment", "2026-12-01T17:00:00")
    orchestrator = make('{"route": "delete_reminder"}', '{"reminders": ["dent')

    result, _, _ = _send(orchestrator, "cancel my dentist reminder")

    assert "Didn't delete anything" in result
    assert len(list_reminders()) == 1


def test_misrouted_add_writes_nothing():
    # Incident: "list wardrobe now" -> add_wardrobe_item, and extraction
    # copied items out of history. Now a harmless no-op.
    copied = {"items": [{"category": "top", "name": "grey hoodie"},
                        {"category": "outerwear", "name": "navy peacoat"}]}
    history = [{"role": "assistant", "content": "You have: grey hoodie, navy peacoat."}]
    orchestrator = make('{"route": "add_wardrobe_item"}', json.dumps(copied))

    result, _, _ = _send(orchestrator, "list wardrobe now", history)

    assert "couldn't pick out an item" in result
    assert list_wardrobe_items() == []


def test_list_tool_shows_full_text_but_speaks_a_summary():
    for i in range(4):
        add_reminder(f"task {i}", f"2026-12-0{i + 1}T09:00:00")
    # list_reminders has no required arguments: no extraction call at all.
    orchestrator = make('{"route": "list_reminders"}')

    result, shown, spoken = _send(orchestrator, "what are my reminders")

    assert result.startswith("Your reminders:") and "task 3" in result
    assert spoken == ["You have 4 reminders. Next up: task 0; task 1. The rest are on screen."]
    assert len(orchestrator.client.calls) == 1


def test_chat_streams_tokens_to_screen_and_speech():
    orchestrator = make('{"route": "chat"}', ["Hello", " there", "!"])

    result, shown, spoken = _send(orchestrator, "hey")

    assert result == "Hello there!"
    assert shown == spoken == ["Hello", " there", "!"]
    chat_call = orchestrator.client.calls[1]
    assert chat_call["model"] == config.ORCHESTRATOR_MODEL
    assert chat_call["think"] == config.ORCHESTRATOR_THINK
