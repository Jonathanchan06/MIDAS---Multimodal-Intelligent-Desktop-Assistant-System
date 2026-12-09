"""FastAPI surface (what the iOS Shortcuts call over Tailscale): token auth
on every route, and each endpoint's happy path with the orchestrator and
live-data calls mocked."""

from unittest.mock import MagicMock

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import config
from server import api
from server.api import create_app
from tools.reminders import add_reminder, get_due_reminders

TOKEN = "test-token"


@pytest.fixture
def orchestrator():
    fake = MagicMock()

    def stream_response(message, history, on_token):
        on_token("hi ")
        on_token("there")
        return "hi there"

    fake.stream_response.side_effect = stream_response
    fake.format_briefing.return_value = "Good morning."
    fake.extract_notification_text.return_value = "Mom: call me"
    return fake


@pytest.fixture
def app(orchestrator, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", TOKEN)
    return create_app(orchestrator)


@pytest.fixture
def client(app):
    return TestClient(app, headers={"X-MIDAS-Token": TOKEN})


def _routes(app):
    return [(method, route.path) for route in app.routes if isinstance(route, APIRoute)
            for method in route.methods]


def test_app_has_routes(app):
    # Guards the parametrized checks below against silently testing nothing.
    assert len(_routes(app)) >= 6


@pytest.mark.parametrize("headers", [{}, {"X-MIDAS-Token": "wrong"}, {"X-MIDAS-Token": ""}])
def test_every_route_rejects_a_missing_or_wrong_token(app, orchestrator, headers):
    anonymous = TestClient(app)
    for method, path in _routes(app):
        response = anonymous.request(method, path, headers=headers)
        assert response.status_code == 401, (method, path)
    # Rejected before any work happens.
    orchestrator.stream_response.assert_not_called()
    orchestrator.extract_notification_text.assert_not_called()


def test_chat(client, orchestrator):
    response = client.post("/chat", json={"message": "hey"})
    assert response.status_code == 200
    assert response.json() == {"response": "hi there"}
    assert orchestrator.stream_response.call_args.args[:2] == ("hey", [])


def test_reminders_round_trip(client):
    created = client.post("/reminders", json={"text": "call mom", "remind_at": "2026-12-01T17:00:00"})
    assert created.status_code == 200
    listed = client.get("/reminders").json()
    assert [r["text"] for r in listed] == ["call mom"]


def test_briefing_trigger(client, orchestrator, monkeypatch):
    # The real run_morning_briefing calls yfinance and RSS feeds.
    monkeypatch.setattr(api, "run_morning_briefing", lambda: {"markets": []})
    response = client.post("/briefing/trigger")
    assert response.json() == {"response": "Good morning."}
    orchestrator.format_briefing.assert_called_once_with({"markets": []})


def test_notification_capture_then_latest(client, orchestrator):
    assert client.get("/notification/latest").json() == {"response": "No captures yet."}

    response = client.post("/notification/capture", content=b"\x89PNG fake image bytes")
    assert response.json() == {"status": "queued"}
    # TestClient runs background tasks before returning.
    orchestrator.extract_notification_text.assert_called_once_with(b"\x89PNG fake image bytes")
    assert client.get("/notification/latest").json() == {"response": "Mom: call me"}


def test_reminders_list_excludes_done_by_default(client):
    add_reminder("old", "2020-01-01T09:00:00")
    get_due_reminders()  # marks "old" done
    assert client.get("/reminders").json() == []
    assert len(client.get("/reminders", params={"include_done": True}).json()) == 1
