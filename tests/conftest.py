"""Shared test setup. Two safety nets apply to every test automatically:

- The database is a fresh temp file per test, never data/midas.db
  (see CLAUDE.md, "Testing without touching real data").
- Outgoing connections fail unless the test is marked `network`. Loopback
  stays open (asyncio and FastAPI's TestClient use it internally) except
  Ollama's port, so a test that accidentally calls a real model fails on
  this laptop too, not only in CI where Ollama doesn't exist.
"""

import socket

import pytest

import config
from core.db import init_db

_OLLAMA_PORT = 11434
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_real_connect = socket.socket.connect
_real_getaddrinfo = socket.getaddrinfo


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    init_db()
    return config.DB_PATH


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    if request.node.get_closest_marker("network"):
        return

    def refuse(address):
        raise RuntimeError(
            f"test tried to connect to {address!r}; mock the call or mark the "
            "test @pytest.mark.network / @pytest.mark.model"
        )

    def guarded_connect(sock, address):
        host, port = (address[0], address[1]) if isinstance(address, tuple) else (address, None)
        if host in _LOOPBACK and port != _OLLAMA_PORT:
            return _real_connect(sock, address)
        refuse(address)

    # DNS lookups happen before connect() and are network traffic too.
    def guarded_getaddrinfo(host, port, *args, **kwargs):
        if host in _LOOPBACK and port != _OLLAMA_PORT:
            return _real_getaddrinfo(host, port, *args, **kwargs)
        refuse((host, port))

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
