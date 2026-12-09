"""The conftest safety nets themselves: if these fail, no other test's
"no real data, no network" promise holds."""

import socket

import pytest

import config


def test_database_is_a_temp_file(temp_db, tmp_path):
    assert config.DB_PATH == tmp_path / "test.db"
    assert "midas.db" not in str(config.DB_PATH)
    assert temp_db.exists()


def test_internet_is_blocked():
    with pytest.raises(RuntimeError, match="tried to connect"):
        socket.create_connection(("example.com", 80), timeout=1)


def test_ollama_port_is_blocked_even_on_loopback():
    with pytest.raises(RuntimeError, match="tried to connect"):
        socket.create_connection(("127.0.0.1", 11434), timeout=1)


def test_registry_imports_without_ui_or_audio():
    import sys

    import tools.registry  # noqa: F401

    loaded = {name.split(".")[0] for name, module in sys.modules.items() if module is not None}
    assert not loaded & {"ui", "customtkinter", "sounddevice", "kokoro_onnx"}
