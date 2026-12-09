# CI notes

Running log of every CI (and CI-setup) failure: what broke, why, and the
fix. Newest at the bottom.

## Run it locally (same checks as CI)

```
venv\Scripts\python.exe -m pip install -r requirements-dev.txt   # once
venv\Scripts\ruff.exe check .
venv\Scripts\python.exe -m pytest
```

## How CI works

- Workflow: `.github/workflows/ci.yml`, on pushes to `main` and on pull
  requests. Ubuntu, Python 3.13 (what the dev venv runs).
- Same command locally and in CI: `python -m pytest` (the marker filter
  `not model and not network and not ui` is in `pyproject.toml`'s
  `addopts`), and `ruff check .`.
- CI installs `requirements.txt` minus the desktop/audio packages
  (`customtkinter`, `pillow`, `kokoro-onnx`, `sounddevice`, `soundfile`)
  plus `requirements-dev.txt`. Nothing CI tests imports those; they also
  fail or bloat on a headless runner (`sounddevice` needs PortAudio).
- `tests/conftest.py` gives every test a temp SQLite file and blocks
  outgoing connections (and DNS), including Ollama's port on loopback.

## Log

### Network guard didn't cover DNS (local, while setting up)
- **Symptom:** `test_internet_is_blocked` failed with `socket.gaierror`
  instead of the guard's `RuntimeError`.
- **Cause:** `socket.create_connection` resolves the hostname with
  `getaddrinfo` *before* calling `connect()`, so the lookup went out
  (and failed) before the guard ran.
- **Fix:** the guard also wraps `socket.getaddrinfo`, refusing anything
  but loopback.

### Known, not fixed: two deprecation warnings from TestClient
- **Symptom:** `2 warnings` at the end of every run, both raised inside
  `starlette/testclient.py`: "Using `httpx` with `starlette.testclient` is
  deprecated; install `httpx2`", and an `anyio.abc.BlockingPortal` alias.
- **Cause:** Starlette 1.6 is moving its test client off `httpx`. Library
  code, not MIDAS code.
- **Decision:** leave it. Revisit if a Starlette release turns the warning
  into an error (the API tests would fail loudly, not silently).
