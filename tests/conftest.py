"""
Pytest configuration shared by all test modules.

The key job here: make sure the database tables exist before any test runs.

FastAPI's TestClient does NOT fire the app's lifespan startup event unless it is
used as a context manager (`with TestClient(app) as c:`). Our tests create the
client at module level, so the lifespan never runs and the tables would be
missing. This fixture calls init_db() once at the start of the session so every
endpoint test has its tables, with or without a pre-existing prepro_auto.db file.
"""

import pytest

from app.db.session import init_db


@pytest.fixture(scope="session", autouse=True)
def _ensure_database_tables():
    """Create all tables once before the test session starts."""
    init_db()
    yield


@pytest.fixture(autouse=True)
def _force_llm_disabled(monkeypatch):
    """
    Make the test suite deterministic regardless of what LLM_PROVIDER / API key
    is configured in the developer's .env. Several tests assert the AI features
    degrade gracefully (ok: False) when no LLM is available; if a live key is
    present those tests would otherwise flip to ok: True and 'fail'. Forcing
    is_enabled() to return False here tests the offline fallback path every time,
    no matter the environment. (For LIVE AI use, run the app normally, not pytest.)
    """
    try:
        from app.services.llm_client import llm
        monkeypatch.setattr(llm, "is_enabled", lambda: False)
    except Exception:  # noqa: BLE001 - if the client shape changes, don't block tests
        pass
    yield
