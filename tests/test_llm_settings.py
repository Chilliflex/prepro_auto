"""Custom model configuration, provider switching, and truthful verification."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.services.llm_client import LLMClient, PROVIDERS, llm

client = TestClient(app)
ENDPOINT = "/api/v1/system/llm/configure"


@pytest.fixture
def sdk_stubs(monkeypatch):
    # SDK construction and all verification requests stay offline.
    factory = lambda **kwargs: object()
    for module, constructor in [("groq", "Groq"), ("openai", "OpenAI"),
                                ("anthropic", "Anthropic"), ("mistralai", "Mistral")]:
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{constructor: factory}))
    google = ModuleType("google")
    genai = ModuleType("google.generativeai")
    genai.configure = lambda **kwargs: None
    genai.GenerativeModel = lambda model: object()
    google.generativeai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.generativeai", genai)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "")


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_each_provider_uses_the_custom_model_and_resets_to_its_own_default(provider, sdk_stubs, monkeypatch):
    default = f"{provider}-configured-default"
    monkeypatch.setattr(settings, PROVIDERS[provider]["env_model"], default)
    instance = LLMClient()
    result = instance.reconfigure(provider, "test-key", model="  custom/model-id  ")
    assert result["ok"] is True
    assert instance.model == "custom/model-id"
    instance.reconfigure(provider, "test-key", model="   ")
    assert instance.model == default


def test_switching_provider_does_not_keep_the_previous_model(sdk_stubs, monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_MODEL", "gpt-test-default")
    instance = LLMClient()
    instance.reconfigure("groq", "test-key", model="groq-only-model")
    instance.reconfigure("openai", "test-key")
    assert instance.provider == "openai"
    assert instance.model == "gpt-test-default"


def fake_configuration(monkeypatch):
    calls = []
    def configure(provider, api_key, model=None):
        calls.append({"provider": provider, "api_key": api_key, "model": model})
        return {"ok": True, "provider": provider, "model": model or PROVIDERS[provider]["default_model"]}
    monkeypatch.setattr(llm, "reconfigure", configure)
    monkeypatch.setattr(llm, "verify", lambda: {"ok": True})
    return calls


@pytest.mark.parametrize("provider", list(PROVIDERS))
def test_api_passes_ui_model_to_provider_without_writing_env(provider, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = fake_configuration(monkeypatch)
    response = client.post(ENDPOINT, json={
        "provider": provider, "api_key": "test-key", "model": "  chosen-model  ",
    })
    assert response.status_code == 200
    assert calls[0]["model"] == "chosen-model"
    assert response.json()["model"] == "chosen-model"
    assert response.json()["verified"] is True
    assert response.json()["persisted"] is False
    assert not (tmp_path / ".env").exists()


def test_verified_persistence_saves_effective_model_and_preserves_other_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    env = tmp_path / ".env"
    env.write_text("# Keep this comment\nDEBUG=false\nGROQ_MODEL=old-model\nOTHER=unchanged\n", encoding="utf-8")
    fake_configuration(monkeypatch)
    result = client.post(ENDPOINT, json={
        "provider": "groq", "api_key": "test-key", "model": "chosen-model", "persist": True,
    }).json()
    assert result["persisted"] is True
    text = env.read_text(encoding="utf-8")
    assert "GROQ_MODEL=chosen-model\n" in text
    assert "GROQ_API_KEY=test-key\n" in text
    assert "LLM_PROVIDER=groq\n" in text
    assert "# Keep this comment\nDEBUG=false\n" in text
    assert "OTHER=unchanged\n" in text


def test_absent_env_is_not_reported_as_saved(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fake_configuration(monkeypatch)
    result = client.post(ENDPOINT, json={
        "provider": "groq", "api_key": "test-key", "model": "chosen-model", "persist": True,
    }).json()
    assert result["ok"] is True
    assert result["persisted"] is False
    assert "memory only" in result["persist_error"]


def test_failed_verification_does_not_persist(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fake_configuration(monkeypatch)
    monkeypatch.setattr(llm, "verify", lambda: {"ok": False, "reason": "Model unavailable"})
    result = client.post(ENDPOINT, json={
        "provider": "groq", "api_key": "test-key", "model": "missing-model", "persist": True,
    }).json()
    assert result["ok"] is False
    assert result["reason"] == "Model unavailable"
    assert not (tmp_path / ".env").exists()


@pytest.mark.parametrize("model", ["id\nOTHER=bad", "id\x00", "x" * 257])
def test_invalid_model_cannot_inject_env_lines(model):
    assert client.post(ENDPOINT, json={
        "provider": "groq", "api_key": "test-key", "model": model,
    }).status_code == 422


def _verification_client():
    instance = object.__new__(LLMClient)
    instance._enabled = True
    instance._provider = "groq"
    instance._model = "test-model"
    instance._key_overrides = {"GROQ_API_KEY": "secret-test-key"}
    return instance


def test_verify_preserves_provider_failure_and_redacts_key(monkeypatch):
    instance = _verification_client()
    def unavailable(*args, **kwargs):
        raise RuntimeError("Model retired; request used secret-test-key")
    monkeypatch.setattr(instance, "_call_openai_compatible", unavailable)
    result = instance.verify()
    assert result["ok"] is False
    assert "Model retired" in result["reason"]
    assert "secret-test-key" not in result["reason"]
    assert "[redacted]" in result["reason"]
    # Normal feature calls retain their offline fallback contract.
    assert instance.complete_json("system", "user") is None


def test_verification_budget_allows_more_than_twenty_tokens(monkeypatch):
    instance = _verification_client()
    def reply(system, user, max_tokens):
        assert max_tokens >= 1024
        return '```json\n{"ok": true}\n```'
    monkeypatch.setattr(instance, "_call_openai_compatible", reply)
    assert instance.verify()["ok"] is True


def test_verify_distinguishes_malformed_json_from_api_failure(monkeypatch):
    instance = _verification_client()
    monkeypatch.setattr(instance, "_call_openai_compatible", lambda *args: "not JSON")
    result = instance.verify()
    assert result["ok"] is False
    assert "not valid JSON" in result["reason"]
