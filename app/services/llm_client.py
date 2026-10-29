"""
LLM client.

Optional AI helper for column-semantics and the conversational assistant.
Supports FIVE providers, chosen via LLM_PROVIDER in .env OR set live at runtime
through reconfigure() (used by the /system/llm/configure endpoint and the UI):

  - "groq"      -> Groq (OpenAI-compatible; free tier, fast — great for testing)
  - "openai"    -> OpenAI GPT
  - "anthropic" -> Anthropic Claude (recommended for production quality)
  - "gemini"    -> Google Gemini
  - "mistral"   -> Mistral (OpenAI-compatible API)
  - ""/unset    -> disabled; callers fall back to dictionary + heuristics

Design principle: the LLM is OPTIONAL. If no key is configured, is_enabled()
returns False and everything still works offline.

Runtime reconfiguration:
The user can pick a provider and paste a key from the UI ("AI settings"
panel) or from a notebook (prepro_auto.set_api_key). reconfigure() rebuilds the
underlying SDK client in-memory without restarting the server.
"""

from __future__ import annotations

import json

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)


# Provider registry: SINGLE source of truth for the UI dropdown, the env
# variable name, default model, install hint, and where users get a key.
# Adding a new provider = adding one entry here + one _init_<id> method.
PROVIDERS: dict[str, dict] = {
    "groq": {
        "label": "Groq (free tier, fast)",
        "env_key": "GROQ_API_KEY",
        "env_model": "GROQ_MODEL",
        "default_model": "openai/gpt-oss-120b",
        "install": "pip install groq",
        "signup": "https://console.groq.com",
    },
    "openai": {
        "label": "OpenAI / GPT",
        "env_key": "OPENAI_API_KEY",
        "env_model": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
        "install": "pip install openai",
        "signup": "https://platform.openai.com",
    },
    "anthropic": {
        "label": "Anthropic Claude (production)",
        "env_key": "ANTHROPIC_API_KEY",
        "env_model": "LLM_MODEL",
        "default_model": "claude-sonnet-4-20250514",
        "install": "pip install anthropic",
        "signup": "https://console.anthropic.com",
    },
    "gemini": {
        "label": "Google Gemini",
        "env_key": "GEMINI_API_KEY",
        "env_model": "GEMINI_MODEL",
        "default_model": "gemini-1.5-flash",
        "install": "pip install google-generativeai",
        "signup": "https://aistudio.google.com/app/apikey",
    },
    "mistral": {
        "label": "Mistral",
        "env_key": "MISTRAL_API_KEY",
        "env_model": "MISTRAL_MODEL",
        "default_model": "mistral-small-latest",
        "install": "pip install mistralai",
        "signup": "https://console.mistral.ai",
    },
}


class LLMClient:
    def __init__(self):
        self._client = None
        self._provider = (settings.LLM_PROVIDER or "").lower().strip()
        self._model = ""
        self._enabled = False
        # In-memory key overrides from reconfigure(); fall back to settings if absent.
        self._key_overrides: dict[str, str] = {}
        self._init_client()

    # ── public API ────────────────────────────────────────────────────────

    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def provider(self) -> str:
        return self._provider if self._enabled else "disabled"

    @property
    def model(self) -> str:
        return self._model if self._enabled else ""

    def reconfigure(self, provider: str, api_key: str, model: str | None = None) -> dict:
        """
        Set the active provider and key AT RUNTIME (no restart needed).

        - provider must be one of PROVIDERS or "" to disable.
        - api_key is held in memory only (this method does NOT write to disk;
          .env persistence is a separate optional step done by the API layer).
        - model is optional; the provider default is used otherwise.

        Returns a status dict {ok, provider, model, reason}. The caller (the
        /system/llm/configure endpoint) follows up with a small test call to
        verify the key actually works.
        """
        prov = (provider or "").lower().strip()
        if prov == "":
            self._client = None
            self._provider = ""
            self._model = ""
            self._enabled = False
            return {"ok": True, "provider": "disabled", "model": "", "reason": "AI disabled."}

        if prov not in PROVIDERS:
            return {"ok": False, "provider": prov, "model": "",
                    "reason": f"Unknown provider '{prov}'. Choose one of: {', '.join(PROVIDERS)}."}

        if not api_key or not api_key.strip():
            return {"ok": False, "provider": prov, "model": "",
                    "reason": "API key is empty."}

        # Stash the key in memory under its env-name so the _init_* method picks it up.
        self._key_overrides[PROVIDERS[prov]["env_key"]] = api_key.strip()
        self._provider = prov
        self._client = None
        self._enabled = False
        # Reset on every configuration so another provider's model cannot leak
        # into this one. A blank model selects this provider's configured default.
        self._model = (model or "").strip()
        self._init_client()
        if not self._enabled:
            spec = PROVIDERS[prov]
            return {"ok": False, "provider": prov, "model": "",
                    "reason": f"Could not initialise {spec['label']}. "
                              f"Is the SDK installed? ({spec['install']})"}
        return {"ok": True, "provider": prov, "model": self._model,
                "reason": "Configured. Verifying with a test call…"}

    def verify(self) -> dict:
        """Make a tiny, cheap test call to confirm the key actually works."""
        if not self._enabled:
            return {"ok": False, "reason": "LLM is not enabled."}
        try:
            out = self._request_json(
                "You return strict JSON only.",
                'Reply with the JSON object {"ok": true} and nothing else.',
                max_tokens=1024,
            )
            if isinstance(out, dict) and out.get("ok") is True:
                return {"ok": True, "provider": self._provider, "model": self._model}
            return {"ok": False, "reason": "The provider replied, but did not return the expected verification object {\"ok\": true}."}
        except json.JSONDecodeError:
            return {"ok": False, "reason": "The provider replied, but its test response was not valid JSON. Check the selected model's JSON capabilities."}
        except Exception as e:  # noqa: BLE001
            detail = str(e)
            for spec in PROVIDERS.values():
                key = self._key(spec["env_key"])
                if key:
                    detail = detail.replace(key, "[redacted]")
            return {"ok": False, "reason": f"Test call failed for {self._provider}/{self._model}: {detail}"}

    # ── prompting ─────────────────────────────────────────────────────────

    def complete_json(self, system: str, user: str, max_tokens: int = 2000) -> dict | list | None:
        """Send a prompt and parse the response as JSON; None on any failure."""
        if not self._enabled:
            return None
        try:
            return self._request_json(system, user, max_tokens)
        except Exception as e:  # noqa: BLE001
            log.warning(f"LLM call failed, falling back: {e}")
            return None

    def _request_json(self, system: str, user: str, max_tokens: int) -> dict | list:
        """Request JSON without swallowing provider errors during verification."""
        if self._provider in ("groq", "openai", "mistral"):
            text = self._call_openai_compatible(system, user, max_tokens)
        elif self._provider == "gemini":
            text = self._call_gemini(system, user, max_tokens)
        else:
            text = self._call_anthropic(system, user, max_tokens)
        text = text.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(text)

    # ── per-provider init ─────────────────────────────────────────────────

    def _key(self, env_name: str) -> str:
        """Read a key from runtime override first, then settings."""
        if env_name in self._key_overrides:
            return self._key_overrides[env_name]
        return getattr(settings, env_name, "") or ""

    def _init_client(self) -> None:
        try:
            if self._provider == "groq":         self._init_groq()
            elif self._provider == "openai":     self._init_openai()
            elif self._provider == "anthropic":  self._init_anthropic()
            elif self._provider == "gemini":     self._init_gemini()
            elif self._provider == "mistral":    self._init_mistral()
            else:
                log.info("LLM disabled (LLM_PROVIDER not set).")
        except Exception as e:  # noqa: BLE001
            log.warning(f"LLM init failed: {e}. Falling back to dictionary.")

    def _init_groq(self) -> None:
        key = self._key("GROQ_API_KEY")
        if not key:
            log.info("Groq: no key — disabled."); return
        from groq import Groq
        self._client = Groq(api_key=key)
        self._model = self._model or settings.GROQ_MODEL or PROVIDERS["groq"]["default_model"]
        self._enabled = True
        log.info(f"LLM enabled via Groq: model={self._model}")

    def _init_openai(self) -> None:
        key = self._key("OPENAI_API_KEY")
        if not key:
            log.info("OpenAI: no key — disabled."); return
        from openai import OpenAI
        self._client = OpenAI(api_key=key)
        self._model = self._model or settings.OPENAI_MODEL or PROVIDERS["openai"]["default_model"]
        self._enabled = True
        log.info(f"LLM enabled via OpenAI: model={self._model}")

    def _init_anthropic(self) -> None:
        key = self._key("ANTHROPIC_API_KEY")
        if not key:
            log.info("Anthropic: no key — disabled."); return
        import anthropic
        self._client = anthropic.Anthropic(api_key=key)
        self._model = self._model or settings.LLM_MODEL or PROVIDERS["anthropic"]["default_model"]
        self._enabled = True
        log.info(f"LLM enabled via Anthropic: model={self._model}")

    def _init_gemini(self) -> None:
        key = self._key("GEMINI_API_KEY")
        if not key:
            log.info("Gemini: no key — disabled."); return
        import google.generativeai as genai
        genai.configure(api_key=key)
        self._model = self._model or getattr(settings, "GEMINI_MODEL", "") or PROVIDERS["gemini"]["default_model"]
        self._client = genai.GenerativeModel(self._model)
        self._enabled = True
        log.info(f"LLM enabled via Gemini: model={self._model}")

    def _init_mistral(self) -> None:
        key = self._key("MISTRAL_API_KEY")
        if not key:
            log.info("Mistral: no key — disabled."); return
        # Mistral SDK is OpenAI-compatible at the call level; the new mistralai
        # client exposes .chat.complete() — we adapt to the OpenAI shape used
        # below by calling through the SDK in _call_openai_compatible's path.
        from mistralai import Mistral
        self._client = Mistral(api_key=key)
        self._model = self._model or getattr(settings, "MISTRAL_MODEL", "") or PROVIDERS["mistral"]["default_model"]
        self._enabled = True
        log.info(f"LLM enabled via Mistral: model={self._model}")

    # ── per-provider call ─────────────────────────────────────────────────

    def _call_openai_compatible(self, system: str, user: str, max_tokens: int) -> str:
        # Groq + OpenAI use the same .chat.completions.create() shape.
        # Mistral SDK uses .chat.complete() with the same messages structure.
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self._provider == "mistral":
            resp = self._client.chat.complete(model=self._model, max_tokens=max_tokens, messages=messages)
        else:
            resp = self._client.chat.completions.create(
                model=self._model, max_tokens=max_tokens, messages=messages,
            )
        return resp.choices[0].message.content or ""

    def _call_anthropic(self, system: str, user: str, max_tokens: int) -> str:
        resp = self._client.messages.create(
            model=self._model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    def _call_gemini(self, system: str, user: str, max_tokens: int) -> str:
        # Gemini doesn't have a separate system-role field; fold it into the prompt.
        resp = self._client.generate_content(
            f"{system}\n\n{user}",
            generation_config={"max_output_tokens": max_tokens},
        )
        return (resp.text or "").strip()


# Singleton, created once at import. Reconfigurable at runtime via .reconfigure().
llm = LLMClient()

# Backward-compatible alias.
llm_client = llm
