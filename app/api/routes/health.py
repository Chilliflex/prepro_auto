"""
Health check route.

GET /api/v1/health
    Confirms the app is up and reports which database and storage backend
    are in use. Useful for Docker healthchecks and quick sanity checks.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.schemas.job import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    # Verify DB connectivity with a trivial query.
    db_ok = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception as e:  # noqa: BLE001
        db_ok = f"error: {e}"

    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        database=db_ok,
        storage_backend=settings.STORAGE_BACKEND,
    )


@router.get("/system/limits")
def system_limits():
    """
    Live, machine-specific memory limits. The UI polls this so the displayed
    upload limit reflects CURRENT available RAM in real time (it changes as the
    machine gets busier or freer).
    """
    from app.core.memory import estimate_limits
    return estimate_limits()


@router.get("/system/llm")
def system_llm():
    """
    Report the available LLM providers and which one is active. The UI uses
    this to populate the "AI settings" panel; the notebook helper uses it to
    show users their options.
    """
    from app.services.llm_client import llm, PROVIDERS
    from app.core.config import settings
    options = []
    for pid, spec in PROVIDERS.items():
        options.append({
            "id": pid,
            "label": spec["label"],
            "env_key": spec["env_key"],
            "default_model": spec["default_model"],
            "configured_model": getattr(settings, spec["env_model"], "") or spec["default_model"],
            "install": spec["install"],
            "signup": spec["signup"],
            "key_set": bool(getattr(settings, spec["env_key"], "")) or bool(
                llm._key_overrides.get(spec["env_key"])  # runtime-set key counts
            ),
        })
    return {
        "active_provider": llm.provider,
        "active_model": llm.model,
        "enabled": llm.is_enabled(),
        "options": options,
    }


class LLMConfigureRequest(BaseModel):
    provider: str       # one of the IDs from /system/llm options, or "" to disable
    api_key: str = ""
    model: str | None = Field(default=None, max_length=256)
    persist: bool = False   # write to .env so it survives restart (local-only convenience)

    @field_validator("model")
    @classmethod
    def normalise_model(cls, value):
        if value is None:
            return None
        value = value.strip()
        if any(ord(char) < 32 for char in value):
            raise ValueError("Model name must be a single line without control characters.")
        return value or None


@router.post("/system/llm/configure")
def system_llm_configure(req: LLMConfigureRequest):
    """
    Set the active LLM provider + key AT RUNTIME (no server restart).

    By default the key is held in memory only (lost on restart) — this is the
    safest default. Pass persist=true to ALSO write it to the .env file for
    local convenience. Persistence is suitable for single-user local installs
    only; a hosted multi-user deployment must keep persist=false.

    The endpoint verifies the key with a tiny test call before returning ok=true,
    so the user knows immediately whether their key works.
    """
    from app.services.llm_client import llm, PROVIDERS

    result = llm.reconfigure(provider=req.provider, api_key=req.api_key, model=req.model)
    if not result["ok"]:
        return result | {"verified": False}

    # If disabling, skip verification (nothing to call).
    if result["provider"] == "disabled":
        return result | {"verified": True}

    # Verify with a small test call.
    v = llm.verify()
    result["verified"] = bool(v.get("ok"))
    if not v.get("ok"):
        result["ok"] = False
        result["reason"] = v.get("reason", "Verification call failed.")
        return result

    # Optionally persist to .env (local convenience). Only does anything
    # when the .env file exists in the project root; never creates one.
    if req.persist:
        try:
            provider = result["provider"]
            spec = PROVIDERS[provider]
            result["persisted"] = _persist_to_env(
                provider, req.api_key.strip(), spec["env_key"],
                spec["env_model"], result["model"],
            )
            if not result["persisted"]:
                result["persist_error"] = ".env does not exist. Settings are active in memory only."
        except Exception as e:  # noqa: BLE001
            result["persisted"] = False
            result["persist_error"] = f"Could not write to .env: {e}"
    else:
        result["persisted"] = False
    return result


def _persist_to_env(provider: str, api_key: str, env_key_name: str,
                    env_model_name: str, model: str) -> bool:
    """
    Update the provider, key, and effective model in an existing .env file.
    Leaves unrelated lines alone. Returns False if no .env exists.
    """
    from pathlib import Path
    env_path = Path(".env")
    if not env_path.exists():
        return False
    lines = env_path.read_text(encoding="utf-8").splitlines()
    targets = {"LLM_PROVIDER": provider, env_key_name: api_key, env_model_name: model}
    written = {k: False for k in targets}
    out = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#") or "=" not in stripped:
            out.append(line); continue
        name = stripped.split("=", 1)[0].strip()
        if name in targets:
            out.append(f"{name}={targets[name]}")
            written[name] = True
        else:
            out.append(line)
    for name, val in targets.items():
        if not written[name]:
            out.append(f"{name}={val}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return True
