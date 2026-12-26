"""
PrePro Auto FastAPI application entry point.

Run locally (no Docker):
    uvicorn app.main:app --reload --port 8000

Then open:
    http://localhost:8000/docs        (interactive API docs)
    http://localhost:8000/api/v1/health
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.db.session import init_db

# Import models so Base.metadata is populated before create_all().
import app.models  # noqa: F401

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ────────────────────────────────────────────
    setup_logging()
    log.info(f"Starting {settings.APP_NAME} ({settings.APP_ENV})")

    # For local/dev we auto-create tables. In production you use Alembic
    # migrations instead (see scripts/ and alembic/ in later weeks).
    if settings.DATABASE_URL.startswith("sqlite"):
        init_db()
        log.info("SQLite tables ensured via init_db()")

    yield

    # ── Shutdown ───────────────────────────────────────────
    log.info("Shutting down PrePro Auto")


app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description="AI-powered tabular dataset preprocessing with human-in-the-loop.",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

# CORS: allow the local React frontend (Week 10) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_PREFIX)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Catch-all so an unexpected error returns clean JSON instead of leaking a
    stack trace to the client. The full error is still logged server-side.
    (HTTPException and validation errors are handled by FastAPI as usual.)
    """
    log.exception(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please check the server logs."},
    )


@app.get("/")
def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "review_ui": "/review",
        "workbench_ui": "/workbench",
        "health": f"{settings.API_PREFIX}/health",
        "max_upload_mb": settings.MAX_UPLOAD_MB,
        "effective_max_upload_mb": settings.effective_max_upload_mb,
        "memory_limits": settings.memory_limits,
    }


_WEB_DIR = Path(__file__).parent / "web"


_NO_CACHE = {
    # Stop the browser from serving a stale workbench HTML after a release.
    # The page is small (~50 KB) so re-downloading on every visit is cheap and
    # avoids the "I extracted the new zip but the UI still looks old" trap.
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.get("/review", include_in_schema=False)
def review_ui():
    """Serve the minimal human-in-the-loop decision review page (Week 10)."""
    return FileResponse(_WEB_DIR / "review.html", headers=_NO_CACHE)


@app.get("/workbench", include_in_schema=False)
def workbench_ui():
    """Serve the full developer workbench: guided upload→profile→clean→export."""
    return FileResponse(_WEB_DIR / "workbench.html", headers=_NO_CACHE)


@app.get("/forecast-report", include_in_schema=False)
def forecast_report_ui(job: str = ""):
    """Chart and metrics page of a forecasting job (?job=<id>)."""
    return FileResponse(_WEB_DIR / "forecast_report.html", headers=_NO_CACHE)


@app.get("/train", include_in_schema=False)
def train_ui(job: str = ""):
    """The standalone training page predates the phased workflow (split ->
    candidates -> tuning -> selection -> evaluation) and showed the old
    single-shot flow — outdated numbers presented confidently are worse than a
    redirect. Old bookmarks land on the workbench's Train step instead."""
    from fastapi.responses import RedirectResponse
    suffix = f"?job={job}" if job else ""
    return RedirectResponse(url=f"/workbench{suffix}", status_code=307)


@app.get("/vendor/plotly.js", include_in_schema=False)
def vendor_plotly():
    """The vendored Plotly basic bundle (~1 MB, MIT). Served locally so the
    evaluation charts work fully offline — no CDN at runtime. Loaded lazily by
    the workbench only when the Phase-5 report is first rendered. Versioned
    content, so (unlike the HTML) it is safe to let the browser cache it."""
    return FileResponse(_WEB_DIR / "vendor" / "plotly-basic.min.js",
                        media_type="application/javascript",
                        headers={"Cache-Control": "public, max-age=86400"})
