"""
Database engine and session management.

We use SQLAlchemy 2.0 style. The engine adapts automatically:
  - SQLite (local, no Docker): needs check_same_thread=False
  - Postgres (Docker/prod): standard connection pool

Usage in FastAPI routes (dependency injection):

    from app.db.session import get_db

    @router.get("/something")
    def handler(db: Session = Depends(get_db)):
        ...
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

from app.core.config import settings


# SQLite requires a special connect arg to work across threads
# (FastAPI + Celery use multiple threads).
connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,   # checks connection health before using it
    echo=False,           # set True to see every SQL statement (debugging)
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base class all ORM models inherit from."""
    pass


# Columns added after the first release. `create_all` only creates missing
# TABLES — it never alters an existing one — so a database created by an earlier
# version would keep working until the first query touched the new column and
# failed. Each entry is applied only when genuinely absent, so this is safe to
# run on every startup and on a fresh database alike.
_ADDED_COLUMNS: list[tuple[str, str, str]] = [
    # (table, column, SQL type)
    ("transformation_log", "snapshot_version", "INTEGER"),
    ("pipeline_jobs", "dataset_type", "VARCHAR(16) DEFAULT 'tabular'"),
    ("pipeline_jobs", "ts_meta", "JSON"),
]


def _ensure_added_columns() -> None:
    """Add post-release columns to an existing database, idempotently."""
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    for table, column, sql_type in _ADDED_COLUMNS:
        if table not in existing_tables:
            continue                      # create_all just made it, fully formed
        present = {c["name"] for c in inspector.get_columns(table)}
        if column in present:
            continue
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))


def _ensure_forecast_unique_key() -> None:
    """forecast_records' unique key grew a column (horizon_steps) when
    zero-shot runs started issuing every lead time from one origin.
    `create_all` never alters an existing table, so an older database keeps
    the 3-column key and the first multi-lead issue would fail with an
    IntegrityError. Detect the old key and rebuild the table once.

    Exact semantics are preserved: every row is copied, and a Step-7 run has
    one lead time per run, so its one-record-per-issue rule still holds."""
    from sqlalchemy import inspect, text
    from sqlalchemy.schema import CreateTable
    from app.models.forecast import ForecastRecord

    table = ForecastRecord.__table__
    inspector = inspect(engine)
    if table.name not in inspector.get_table_names():
        return
    want = ["job_id", "run_id", "issue_time", "horizon_steps"]
    for uc in inspector.get_unique_constraints(table.name):
        if list(uc["column_names"]) == want:
            return                                   # already the new key
    # SQLite also reports the constraint as a unique index (origin "u").
    for ix in inspector.get_indexes(table.name):
        if ix.get("unique") and list(ix["column_names"]) == want:
            return
    if engine.dialect.name == "sqlite":
        cols = ", ".join(c.name for c in table.columns)
        ddl = str(CreateTable(table).compile(engine)).replace(
            f"CREATE TABLE {table.name}", f"CREATE TABLE {table.name}__new", 1)
        with engine.begin() as conn:
            conn.execute(text(ddl))
            conn.execute(text(f"INSERT INTO {table.name}__new ({cols}) "
                              f"SELECT {cols} FROM {table.name}"))
            conn.execute(text(f"DROP TABLE {table.name}"))
            conn.execute(text(f"ALTER TABLE {table.name}__new RENAME TO {table.name}"))
        for ix in table.indexes:
            ix.create(bind=engine, checkfirst=True)
    else:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table.name} DROP CONSTRAINT IF EXISTS uq_forecast_issue"))
            conn.execute(text(f"ALTER TABLE {table.name} ADD CONSTRAINT uq_forecast_issue "
                              f"UNIQUE ({', '.join(want)})"))


def init_db() -> None:
    """
    Create all tables if they don't exist, then apply any additive column
    migrations to databases created by an earlier version.

    Called from the app lifespan (for uvicorn) AND from the test fixture (for
    pytest's TestClient, which does not trigger lifespan events unless used as a
    context manager). Importing app.models here guarantees every model is
    registered on Base.metadata before create_all runs.
    """
    import app.models  # noqa: F401  (registers all models on Base.metadata)
    Base.metadata.create_all(bind=engine)
    _ensure_added_columns()
    _ensure_forecast_unique_key()


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency. Yields a session and guarantees it's closed,
    even if the request handler raises.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
