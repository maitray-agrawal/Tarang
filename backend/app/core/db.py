from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    """Base declarative class for all TARANG SQLAlchemy 2 ORM models."""


def build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy Engine configured for SQLite or PostgreSQL."""
    kwargs: dict[str, Any] = {"future": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_pre_ping"] = True
    return create_engine(database_url, **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured sessionmaker bound to the supplied engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all ORM tables on startup and ensure additive columns exist."""
    # Ensure ORM models are imported and registered on Base.metadata before create_all.
    import app.repositories.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    for table_name in ("predictions", "system_events", "failure_scenarios"):
        if table_name in inspector.get_table_names():
            cols = {col["name"] for col in inspector.get_columns(table_name)}
            if "session_id" not in cols:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            f"ALTER TABLE {table_name} "
                            "ADD COLUMN session_id VARCHAR(64) NOT NULL DEFAULT 'default'"
                        )
                    )
                    conn.execute(
                        text(
                            f"CREATE INDEX IF NOT EXISTS ix_{table_name}_session_id "
                            f"ON {table_name} (session_id)"
                        )
                    )


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
