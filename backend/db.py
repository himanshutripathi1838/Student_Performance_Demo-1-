import os
from contextlib import contextmanager
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from config import get_database_url


def _make_engine(db_url: str | None = None) -> Engine:
    url = db_url or get_database_url()
    connect_args = {}
    if url.startswith("sqlite:///"):
        db_file = url.replace("sqlite:///", "", 1)
        parent = os.path.dirname(db_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        connect_args["check_same_thread"] = False

    eng = create_engine(url, connect_args=connect_args, future=True, pool_pre_ping=True)

    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return eng


_ENGINE_CACHE: dict[str, Engine] = {}


def get_engine(db_url: str | None = None) -> Engine:
    url = db_url or get_database_url()
    if url not in _ENGINE_CACHE:
        _ENGINE_CACHE[url] = _make_engine(url)
    return _ENGINE_CACHE[url]


def reset_engine_cache():
    for eng in _ENGINE_CACHE.values():
        eng.dispose()
    _ENGINE_CACHE.clear()


@contextmanager
def get_session(db_url: str | None = None):
    engine = get_engine(db_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
