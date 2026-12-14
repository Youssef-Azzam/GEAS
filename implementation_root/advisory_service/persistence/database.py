from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base


class DatabaseManager:
    """Owns the advisory SQLAlchemy engine and schema lifecycle."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, future=True, connect_args=connect_args)
        self.SessionLocal = sessionmaker(bind=self.engine, class_=Session, expire_on_commit=False, future=True)
        if database_url.startswith("sqlite"):
            self._install_sqlite_pragmas(self.engine)

    def initialize(self) -> None:
        if self.database_url.startswith("sqlite:///"):
            db_file = Path(self.database_url.removeprefix("sqlite:///"))
            db_file.parent.mkdir(parents=True, exist_ok=True)
        Base.metadata.create_all(self.engine)
        if self.database_url.startswith("sqlite"):
            with self.engine.begin() as connection:
                connection.execute(text("PRAGMA journal_mode=WAL"))

    def session(self) -> Session:
        return self.SessionLocal()

    def table_names(self) -> set[str]:
        return set(inspect(self.engine).get_table_names())

    @staticmethod
    def _install_sqlite_pragmas(engine: Engine) -> None:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()


def ensure_tables(database_url: str) -> Iterable[str]:
    manager = DatabaseManager(database_url)
    manager.initialize()
    return sorted(manager.table_names())
