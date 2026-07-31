"""SQLite persistence module for people metadata and recognition logs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config


class FaceDatabase:
    """Small repository layer that hides SQLite details from the app scripts."""

    def __init__(self, db_path: Path = config.DATABASE_PATH) -> None:
        self.db_path = db_path
        self.connection: sqlite3.Connection | None = None

    def connect(self) -> None:
        """Open a SQLite connection and initialize tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    def initialize(self) -> None:
        """Create tables required by registration and recognition."""
        conn = self._conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                embedding_path TEXT NOT NULL,
                registration_date TEXT NOT NULL,
                registration_time TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recognition_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT,
                similarity REAL,
                status TEXT NOT NULL,
                event_date TEXT NOT NULL,
                event_time TEXT NOT NULL
            )
            """
        )
        conn.commit()

    def person_exists(self, name: str) -> bool:
        """Return True when a name is already registered."""
        row = self._conn().execute("SELECT 1 FROM people WHERE name = ?", (name,)).fetchone()
        return row is not None

    def create_person(self, name: str, embedding_path: Path, registration_date: str, registration_time: str) -> int:
        """Insert one registered person and return the generated ID."""
        cursor = self._conn().execute(
            """
            INSERT INTO people (name, embedding_path, registration_date, registration_time)
            VALUES (?, ?, ?, ?)
            """,
            (name, str(embedding_path), registration_date, registration_time),
        )
        self._conn().commit()
        return int(cursor.lastrowid)

    def log_recognition(
        self,
        person_name: str | None,
        similarity: float,
        status: str,
        event_date: str,
        event_time: str,
    ) -> None:
        """Store one recognition event."""
        self._conn().execute(
            """
            INSERT INTO recognition_logs (person_name, similarity, status, event_date, event_time)
            VALUES (?, ?, ?, ?, ?)
            """,
            (person_name, similarity, status, event_date, event_time),
        )
        self._conn().commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def _conn(self) -> sqlite3.Connection:
        if self.connection is None:
            raise RuntimeError("Database is not connected.")
        return self.connection
