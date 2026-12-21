"""SQLite persistence for local prediction history."""

from contextlib import contextmanager
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "database" / "cattlecare.db"


def _connect(database_path=DEFAULT_DATABASE_PATH):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def _connection(database_path=DEFAULT_DATABASE_PATH):
    connection = _connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path=DEFAULT_DATABASE_PATH):
    with _connection(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Healthy', 'Lumpy_Skin_Disease')),
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                created_at TEXT NOT NULL,
                image BLOB
            )
            """
        )


def add_prediction(image_name, predicted_label, confidence, image_bytes, database_path=DEFAULT_DATABASE_PATH):
    if predicted_label not in {"Healthy", "Lumpy_Skin_Disease"}:
        raise ValueError(f"Unsupported prediction label: {predicted_label}")
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """INSERT INTO predictions (image_name, predicted_label, confidence, created_at, image)
               VALUES (?, ?, ?, ?, ?)""",
            (
                Path(image_name).name,
                predicted_label,
                confidence,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sqlite3.Binary(image_bytes) if image_bytes else None,
            ),
        )
        return cursor.lastrowid


def get_predictions(database_path=DEFAULT_DATABASE_PATH):
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT id, image_name, predicted_label, confidence, created_at, image FROM predictions ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_prediction(prediction_id, database_path=DEFAULT_DATABASE_PATH):
    with _connection(database_path) as connection:
        cursor = connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        return cursor.rowcount > 0


def clear_predictions(database_path=DEFAULT_DATABASE_PATH):
    with _connection(database_path) as connection:
        connection.execute("DELETE FROM predictions")
