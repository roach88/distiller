"""Centralized path and config resolution for Distiller.

All modules should import path helpers from here instead of reimplementing them.
"""

import os
import sqlite3
from pathlib import Path
from typing import Optional


def get_project_root() -> Path:
    """Get the Distiller installation root."""
    return Path(__file__).parent.parent


def get_db_path() -> Path:
    """Get the database path, with environment override."""
    env_path = os.environ.get("DISTILLER_DB_PATH")
    if env_path:
        return Path(env_path)
    return get_project_root() / "data" / "raw_logs.db"


def get_output_dir() -> Path:
    """Get the output directory."""
    return get_project_root() / "output"


def get_state_file() -> Path:
    """Get the pipeline state file."""
    return get_output_dir() / ".distiller_state.json"


def get_config_path() -> Path:
    """Get the PII config path."""
    return get_project_root() / "config" / "pii_patterns.yaml"


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Get a database connection with foreign keys and WAL mode enabled.

    Args:
        db_path: Path to SQLite database. Defaults to get_db_path().

    Returns:
        sqlite3.Connection with foreign keys and WAL mode enabled.

    Raises:
        FileNotFoundError: If the database file does not exist.
    """
    if db_path is None:
        db_path = get_db_path()
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}. Run 'distiller init' first.")

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn
