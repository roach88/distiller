#!/usr/bin/env python3
"""
Initialize the Distiller SQLite database with the raw_logs schema.

Usage:
    python scripts/init_db.py [--db-path PATH]

Options:
    --db-path PATH    Path to database file (default: data/raw_logs.db)
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from distiller.paths import get_project_root, get_db_path


def get_schema_path() -> Path:
    """Get the path to the schema SQL file."""
    return get_project_root() / "schema" / "raw_logs.sql"


SCHEMA_VERSION = 2  # Bump when adding migrations

# Migrations keyed by target version. Each is a list of SQL statements.
MIGRATIONS = {
    2: [
        # Migration v1 -> v2: Add quality_scores table, remove unused tables
        "DROP TABLE IF EXISTS feedback_signals;",
        "DROP TABLE IF EXISTS task_completions;",
        """CREATE TABLE IF NOT EXISTS quality_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            heuristic_overall REAL,
            llm_overall REAL,
            combined_overall REAL,
            scored_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_id)
        );""",
        "CREATE INDEX IF NOT EXISTS idx_quality_scores_session_id ON quality_scores(session_id);",
    ],
}


def init_database(db_path: Path) -> None:
    """
    Initialize the database with the raw_logs schema.

    Args:
        db_path: Path to the SQLite database file
    """
    # Ensure parent directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Read schema SQL
    schema_path = get_schema_path()
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    schema_sql = schema_path.read_text()

    # Connect and execute schema
    conn = sqlite3.connect(db_path)
    try:
        # Enable foreign keys
        conn.execute("PRAGMA foreign_keys = ON")

        # Execute schema
        conn.executescript(schema_sql)

        # Apply migrations to reach current schema version
        _apply_migrations(conn)
        conn.commit()

        # Verify tables created
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]

        expected_tables = [
            'quality_scores',
            'sessions',
            'tool_calls',
            'turns',
        ]

        for table in expected_tables:
            if table not in tables:
                raise RuntimeError(f"Table '{table}' was not created")

        print(f"Database initialized: {db_path}")
        print(f"Tables created: {', '.join(expected_tables)}")

    finally:
        conn.close()


def _apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply any pending migrations to bring the schema up to SCHEMA_VERSION.

    Returns the number of migrations applied.
    """
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    applied = 0

    for target_version in sorted(MIGRATIONS.keys()):
        if current < target_version:
            for sql in MIGRATIONS[target_version]:
                conn.execute(sql)
            current = target_version
            applied += 1

    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return applied


def migrate_database(db_path: Path) -> int:
    """Run pending migrations on an existing database.

    Returns the number of migrations applied.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        applied = _apply_migrations(conn)
        conn.commit()
        return applied
    finally:
        conn.close()


def verify_database(db_path: Path) -> dict:
    """
    Verify the database schema is correct.

    Args:
        db_path: Path to the SQLite database file

    Returns:
        dict with verification results
    """
    if not db_path.exists():
        return {"valid": False, "error": "Database file does not exist"}

    conn = sqlite3.connect(db_path)
    try:
        # Enable and check foreign keys
        conn.execute("PRAGMA foreign_keys = ON")
        cursor = conn.execute("PRAGMA foreign_keys")
        fk_enabled = cursor.fetchone()[0]

        # Get tables
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]

        # Get indexes
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        indexes = [row[0] for row in cursor.fetchall()]

        return {
            "valid": True,
            "tables": tables,
            "indexes": indexes,
            "foreign_keys_enabled": bool(fk_enabled),
        }

    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Initialize Distiller database")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Path to database file (default: data/raw_logs.db)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing database instead of initializing",
    )

    args = parser.parse_args()
    db_path = args.db_path or get_db_path()

    if args.verify:
        result = verify_database(db_path)
        if result["valid"]:
            print(f"Database valid: {db_path}")
            print(f"Tables: {', '.join(result['tables'])}")
            print(f"Indexes: {len(result['indexes'])}")
            print(f"Foreign keys enabled: {result['foreign_keys_enabled']}")
        else:
            print(f"Database invalid: {result['error']}")
            return 1
    else:
        init_database(db_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
