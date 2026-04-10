"""Tests for the centralized paths module."""

import os
import sqlite3
from pathlib import Path

import pytest

from distiller.paths import (
    get_project_root,
    get_db_path,
    get_output_dir,
    get_state_file,
    get_config_path,
    get_connection,
)


class TestGetProjectRoot:
    def test_returns_path(self):
        root = get_project_root()
        assert isinstance(root, Path)
        assert root.exists()

    def test_contains_pyproject(self):
        root = get_project_root()
        assert (root / "pyproject.toml").exists()


class TestGetDbPath:
    def test_default_path(self):
        path = get_db_path()
        assert path.name == "raw_logs.db"
        assert "data" in str(path)

    def test_env_override(self, monkeypatch, tmp_path):
        custom = tmp_path / "custom.db"
        monkeypatch.setenv("DISTILLER_DB_PATH", str(custom))
        assert get_db_path() == custom


class TestGetConnection:
    def test_raises_on_missing_db(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_connection(tmp_path / "nonexistent.db")

    def test_returns_connection_with_fk(self, initialized_db):
        conn = get_connection(initialized_db)
        try:
            fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            assert fk == 1
        finally:
            conn.close()

    def test_wal_mode_enabled(self, initialized_db):
        conn = get_connection(initialized_db)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode == "wal"
        finally:
            conn.close()


class TestOutputPaths:
    def test_output_dir(self):
        assert get_output_dir().name == "output"

    def test_state_file(self):
        assert get_state_file().name == ".distiller_state.json"

    def test_config_path(self):
        path = get_config_path()
        assert path.name == "pii_patterns.yaml"
        assert path.exists()
