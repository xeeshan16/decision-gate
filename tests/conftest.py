from __future__ import annotations

import os
from pathlib import Path

import pytest

from decision_gate.catalog import load_catalog
from decision_gate.db import migrate
from decision_gate.questions import (
    ChoiceQuestion,
    PredicateQuestion,
    QuestionCatalog,
    ScoreQuestion,
)
from tests import testdb

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# Integration tests against real PostgreSQL run when this is set (CI sets it); otherwise
# the same tests run against SQLite only. Under pytest-xdist each worker gets its own
# database next to the configured one (dgate_gw0, dgate_gw1, ...).
_POSTGRES_BASE_URL = os.environ.get("DGATE_TEST_DATABASE_URL")
POSTGRES_URL = (
    testdb.worker_url(_POSTGRES_BASE_URL, os.environ.get("PYTEST_XDIST_WORKER"))
    if _POSTGRES_BASE_URL
    else None
)


@pytest.fixture(scope="session")
def _sqlite_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A SQLite file migrated to head once per process, copied for every test."""
    path = tmp_path_factory.mktemp("template") / "dgate.db"
    migrate.upgrade(f"sqlite+aiosqlite:///{path}")
    return path


def _fresh_sqlite(template: Path, tmp_path: Path) -> str:
    target = tmp_path / "dgate.db"
    testdb.copy_sqlite(template, target)
    return f"sqlite+aiosqlite:///{target}"


@pytest.fixture
def sqlite_url(_sqlite_template: Path, tmp_path: Path) -> str:
    """A migrated, empty SQLite database file."""
    return _fresh_sqlite(_sqlite_template, tmp_path)


@pytest.fixture(scope="session")
def _postgres_database() -> str:
    """This process's PostgreSQL database, created if needed and migrated to head."""
    if not POSTGRES_URL or not _POSTGRES_BASE_URL:
        pytest.skip("set DGATE_TEST_DATABASE_URL to run PostgreSQL integration tests")
    testdb.create_database(_POSTGRES_BASE_URL, POSTGRES_URL)
    testdb.rebuild_postgres(POSTGRES_URL)
    return POSTGRES_URL


@pytest.fixture
def postgres_url(_postgres_database: str) -> str:
    """A migrated, empty PostgreSQL database (skips when none is configured)."""
    testdb.reset_postgres(_postgres_database)
    return _postgres_database


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def database_url(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    """A migrated, empty database: SQLite always, PostgreSQL when configured.

    Both start from a schema migrated once per process: SQLite copies a template file and
    PostgreSQL empties every table. The migrations themselves are exercised by
    test_migrations.py; a test that leaves PostgreSQL off head gets it rebuilt.
    """
    if request.param == "sqlite":
        return _fresh_sqlite(request.getfixturevalue("_sqlite_template"), tmp_path)
    return str(request.getfixturevalue("postgres_url"))


@pytest.fixture
def example_catalog() -> QuestionCatalog:
    return load_catalog(EXAMPLES / "questions.yaml")


@pytest.fixture
def predicate() -> PredicateQuestion:
    return PredicateQuestion(id="refund.eligible", prompt="Eligible?")


@pytest.fixture
def choice() -> ChoiceQuestion:
    return ChoiceQuestion(id="ticket.queue", prompt="Which queue?", options=("a", "b", "c", "d"))


@pytest.fixture
def score() -> ScoreQuestion:
    return ScoreQuestion(
        id="ticket.minutes", prompt="Minutes?", min_value=0, max_value=100, tolerance=5
    )
