"""Test databases that are migrated once per process, not once per test.

Running every migration for every database test (and on PostgreSQL a full downgrade first)
was a quarter of the suite's time. Instead each process migrates once: SQLite into a
template file that every test copies, PostgreSQL into the process's own database, which
is emptied between tests. A test that leaves PostgreSQL off the head revision (the
migration tests do) gets the schema rebuilt before the next one.

Under pytest-xdist each worker uses its own PostgreSQL database next to the configured
one (``dgate_gw0``, ``dgate_gw1``, ...), so workers never see each other's rows or locks.
"""

from __future__ import annotations

import asyncio
import sqlite3
from functools import cache
from importlib.resources import files
from pathlib import Path

import asyncpg
from alembic.script import ScriptDirectory
from sqlalchemy.engine import make_url

from decision_gate.db import migrate


def worker_url(base_url: str, worker: str | None) -> str:
    """The database an xdist worker uses: ``<name>_<worker>`` beside ``base_url``'s."""
    if not worker:
        return base_url
    url = make_url(base_url)
    return url.set(database=f"{url.database}_{worker}").render_as_string(hide_password=False)


def _dsn(url: str) -> str:
    """The asyncpg DSN for a SQLAlchemy ``postgresql+asyncpg://`` URL."""
    return make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)


@cache
def head_revision() -> str:
    head = ScriptDirectory(str(files("decision_gate") / "migrations")).get_current_head()
    assert head is not None
    return head


def copy_sqlite(template: Path, target: Path) -> None:
    """Copy a SQLite database through the backup API, so nothing in a journal is lost."""
    source = sqlite3.connect(template)
    try:
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()


def create_database(base_url: str, url: str) -> None:
    """Create ``url``'s database, connecting through ``base_url``, unless it exists."""
    name = make_url(url).database
    if name == make_url(base_url).database:
        return

    async def main() -> None:
        conn = await asyncpg.connect(_dsn(base_url))
        try:
            if not await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", name):
                await conn.execute(f'CREATE DATABASE "{name}"')
        finally:
            await conn.close()

    asyncio.run(main())


async def _drop_schema(url: str) -> None:
    conn = await asyncpg.connect(_dsn(url))
    try:
        await conn.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public")
    finally:
        await conn.close()


def rebuild_postgres(url: str) -> None:
    """Drop everything in the database and migrate it from nothing to head."""
    asyncio.run(_drop_schema(url))
    migrate.upgrade(url)


async def _empty_at_head(url: str) -> bool:
    """Empty every table if the schema is at head; False if it needs rebuilding."""
    conn = await asyncpg.connect(_dsn(url))
    try:
        # A connection a test leaked would block TRUNCATE: fail that test, don't hang.
        await conn.execute("SET lock_timeout = '10s'")
        if not await conn.fetchval("SELECT to_regclass('public.alembic_version') IS NOT NULL"):
            return False
        if await conn.fetchval("SELECT version_num FROM alembic_version") != head_revision():
            return False
        tables = await conn.fetch(
            "SELECT tablename FROM pg_tables"
            " WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
        )
        if tables:
            names = ", ".join(f'"{row["tablename"]}"' for row in tables)
            await conn.execute(f"TRUNCATE {names} RESTART IDENTITY CASCADE")
        return True
    finally:
        await conn.close()


def reset_postgres(url: str) -> None:
    """Leave the database migrated to head with every table empty."""
    if not asyncio.run(_empty_at_head(url)):
        rebuild_postgres(url)
