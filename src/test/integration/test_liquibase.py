"""Run the real changelog against an explicitly selected disposable container.

Requires RAG_TEST_DB_URL and RAG_TEST_LIQUIBASE_CONTAINER. Each test creates and
drops only its own schema. The container must expose PostgreSQL on its port 5432.
"""

import asyncio
import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from sqlalchemy.engine import make_url

from test.integration.support import orm_schema

CHANGELOG_DIR = Path(__file__).resolve().parents[2] / "liquibase"
RAG_TABLES = ["rag_domains", "rag_documents", "rag_chunks"]
# Applied on a shared database, where Liquibase rejects edited changesets.
# Add each changelog file here once it has been deployed.
APPLIED_CHANGELOG_SHA256 = {
    "changelog/001-create-rag-tables.yaml": (
        "bcbe15ff0146e63ca7f611d3494195c1c87d6c9a04c8b3dc23b101b3ff7d267d"
    ),
    "changelog/002-align-rag-tables-with-orm.yaml": (
        "938736c047e465746a650b455c629d9db7aea6ae805dca6675419f567e57592a"
    ),
    "changelog/003-configure-embedding-dimensions.yaml": (
        "c7a42461e1aaf337a462d6bb7eff921a53ff4c4abe43e93f9eb94a8fc1c4ff20"
    ),
    "changelog/004-store-embeddinggemma-vectors.yaml": (
        "80e56074129b924f9e93b8e0e3939674c2d416a7b0e49972a56e6ada1a19ff97"
    ),
    "changelog/005-add-chunk-media-type.yaml": (
        "8a276b3b8bba6dd2c8b36d9be7f90bb3821a34eaf8300f724eb3a4d4ccf6ce52"
    ),
    "changelog/006-store-metadata-in-columns.yaml": (
        "c6e732ba56baa25bfd06bf250575239fad8e30cf657713af111b695e4ebce869"
    ),
    "changelog/007-record-chunking-settings.yaml": (
        "d9fd37e73580795431740407dc806b514ee2abdf71e227ffd7944ab48946148f"
    ),
    "changelog/008-add-document-domain.yaml": (
        "773d9275b3a91e7b656406070bc2b3176c9e700e6c4adf495f3f2e35310cc574"
    ),
    "changelog/009-add-domain-keywords.yaml": (
        "5114a46254ed0bb05c5ffe709d81028acdd62dee635bcc10740e1bda50933e84"
    ),
}


@pytest.fixture
async def migration_db():
    container = os.getenv("RAG_TEST_LIQUIBASE_CONTAINER")
    if not container:
        pytest.skip("Set RAG_TEST_LIQUIBASE_CONTAINER to test real Liquibase")
    url = make_url(os.environ["RAG_TEST_DB_URL"])
    connection = await asyncpg.connect(
        url.set(drivername="postgresql").render_as_string(hide_password=False)
    )
    schema = f"rag_migration_{uuid4().hex}"
    try:
        await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await connection.execute(f'CREATE SCHEMA "{schema}"')
        await connection.execute(f'SET search_path TO "{schema}", public')

        async def migrate(*command, java_timezone="UTC"):
            return await asyncio.to_thread(
                subprocess.run,
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    f"container:{container}",
                    # The JDBC session time zone follows the JVM default.
                    "-e",
                    f"JAVA_OPTS=-Duser.timezone={java_timezone}",
                    "-v",
                    f"{CHANGELOG_DIR}:/liquibase/changelog:ro",
                    "-w",
                    "/liquibase/changelog",
                    "liquibase/liquibase:4.33",
                    f"--url=jdbc:postgresql://localhost:5432/{url.database}"
                    f"?currentSchema={schema},public",
                    f"--username={url.username}",
                    f"--password={url.password}",
                    f"--default-schema-name={schema}",
                    "--changelog-file=db.changelog-master.yaml",
                    *command,
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )

        yield connection, migrate, schema
    finally:
        await connection.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        await connection.close()


async def embedding_type(connection):
    return await connection.fetchval(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'rag_chunks'::regclass AND attname = 'embedding'"
    )


async def schema_shape(connection, schema):
    """Structure the repository relies on: columns, indexes and foreign keys."""
    columns = await connection.fetch(
        "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod), "
        "a.attnotnull FROM pg_attribute a "
        "JOIN pg_class c ON c.oid = a.attrelid "
        "JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = $1 AND c.relname = ANY($2::text[]) "
        "AND a.attnum > 0 AND NOT a.attisdropped",
        schema,
        RAG_TABLES,
    )
    indexes = await connection.fetch(
        "SELECT indexname, indexdef FROM pg_indexes "
        "WHERE schemaname = $1 AND tablename = ANY($2::text[])",
        schema,
        RAG_TABLES,
    )
    foreign_keys = await connection.fetch(
        "SELECT con.conname, pg_get_constraintdef(con.oid) FROM pg_constraint con "
        "JOIN pg_namespace n ON n.oid = con.connamespace "
        "WHERE n.nspname = $1 AND con.contype = 'f'",
        schema,
    )
    return {
        "columns": sorted(tuple(row) for row in columns),
        "indexes": sorted(
            (name, definition.replace(f"{schema}.", "")) for name, definition in indexes
        ),
        "foreign_keys": sorted(
            (name, definition.replace(f"{schema}.", ""))
            for name, definition in foreign_keys
        ),
    }


def should_never_edit_changesets_applied_on_shared_databases():
    applied = {
        path: hashlib.sha256((CHANGELOG_DIR / path).read_bytes()).hexdigest()
        for path in APPLIED_CHANGELOG_SHA256
    }

    assert applied == APPLIED_CHANGELOG_SHA256, "Add a new changeset instead"


async def should_create_nullable_vectors_and_apply_changesets_once(migration_db):
    connection, migrate, _ = migration_db
    result = await migrate("update")
    assert result.returncode == 0, result.stderr
    assert await embedding_type(connection) == "vector(768)"
    assert not await connection.fetchval(
        "SELECT attnotnull FROM pg_attribute "
        "WHERE attrelid = 'rag_chunks'::regclass AND attname = 'embedding'"
    )
    applied = await connection.fetchval("SELECT count(*) FROM databasechangelog")
    result = await migrate("update")
    assert result.returncode == 0, result.stderr
    assert (
        await connection.fetchval("SELECT count(*) FROM databasechangelog") == applied
    )


async def should_backfill_legacy_nulls_in_utc_before_requiring_values(
    migration_db,
):
    connection, migrate, _ = migration_db
    # Shared databases already ran the seven changesets of the first file.
    result = await migrate("update-count", "--count=7")
    assert result.returncode == 0, result.stderr
    document_id = uuid4()
    await connection.execute(
        "INSERT INTO rag_documents (id, title, uri, mime_type, content_hash, "
        "doc_metadata, status, chunk_count, created_at, updated_at) "
        "VALUES ($1, 'Legacy', 'legacy.md', 'text/markdown', 'legacy', "
        "NULL, NULL, NULL, NULL, NULL)",
        document_id,
    )
    await connection.execute(
        "INSERT INTO rag_chunks (id, document_id, content, chunk_index, "
        "chunk_metadata, created_at) VALUES ($1, $2, 'Legacy', 0, NULL, NULL)",
        uuid4(),
        document_id,
    )

    # UTC+14: a session-local NOW() would land far from the app's utcnow().
    result = await migrate("update", java_timezone="Pacific/Kiritimati")

    assert result.returncode == 0, result.stderr
    document = await connection.fetchrow(
        "SELECT leaf_count, status, chunk_count, created_at, updated_at "
        "FROM rag_documents"
    )
    chunk = await connection.fetchrow(
        "SELECT header_path, created_at, media_type FROM rag_chunks"
    )
    assert (document["leaf_count"], document["status"], document["chunk_count"]) == (
        0,
        "pending",
        0,
    )
    assert (chunk["header_path"], chunk["media_type"]) == ("/", "text")
    utc_now = datetime.utcnow()
    for timestamp in (
        document["created_at"],
        document["updated_at"],
        chunk["created_at"],
    ):
        assert abs(timestamp - utc_now) < timedelta(minutes=5)


async def should_migrate_to_the_schema_repository_tests_build(migration_db):
    connection, migrate, schema = migration_db
    result = await migrate("update")
    assert result.returncode == 0, result.stderr

    async with orm_schema(os.environ["RAG_TEST_DB_URL"]) as engine:
        orm_schema_name = engine.get_execution_options()["schema_translate_map"][None]
        assert await schema_shape(connection, orm_schema_name) == await schema_shape(
            connection, schema
        )


@pytest.mark.parametrize(("width", "kept"), [(768, 1), (3072, 0)])
async def should_convert_a_table_that_held_the_vectors_of_another_model(
    migration_db, width, kept
):
    connection, migrate, _ = migration_db
    # The ten changesets applied while the width was still a parameter.
    result = await migrate(
        "update-count", "--count=10", f"-Drag.embedding.dimensions={width}"
    )
    assert result.returncode == 0, result.stderr
    assert await embedding_type(connection) == f"vector({width})"
    document_id = uuid4()
    await connection.execute(
        "INSERT INTO rag_documents (id, title, uri, mime_type, content_hash) "
        "VALUES ($1, 'Stored', 'stored.md', 'text/markdown', 'stored')",
        document_id,
    )
    vector = "[" + ",".join(["1"] + ["0"] * (width - 1)) + "]"
    # A parent section has no vector of its own.
    for index, embedding in enumerate([None, vector]):
        await connection.execute(
            "INSERT INTO rag_chunks "
            "(id, document_id, content, chunk_index, embedding) "
            "VALUES ($1, $2, 'Stored', $3, $4::vector)",
            uuid4(),
            document_id,
            index,
            embedding,
        )

    result = await migrate("update")

    assert result.returncode == 0, result.stderr
    assert await embedding_type(connection) == "vector(768)"
    assert await connection.fetchval("SELECT count(*) FROM rag_documents") == kept
    assert await connection.fetchval("SELECT count(*) FROM rag_chunks") == 2 * kept
    if kept:
        assert await connection.fetchval(
            "SELECT embedding <=> $1::vector FROM rag_chunks WHERE chunk_index = 1",
            vector,
        ) == pytest.approx(0)


async def insert_with_json_metadata(connection, metadata, chunks):
    """Store a document as the application did before the changeset 010."""
    document_id = uuid4()
    await connection.execute(
        "INSERT INTO rag_documents "
        "(id, title, uri, mime_type, content_hash, doc_metadata) "
        "VALUES ($1, 'Stored', 'stored.md', 'text/markdown', $2, $3)",
        document_id,
        document_id.hex,
        json.dumps(metadata),
    )
    vector = "[" + ",".join(["1"] + ["0"] * 767) + "]"
    for index, (chunk_id, chunk_metadata) in enumerate(chunks):
        is_leaf = not chunk_metadata.get("hierarchy", {}).get("child_ids")
        await connection.execute(
            "INSERT INTO rag_chunks "
            "(id, document_id, content, chunk_index, embedding, chunk_metadata) "
            "VALUES ($1, $2, 'Stored', $3, $4::vector, $5)",
            chunk_id,
            document_id,
            index,
            vector if is_leaf else None,
            json.dumps(chunk_metadata),
        )
    return document_id


async def should_move_the_json_metadata_to_columns(migration_db):
    connection, migrate, _ = migration_db
    # The twelve changesets applied while the metadata was JSON.
    result = await migrate("update-count", "--count=12")
    assert result.returncode == 0, result.stderr
    parent_id, leaf_ids = uuid4(), [uuid4(), uuid4()]
    current = await insert_with_json_metadata(
        connection,
        {
            "embedding_model": "embeddinggemma-2",
            "embedding_document_prefix": "title: none | text: ",
            "embedding_dimensions": 768,
            "embedding_provider": "litellm",
            "hierarchy_version": 1,
            "leaf_count": 2,
            "storage_key": "recorded/key.md",
        },
        [
            (
                parent_id,
                {
                    "filename": "key.md",
                    "header_path": "/",
                    "section_title": "GR20",
                    "header_level": 1,
                    "hierarchy": {
                        "version": 1,
                        "parent_id": None,
                        "child_ids": [str(leaf_id) for leaf_id in leaf_ids],
                        "level": 0,
                        "token_count": 12,
                    },
                },
            ),
            *(
                (
                    leaf_id,
                    {
                        "filename": "key.md",
                        "header_path": "/GR20/",
                        "section_title": "Water",
                        "header_level": 2,
                        "section_part": part,
                        "hierarchy": {
                            "version": 1,
                            "parent_id": str(parent_id),
                            "child_ids": [],
                            "level": 1,
                            "token_count": 6,
                        },
                    },
                )
                for part, leaf_id in enumerate(leaf_ids)
            ),
        ],
    )
    # The oldest documents recorded nothing; their chunks may name the source.
    named, unnamed, ambiguous = [
        await insert_with_json_metadata(
            connection, {}, [(uuid4(), {"filename": name}) for name in names]
        )
        for names in (["old.md", "old.md"], [""], ["one.md", "two.md"])
    ]

    result = await migrate("update")

    assert result.returncode == 0, result.stderr
    documents = await connection.fetch(
        "SELECT id, embedding_model, embedding_document_prefix, leaf_count, "
        "storage_key FROM rag_documents"
    )
    assert {row["id"]: tuple(row)[1:] for row in documents} == {
        current: ("embeddinggemma-2", "title: none | text: ", 2, "recorded/key.md"),
        named: (None, None, 2, f"{named}/{named.hex}/old.md"),
        unnamed: (None, None, 1, f"{unnamed}/{unnamed.hex}"),
        ambiguous: (None, None, 2, None),
    }
    chunks = await connection.fetch(
        "SELECT id, header_path, section_title, header_level, parent_id, level, "
        "token_count FROM rag_chunks WHERE document_id = $1 ORDER BY chunk_index",
        current,
    )
    assert [tuple(row) for row in chunks] == [
        (parent_id, "/", "GR20", 1, None, 0, 12),
        *((leaf_id, "/GR20/", "Water", 2, parent_id, 1, 6) for leaf_id in leaf_ids),
    ]


async def should_leave_the_chunking_of_existing_documents_unknown(migration_db):
    connection, migrate, _ = migration_db
    # The thirteen changesets applied before the chunking was recorded.
    result = await migrate("update-count", "--count=13")
    assert result.returncode == 0, result.stderr
    await connection.execute(
        "INSERT INTO rag_documents (id, title, uri, mime_type, content_hash, "
        "status, embedding_model) VALUES ($1, 'Stored', 'stored.md', "
        "'text/markdown', 'stored', 'indexed', 'embeddinggemma-2')",
        uuid4(),
    )

    result = await migrate("update")

    assert result.returncode == 0, result.stderr
    document = await connection.fetchrow(
        "SELECT title, embedding_model, chunk_size, chunk_overlap, chunker_version "
        "FROM rag_documents"
    )
    assert tuple(document) == ("Stored", "embeddinggemma-2", None, None, None)


async def should_keep_the_json_when_a_key_has_no_column(migration_db):
    connection, migrate, _ = migration_db
    result = await migrate("update-count", "--count=12")
    assert result.returncode == 0, result.stderr
    await insert_with_json_metadata(
        connection, {"country_code": "FR"}, [(uuid4(), {"page": 3})]
    )

    result = await migrate("update")

    assert result.returncode != 0
    assert "doc_metadata.country_code" in result.stderr
    assert "chunk_metadata.page" in result.stderr
    assert await connection.fetchval("SELECT doc_metadata FROM rag_documents")
    assert await connection.fetchval("SELECT chunk_metadata FROM rag_chunks")
